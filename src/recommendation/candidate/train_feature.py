"""Controlled experimental training of the feature-aware Two-Tower (Part C, Step 4).

Reference (ablation) trainer for the exact grouped-softmax model. Settings come from
configs/config.yaml two_tower.* via TrainSettings (seed = get_seed()); early stopping on
VALID exact grouped NLL (epoch 0 is a candidate; earliest best wins).

Data: Part A archive members train/valid/products/meta only (TEST never opened).
Optimization uses TRAIN examples only. VALID examples (sessions starting in
[train_end, valid_end), history from events strictly before each session start) are used
only for checkpoint selection. Every example has ONE cutoff: history < query_time,
denominator/target eligible at eligibility_time = min(query_time, train_end).

Output: a fresh models/_pilots/<run>/ with weights-only checkpoint.pt, vocab.json and
report.json. No v2 artifact, no models/two_tower write, no CURRENT. Diagnostics here are
likelihoods and validity checks - NOT Recall@300 (Part A's metrics.py is missing).

Run:  uv run python -m src.recommendation.candidate.train_feature \
          --archive <zip> --output-dir models/_pilots/<fresh-run>
"""

import argparse
import hashlib
import io
import json
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.common.config import get_config
from src.common.seed import derive_seed, set_seed
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Product, SplitMeta
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import evaluate as ev
from src.recommendation.candidate.category import VIEW_ALPHA, CatalogIndex, TrainStats, preference
from src.recommendation.candidate.feature_model import (
    FeatureCandidateGenerator,
    FeatureTwoTowerModel,
    grouped_softmax_loss,
    parameter_count,
)
from src.recommendation.candidate.features import (
    FeatureVocab,
    ItemGroups,
    TrainingExample,
    build_examples,
    history_tensor,
)
from src.recommendation.candidate.settings import TrainSettings

logger = logging.getLogger(__name__)

# Hyperparameters come from configs/config.yaml two_tower.* (TrainSettings); seed = get_seed().
MEMBERS = ("meta.json", "train.parquet", "valid.parquet", "products.parquet")


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name:
        raise ValueError("TEST members are never read.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


class Batches:
    """Pre-encoded example tensors; denominators always via groups.example_counts."""

    def __init__(
        self, examples: list[TrainingExample], groups: ItemGroups, batch_size: int
    ) -> None:
        if not examples:
            raise ValueError("No examples.")
        self.examples = examples
        self.groups = groups
        self.batch_size = batch_size
        self.history, self.mask = history_tensor([e.history for e in examples])
        self.target = torch.tensor([e.target_group for e in examples], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.examples)

    def loss(
        self, model: FeatureTwoTowerModel, index: torch.Tensor, features: torch.Tensor
    ) -> torch.Tensor:
        logits = model.group_logits(self.history[index], self.mask[index], features)
        counts = self.groups.example_counts([self.examples[i] for i in index.tolist()])
        return grouped_softmax_loss(logits, self.target[index], counts)

    def mean_loss(
        self,
        model: FeatureTwoTowerModel,
        features: torch.Tensor,
        subset: torch.Tensor | None = None,
    ) -> float:
        index = torch.arange(len(self)) if subset is None else subset
        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(index), self.batch_size):
                part = index[start : start + self.batch_size]
                total += float(self.loss(model, part, features)) * len(part)
        value = total / len(index)
        if not math.isfinite(value):
            raise ValueError("Nonfinite loss.")
        return value


def reference_nll(
    batches: Batches, stats: TrainStats, vocab: FeatureVocab
) -> tuple[dict[str, float | int], list[int]]:
    """Exact full-catalog NLL of non-learned references on the same examples (diagnostic)."""
    catalog = stats.catalog
    to_catalog = np.array([catalog.cell_index[c] for c in vocab.cells], dtype=np.int64)
    uniform, cell_pop, view, nonempty = [], [], [], 0
    view_subset = []
    for i, e in enumerate(batches.examples):
        counts = batches.groups.counts_at(e.eligibility_time)
        uniform.append(math.log(int(counts.sum())))
        c = catalog.cell_index[catalog.product_cell[e.target]]
        cell_pop.append(-math.log(stats.global_share[c] / catalog.cell_size[c]))
        cells = [t[1] for t in e.history if t[1] != 0]
        if cells:
            nonempty += 1
            view_subset.append(i)
            hist = np.bincount(to_catalog[np.asarray(cells) - 1], minlength=len(catalog.cells))
            p = preference(hist.astype(np.float64), stats.global_share, VIEW_ALPHA)
            view.append(-math.log(p[c] / catalog.cell_size[c]))
    refs: dict[str, float | int] = {
        "uniform_catalog": float(np.mean(uniform)),
        "cell_popularity": float(np.mean(cell_pop)),
        "v2_view_history_on_nonempty": float(np.mean(view)) if view else float("nan"),
        "nonempty_history_examples": nonempty,
    }
    return refs, view_subset


def grouped_vs_item_softmax(
    model: FeatureTwoTowerModel, batches: Batches, groups: ItemGroups, n: int
) -> float:
    """Max |grouped NLL - per-item full-catalog NLL| on the first n examples."""
    features = groups.features()
    worst = 0.0
    with torch.no_grad():
        for i in range(min(n, len(batches))):
            e = batches.examples[i]
            index = torch.tensor([i])
            grouped = float(batches.loss(model, index, features))
            logits = model.group_logits(batches.history[index], batches.mask[index], features)[0]
            item_logits = logits[torch.from_numpy(groups.item_group)].double()
            registered = np.array(
                [
                    groups.product_registered[p] <= pd.Timestamp(e.eligibility_time)
                    for p in groups.ids
                ]
            )
            pos = groups.ids.index(e.target)
            allowed = torch.from_numpy(registered)
            per_item = -(item_logits[pos] - torch.logsumexp(item_logits[allowed], 0))
            worst = max(worst, abs(grouped - float(per_item)))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override two_tower.train.max_epochs (training budget only).",
    )
    args = parser.parse_args()
    settings = TrainSettings.from_config(get_config())
    max_epochs: int = args.max_epochs if args.max_epochs is not None else settings.max_epochs
    if not 1 <= max_epochs <= 200:
        parser.error("--max-epochs must be within 1..200.")
    out: Path = args.output_dir
    if out.exists() or out.parent.name != "_pilots" or out.parent.parent.name != "models":
        parser.error("Choose a fresh models/_pilots/<run> directory.")
    logging.basicConfig(
        level="INFO", stream=sys.stdout, force=True, format="%(asctime)s %(levelname)s %(message)s"
    )
    started = time.perf_counter()
    set_seed(settings.seed, deterministic_torch=True)
    torch.set_num_threads(settings.threads)

    with args.archive.open("rb") as source:
        archive_sha = hashlib.file_digest(source, "sha256").hexdigest()
    with ZipFile(args.archive) as zipped:
        meta = SplitMeta.model_validate_json(zipped.read("Twotower/meta.json"))
        train, valid = _read(zipped, "train.parquet"), _read(zipped, "valid.parquet")
        frame = _read(zipped, "products.parquet")
    products = [Product.model_validate(r) for r in frame.to_dict("records")]
    logger.info(
        "Loaded archive %s; train %d valid %d events", archive_sha[:12], len(train), len(valid)
    )

    vocab = FeatureVocab.build(products, meta.train_end)
    groups = ItemGroups(vocab, products)
    catalog = CatalogIndex(products, meta.train_end)
    stats = TrainStats.build(catalog, train)
    train_ex, train_stats = build_examples(train, groups)
    valid_ex, valid_stats = build_examples(
        pd.concat([train, valid], ignore_index=True),
        groups,
        window=(meta.train_end, meta.valid_end),
    )
    logger.info("Examples: TRAIN %s | VALID %s", train_stats, valid_stats)
    train_b = Batches(train_ex, groups, settings.batch_size)
    valid_b = Batches(valid_ex, groups, settings.batch_size)
    features = groups.features()

    model = FeatureTwoTowerModel(vocab.sizes, settings.embedding_dim)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    shuffle = torch.Generator().manual_seed(derive_seed("feature_two_tower_shuffle", settings.seed))
    refs, subset = reference_nll(valid_b, stats, vocab)
    view_subset = torch.tensor(subset, dtype=torch.long)
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale = math.inf, -1, model.state_dict(), 0
    stop_reason = f"max_epochs ({max_epochs}) reached"
    for epoch in range(max_epochs + 1):
        tick = time.perf_counter()
        if epoch:
            model.train()
            order = torch.randperm(len(train_b), generator=shuffle)
            for start in range(0, len(order), settings.batch_size):
                part = order[start : start + settings.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = train_b.loss(model, part, features)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()  # type: ignore[no-untyped-call]  # torch stub is unannotated
                optimizer.step()
        record = {
            "epoch": epoch,
            "train_nll": train_b.mean_loss(model, features),
            "valid_nll": valid_b.mean_loss(model, features),
            "valid_nll_nonempty_history": valid_b.mean_loss(model, features, view_subset),
            "seconds": round(time.perf_counter() - tick, 3),
        }
        history.append(record)
        logger.info(
            "epoch %d train_nll %.5f valid_nll %.5f valid_nonempty %.5f",
            epoch,
            record["train_nll"],
            record["valid_nll"],
            record["valid_nll_nonempty_history"],
        )
        if record["valid_nll"] < best_loss:
            best_loss, best_epoch, stale = record["valid_nll"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= settings.patience:
                stop_reason = (
                    f"patience {settings.patience}: no VALID improvement after epoch {best_epoch}"
                )
                logger.info("Early stop after epoch %d (%s)", epoch, stop_reason)
                break
    model.load_state_dict(best_state)
    model.eval()
    equivalence = {
        "train_first_15": grouped_vs_item_softmax(model, train_b, groups, 15),
        "valid_first_15": grouped_vs_item_softmax(model, valid_b, groups, 15),
    }

    # ---- generator smoke (NOT Recall@300): snapshot history at train_end
    events = pd.concat([train, valid], ignore_index=True)
    queries, eligible = ev.snapshot_queries(events, products, meta.train_end, meta.valid_end)
    store = InMemoryFeatureStore(HistoryFeatureUpdater())
    store.ingest(ev.frame_to_events(train))
    gen = FeatureCandidateGenerator(model, groups, catalog, store)
    lists = [ev._retrieve(gen, store, q, 300, eligible) for q in queries]
    repeat = [ev._retrieve(gen, store, q, 300, eligible) for q in queries]
    reloaded = FeatureTwoTowerModel(vocab.sizes, settings.embedding_dim)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, out / "checkpoint.pt")
    reloaded.load_state_dict(
        torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    )
    gen2 = FeatureCandidateGenerator(reloaded, groups, catalog, store)
    reload_same = all(
        ev._retrieve(gen2, store, q, 300, eligible) == r
        for q, r in zip(queries, lists, strict=True)
    )
    with_history = [q.user_id for q, r in zip(queries, lists, strict=True) if r]
    scores_identical = True
    for u in with_history:
        first = gen.group_scores(store.get(u).recent_views)
        second = gen2.group_scores(store.get(u).recent_views)
        if first is None or second is None or not np.array_equal(first, second):
            scores_identical = False
            break
    users = with_history[:110]
    times = []
    for i, uid in enumerate(users):
        tick = time.perf_counter()
        gen.generate(uid, 300, SessionState())
        if i >= 10:
            times.append((time.perf_counter() - tick) * 1000)
    group_scores = gen.group_scores(store.get(users[0]).recent_views) if users else None
    trained_groups = {e.target_group for e in train_ex}
    eligible_ids = set(groups.ids)
    bought = set(train.loc[train["event_type"] == "purchase", "product_id"]) & eligible_ids
    viewed = set(train.loc[train["event_type"] == "view", "product_id"]) & eligible_ids
    touched = set(train["product_id"].dropna()) & eligible_ids  # any TRAIN event incl. impression
    in_untargeted = {
        pid
        for pid, g in zip(groups.ids, groups.item_group.tolist(), strict=True)
        if g not in trained_groups
    }
    no_history = [
        q for q in queries if not groups.encode_history(store.get(q.user_id).recent_views)
    ]
    report = {
        "kind": "experimental_feature_two_tower_not_for_serving",
        "settings": {
            "dim": settings.embedding_dim,
            "seed": settings.seed,
            "lr": settings.learning_rate,
            "weight_decay": settings.weight_decay,
            "batch": settings.batch_size,
            "max_epochs": max_epochs,
            "patience": settings.patience,
            "threads": settings.threads,
            "selection": "min VALID exact grouped NLL, epoch 0 included",
        },
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "archive_sha256": archive_sha,
        "split_meta": meta.model_dump(mode="json"),
        "vocab": {
            "sizes": vocab.sizes,
            "price_edges": vocab.price_edges,
            "groups": len(groups),
            "eligible_items": len(groups.ids),
        },
        "parameters": parameter_count(model),
        "examples": {"train": train_stats, "valid": valid_stats},
        "history": history,
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "best_valid_nll": best_loss,
        "valid_reference_nll": refs,
        "grouped_vs_item_softmax_max_abs_diff": equivalence,
        "smoke_not_recall": {
            "queries": len(queries),
            "nonempty_lists": sum(bool(r) for r in lists),
            "nonempty_by_cohort": {
                c: sum(bool(r) for q, r in zip(queries, lists, strict=True) if q.cohort == c)
                for c in ev.COHORTS
            },
            "users_with_usable_history": sum(
                bool(gen.groups.encode_history(store.get(q.user_id).recent_views)) for q in queries
            ),
            "all_lists_valid": True,
            "deterministic_repeat": repeat == lists,
            "reload_identical": reload_same,
            "reload_group_scores_identical": scores_identical,
            "unique_candidate_items": len({p for r in lists for p in r}),
            "eligible_items": len(eligible),
            "latency_ms_p50": float(np.percentile(times, 50)) if times else None,
            "latency_ms_p95": float(np.percentile(times, 95)) if times else None,
            "all_group_scores_finite": bool(
                group_scores is not None and np.isfinite(group_scores).all()
            ),
            "groups_never_a_train_target": len(groups) - len(trained_groups),
            "items_in_never_trained_groups": int(
                np.isin(groups.item_group, sorted(trained_groups), invert=True).sum()
            ),
        },
        "cold_coverage": {
            "users_snapshot_without_history": len(no_history),
            "users_snapshot_without_history_by_cohort": {
                c: sum(q.cohort == c for q in no_history) for c in ev.COHORTS
            },
            "valid_examples_empty_history": valid_stats["examples_empty_history"],
            "valid_example_users_without_any_history": len(
                {e.user_id for e in valid_ex} - {e.user_id for e in valid_ex if e.history}
            ),
            "eligible_items": len(eligible_ids),
            "items_never_purchased_in_train": len(eligible_ids - bought),
            "items_never_viewed_in_train": len(eligible_ids - viewed),
            "items_with_no_train_event_at_all": len(eligible_ids - touched),
            "items_in_never_targeted_groups": len(in_untargeted),
            "never_purchased_items_in_targeted_groups": len(
                (eligible_ids - bought) - in_untargeted
            ),
            "all_items_scoreable": bool(
                group_scores is not None and np.isfinite(group_scores).all()
            ),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "vocab.json").write_text(
        json.dumps(
            {
                "cutoff": vocab.cutoff.isoformat(),
                "l1": vocab.l1,
                "cells": vocab.cells,
                "price_edges": vocab.price_edges,
                "sizes": vocab.sizes,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    logger.info("Saved %s (best epoch %d, valid NLL %.5f)", out, best_epoch, best_loss)


if __name__ == "__main__":
    main()

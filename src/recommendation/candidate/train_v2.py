"""Train the spec-compliant Two-Tower v2 (Part C). torch only - never imports faiss.

Optimization: TRAIN only, Part A's two_tower_train (1 positive : 4 uniform random
negatives, 명세 8장) with history/profile attached at ONE cutoff per example (session
start). Loss: sampled softmax over each example's candidates (not exact full softmax),
plus two_tower.train.aux_cell_weight * cell-prediction CE when > 0 (additional term).
Selection: VALID full-catalog NLL over every item eligible at the example cutoff
(diagnostic exact likelihood); early stopping with two_tower.train.patience.
Settings: configs/config.yaml two_tower.* (TrainSettings), seed = get_seed().
Output: a fresh models/_pilots/<run>/ (checkpoint.pt, weights.npz, vocab.json,
report.json). FAISS/artifact building is a separate process (build_v2).

Run: uv run python -m src.recommendation.candidate.train_v2 --archive <zip> \
         --output-dir models/_pilots/<fresh-run>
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
from torch import Tensor

from src.common.config import get_config
from src.common.seed import derive_seed, set_seed
from src.contracts.schemas import Product, SplitMeta, User
from src.recommendation.candidate.features_v2 import (
    ItemTable,
    SampledExample,
    UniformNegativeSampler,
    VocabV2,
    build_sampled_examples,
    pad_histories,
)
from src.recommendation.candidate.model_v2 import TwoTowerV2, aux_cell_loss, sampled_softmax_loss
from src.recommendation.candidate.settings import TrainSettings
from src.recommendation.candidate.tower_np import TowerWeights

logger = logging.getLogger(__name__)


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name:
        raise ValueError("TEST members are never read.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


class Encoded:
    """Tensorized examples; candidates padded with -1 (masked)."""

    def __init__(self, examples: list[SampledExample], table: ItemTable, s: TrainSettings) -> None:
        if not examples:
            raise ValueError("No examples.")
        self.examples = examples
        fields, z, mask = pad_histories(
            [table.encode_history(e.history) for e in examples], s.history_limit
        )
        self.hist = torch.from_numpy(fields)
        self.hist_z = torch.from_numpy(z)
        self.mask = torch.from_numpy(mask)
        self.profile = torch.tensor([e.profile for e in examples], dtype=torch.long)
        width = 1 + s.negative_ratio
        cand = np.full((len(examples), width), -1, dtype=np.int64)
        for row, e in enumerate(examples):
            cand[row, : len(e.candidates)] = e.candidates[:width]
        self.cand = torch.from_numpy(cand)
        self.valid = self.cand >= 0
        self.elig_ns = torch.tensor(
            [pd.Timestamp(e.eligibility_time).value for e in examples], dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.examples)


class Catalog:
    def __init__(self, table: ItemTable) -> None:
        self.fields = torch.from_numpy(table.fields)
        self.z = torch.from_numpy(table.z)
        self.registered = torch.from_numpy(table.registered_ns)


def sampled_loss(
    model: TwoTowerV2,
    data: Encoded,
    cat: Catalog,
    idx: Tensor,
    candidates: Tensor | None = None,
) -> Tensor:
    """Sampled softmax over each example's candidates (Part A's file, or ``candidates``)."""
    user = model.user_vectors(data.hist[idx], data.hist_z[idx], data.mask[idx], data.profile[idx])
    chosen = data.cand if candidates is None else candidates
    cand = chosen[idx].clamp(min=0)
    vec, bias = model.item_vectors(cat.fields[cand], cat.z[cand])
    logits = (user.unsqueeze(1) * vec).sum(-1) + bias
    return sampled_softmax_loss(logits, chosen[idx] >= 0)


def aux_term(model: TwoTowerV2, data: Encoded, cat: Catalog, idx: Tensor) -> Tensor:
    """Auxiliary cell-prediction CE for the examples ``idx`` (positive = candidates[:, 0])."""
    user = model.user_vectors(data.hist[idx], data.hist_z[idx], data.mask[idx], data.profile[idx])
    return aux_cell_loss(model, user, cat.fields[data.cand[idx, 0]])


EXACT_CHUNK = (
    256  # memory-only chunking; gradients are accumulated, so results equal the full batch
)


def exact_nll_sum(model: TwoTowerV2, data: Encoded, cat: Catalog, idx: Tensor) -> Tensor:
    """Sum over idx of -log softmax(target) over every product registered at or before each
    example's eligibility_time (exact full-catalog objective; target = candidates[0])."""
    user = model.user_vectors(data.hist[idx], data.hist_z[idx], data.mask[idx], data.profile[idx])
    vec, bias = model.item_vectors(cat.fields, cat.z)
    logits = user @ vec.T + bias
    eligible = cat.registered.unsqueeze(0) <= data.elig_ns[idx].unsqueeze(1)
    lse = torch.logsumexp(logits.masked_fill(~eligible, float("-inf")), dim=1)
    return (lse - logits.gather(1, data.cand[idx, :1]).squeeze(1)).sum()


@torch.no_grad()
def evaluate(model: TwoTowerV2, data: Encoded, cat: Catalog, batch: int) -> dict[str, float]:
    """Mean sampled loss and exact full-catalog NLL (items registered <= example cutoff)."""
    model.eval()
    vec, bias = model.item_vectors(cat.fields, cat.z)
    sampled = full = full_hist = 0.0
    n_hist = 0
    for start in range(0, len(data), batch):
        idx = torch.arange(start, min(start + batch, len(data)))
        sampled += float(sampled_loss(model, data, cat, idx)) * len(idx)
        user = model.user_vectors(
            data.hist[idx], data.hist_z[idx], data.mask[idx], data.profile[idx]
        )
        logits = (user @ vec.T + bias).double()
        eligible = cat.registered.unsqueeze(0) <= data.elig_ns[idx].unsqueeze(1)
        lse = torch.logsumexp(logits.masked_fill(~eligible, float("-inf")), dim=1)
        nll = lse - logits.gather(1, data.cand[idx, :1]).squeeze(1)
        full += float(nll.sum())
        has = data.mask[idx].any(1)
        full_hist += float(nll[has].sum())
        n_hist += int(has.sum())
    out = {"sampled_loss": sampled / len(data), "full_catalog_nll": full / len(data),
           "full_catalog_nll_with_history": full_hist / n_hist if n_hist else float("nan"),
           "examples_with_history": n_hist}  # fmt: skip
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("Nonfinite evaluation.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.output_dir
    if out.exists() or out.parent.name != "_pilots" or out.parent.parent.name != "models":
        parser.error("Choose a fresh models/_pilots/<run> directory.")
    logging.basicConfig(level="INFO", stream=sys.stdout, format="%(asctime)s %(message)s")
    config = get_config()
    s = TrainSettings.from_config(config)
    set_seed(s.seed, deterministic_torch=True)
    torch.set_num_threads(s.threads)
    started = time.perf_counter()
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    with ZipFile(args.archive) as zipped:
        meta = SplitMeta.model_validate_json(zipped.read("Twotower/meta.json"))
        train, valid = _read(zipped, "train.parquet"), _read(zipped, "valid.parquet")
        tt_train, tt_valid = (
            _read(zipped, "two_tower_train.parquet"),
            _read(zipped, "two_tower_valid.parquet"),
        )
        products = [
            Product.model_validate(r) for r in _read(zipped, "products.parquet").to_dict("records")
        ]
        users = [User.model_validate(r) for r in _read(zipped, "users.parquet").to_dict("records")]
    users_by_id = {u.user_id: u for u in users}
    vocab = VocabV2.build(products, users, meta.train_end, s.price_buckets)
    table = ItemTable(vocab, products)
    train_ex, train_stats = build_sampled_examples(
        train, tt_train, table, users_by_id, history_limit=s.history_limit
    )
    valid_ex, valid_stats = build_sampled_examples(
        pd.concat([train, valid], ignore_index=True), tt_valid, table, users_by_id,
        history_limit=s.history_limit, window=(meta.train_end, meta.valid_end),
    )  # fmt: skip
    logger.info("TRAIN %s", train_stats)
    logger.info("VALID %s", valid_stats)
    tr, va, cat = Encoded(train_ex, table, s), Encoded(valid_ex, table, s), Catalog(table)
    sampler = (
        UniformNegativeSampler(table, train_ex, train.loc[train["event_type"] == "purchase"])
        if s.negative_sampling == "resample" and s.objective == "sampled_softmax"
        else None
    )
    model = TwoTowerV2(vocab.item_sizes, vocab.profile_sizes, s.embedding_dim)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=s.learning_rate, weight_decay=s.weight_decay
    )
    shuffle = torch.Generator().manual_seed(derive_seed("two_tower_v2_shuffle", s.seed))
    history: list[dict[str, Any]] = []
    best, best_epoch, stale = math.inf, -1, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stop_reason = f"max_epochs ({s.max_epochs}) reached"
    for epoch in range(s.max_epochs + 1):
        tick = time.perf_counter()
        if epoch:
            model.train()
            epoch_cand = None
            if sampler is not None:  # fresh uniform 1:negative_ratio negatives this epoch
                negatives = sampler.sample(
                    derive_seed(f"two_tower_v2_negatives:{epoch}", s.seed), s.negative_ratio
                )
                epoch_cand = torch.cat([tr.cand[:, :1], torch.from_numpy(negatives)], dim=1)
            order = torch.randperm(len(tr), generator=shuffle)
            for start in range(0, len(order), s.batch_size):
                part = order[start : start + s.batch_size]
                optimizer.zero_grad(set_to_none=True)
                if s.objective == "exact_softmax":
                    for offset in range(0, len(part), EXACT_CHUNK):
                        chunk = part[offset : offset + EXACT_CHUNK]
                        loss = exact_nll_sum(model, tr, cat, chunk) / len(part)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite training loss.")
                        loss.backward()  # type: ignore[no-untyped-call]
                else:
                    loss = sampled_loss(model, tr, cat, part, epoch_cand)  # primary 1:4
                    if s.aux_cell_weight > 0:  # additional term, never a replacement
                        loss = loss + s.aux_cell_weight * aux_term(model, tr, cat, part)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss.")
                    loss.backward()  # type: ignore[no-untyped-call]  # torch stub is unannotated
                optimizer.step()
        record: dict[str, Any] = {
            "epoch": epoch,
            "train": evaluate(model, tr, cat, s.batch_size),
            "valid": evaluate(model, va, cat, s.batch_size),
            "seconds": round(time.perf_counter() - tick, 2),
        }
        history.append(record)
        v = record["valid"]["full_catalog_nll"]
        logger.info(
            "epoch %d train sampled %.4f | valid sampled %.4f full %.4f",
            epoch,
            record["train"]["sampled_loss"],
            record["valid"]["sampled_loss"],
            v,
        )
        if v < best:
            best, best_epoch, stale = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            stale += 1
            if stale >= s.patience:
                stop_reason = (
                    f"patience {s.patience}: no VALID improvement after epoch {best_epoch}"
                )
                break
    model.load_state_dict(best_state)
    model.eval()
    weights = model.export()
    tower = TowerWeights(weights)
    # numpy (serving) vs torch (training) parity on real VALID examples
    with torch.no_grad():
        idx = torch.arange(min(64, len(va)))
        u_t = model.user_vectors(
            va.hist[idx], va.hist_z[idx], va.mask[idx], va.profile[idx]
        ).numpy()
        v_t, b_t = model.item_vectors(cat.fields, cat.z)
    u_np = np.stack([
        tower.user_vector(*table.encode_history(va.examples[i].history[-s.history_limit:]),
                          va.examples[i].profile) for i in idx.tolist()
    ])  # fmt: skip
    v_np, b_np = tower.item_vectors(table.fields, table.z)
    parity = {"user_max_abs": float(np.abs(u_np - u_t).max()),
              "item_vec_max_abs": float(np.abs(v_np - v_t.numpy()).max()),
              "item_bias_max_abs": float(np.abs(b_np - b_t.numpy()).max())}  # fmt: skip
    if max(parity.values()) > 1e-4:
        raise ValueError(f"numpy/torch parity failed: {parity}")
    out.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, out / "checkpoint.pt")
    np.savez(out / "weights.npz", allow_pickle=False, **weights)
    (out / "vocab.json").write_text(
        json.dumps(vocab.to_json(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "kind": "two_tower_v2_training_not_an_artifact",
        "objective": "exact full-catalog softmax over every product eligible at the example "
        "cutoff (experimental; departs from the 명세 8장 1:4 protocol)"
        if s.objective == "exact_softmax"
        else f"sampled softmax over 1 positive + {s.negative_ratio} uniform random "
        + (
            "negatives redrawn every epoch (TRAIN purchases, registration-eligible at the "
            "example cutoff)"
            if s.negative_sampling == "resample"
            else "negatives (Part A two_tower_train, fixed)"
        )
        + "; NOT exact full-catalog softmax"
        + (
            f"; + additional term {s.aux_cell_weight} * CE over (l1, l3) cells via the Item "
            "Tower cell embedding/bias"
            if s.aux_cell_weight > 0
            else ""
        ),
        "selection": "min VALID full-catalog NLL (epoch 0 included)",
        "settings": s.__dict__,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "archive_sha256": archive_sha,
        "split_meta": meta.model_dump(mode="json"),
        "vocab_sizes": {"item": vocab.item_sizes, "profile": vocab.profile_sizes},
        "parameters": sum(p.numel() for p in model.parameters()),
        "examples": {"train": train_stats, "valid": valid_stats},
        "history": history, "best_epoch": best_epoch, "best_valid_full_nll": best,
        "stop_reason": stop_reason, "numpy_torch_parity": parity,
        "train_events": len(train),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }  # fmt: skip
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "Saved %s best epoch %d valid full NLL %.5f (%s)", out, best_epoch, best, stop_reason
    )


if __name__ == "__main__":
    main()

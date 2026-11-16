"""Official VALID candidate-generation comparison (Part C; protocol in EVALUATION.md).

Metrics: recall_at_k and coverage from src/evaluation/metrics.py (Part A) only.
Snapshot (primary): as_of = SplitMeta.train_end, relevant = VALID purchases in
[train_end, valid_end), eligible = products registered <= train_end, k =
recommendation.candidate_n. Generator-only (empty list = miss) and, separately, every
method that can return [] wrapped with the common cell-popularity fallback.
Rolling (secondary): session-start cutoffs, generator-only.
Tie sensitivity: official recall averaged over predeclared salts s0..s19.
Paired comparisons: user-clustered bootstrap (2,000 draws, seed = get_seed()).
TEST is never opened. Nothing here selects or tunes a model.
"""

import argparse
import io
import json
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.common.config import get_config
from src.common.seed import get_seed
from src.contracts.features import FeatureStore
from src.contracts.recommendation import CandidateGenerator
from src.contracts.schemas import Product, SplitMeta
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import evaluate as ev
from src.recommendation.candidate.baselines import (
    FallbackGenerator,
    GlobalPopularityGenerator,
    IdTwoTowerAdapter,
    RandomGenerator,
)
from src.recommendation.candidate.category import (
    CatalogIndex,
    CellPopularityGenerator,
    ConversionGenerator,
    PurchaseHistoryGenerator,
    TrainStats,
    ViewHistoryGenerator,
)
from src.recommendation.candidate.feature_model import (
    FeatureCandidateGenerator,
    FeatureTwoTowerModel,
)
from src.recommendation.candidate.features import FeatureVocab, ItemGroups

logger = logging.getLogger(__name__)
SALTS = tuple(f"s{i}" for i in range(20))
BOOTSTRAP = 2000
SUPERIORITY, NONINFERIORITY = 0.02, 0.01  # agreed engineering gate (EVALUATION.md)
PERSONAL = ("v1_purchase_history", "v2_view_history", "v3_conversion", "id_two_tower",
            "feature_two_tower_e23")  # fmt: skip


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name:
        raise ValueError("TEST members are never read.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


Factory = Callable[[FeatureStore], CandidateGenerator]


def factories(
    products: list[Product],
    train: pd.DataFrame,
    ranking: pd.DataFrame,
    cutoff: Any,
    id_pilot: Path,
    feature_ckpt: Path,
    salt: str = "",
) -> dict[str, Factory]:
    catalog = CatalogIndex(products, cutoff, tie_salt=salt)
    stats = TrainStats.build(catalog, train)
    conv = ConversionGenerator(stats, ranking)
    gpop = GlobalPopularityGenerator(catalog, train)
    vocab = FeatureVocab.build(products, cutoff)
    groups = ItemGroups(vocab, products)
    state = torch.load(feature_ckpt, map_location="cpu", weights_only=True)
    model = FeatureTwoTowerModel(vocab.sizes, int(state["user_proj.weight"].shape[0]))
    model.load_state_dict(state)
    makers: dict[str, Factory] = {
        "random": lambda store: RandomGenerator(catalog),
        "global_popularity": lambda store: gpop,
        "cell_popularity": lambda store: CellPopularityGenerator(stats),
        "v1_purchase_history": lambda store: PurchaseHistoryGenerator(stats),
        "v2_view_history": lambda store: ViewHistoryGenerator(stats, store),
        "v3_conversion": lambda store: conv,
        "feature_two_tower_e23": lambda store: FeatureCandidateGenerator(
            model, groups, catalog, store
        ),
    }
    if not salt:  # the ID-only model has no ties; evaluated once
        ida = IdTwoTowerAdapter.from_pilot(catalog, id_pilot, cutoff)
        makers["id_two_tower"] = lambda store: ida
    return makers


def with_fallback(primary: Factory, fallback: Factory) -> Factory:
    """Common cell-popularity fallback, built from the same as-of store."""

    def make(store: FeatureStore) -> CandidateGenerator:
        return FallbackGenerator(primary(store), fallback(store))

    return make


def summary(report: ev.EvalReport) -> dict[str, Any]:
    out = report.summary()
    out["unreachable_relevant_pairs"] = report.unreachable_relevant
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--id-pilot", type=Path, required=True)
    parser.add_argument("--feature-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-rolling", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh path.")
    logging.basicConfig(level="INFO", stream=sys.stdout, format="%(asctime)s %(message)s")
    config = get_config()
    k = int(config["recommendation"]["candidate_n"])
    torch.set_num_threads(2)
    metrics = ev.load_metrics()  # official Part A implementation, or fail
    with ZipFile(args.archive) as zipped:
        meta = SplitMeta.model_validate_json(zipped.read("Twotower/meta.json"))
        train, valid = _read(zipped, "train.parquet"), _read(zipped, "valid.parquet")
        ranking = _read(zipped, "ranking_train.parquet")
        products = [
            Product.model_validate(r) for r in _read(zipped, "products.parquet").to_dict("records")
        ]
    events = pd.concat([train, valid], ignore_index=True)
    started = time.perf_counter()
    context = ev.prepare_snapshot(
        events, products, meta.train_end, meta.valid_end, HistoryFeatureUpdater()
    )
    logger.info(
        "Snapshot prepared: %d queries, %d eligible", len(context.queries), len(context.eligible)
    )
    base = factories(
        products, train, ranking, meta.train_end, args.id_pilot, args.feature_checkpoint
    )
    primary = {name: ev.evaluate_prepared(context, make, metrics, k) for name, make in base.items()}
    for name, rep in primary.items():
        logger.info("primary %-24s recall %.5f", name, rep.recall)
    fallback_src = base["cell_popularity"]
    secondary: dict[str, ev.EvalReport] = {}
    for name in PERSONAL:
        make = base[name]
        secondary[name] = ev.evaluate_prepared(
            context, with_fallback(make, fallback_src), metrics, k
        )
        logger.info("fallback %-24s recall %.5f", name, secondary[name].recall)
    salted: dict[str, list[float]] = {}
    for salt in SALTS:
        for name, make in factories(
            products, train, ranking, meta.train_end, args.id_pilot, args.feature_checkpoint, salt
        ).items():
            salted.setdefault(name, []).append(
                ev.evaluate_prepared(context, make, metrics, k, determinism_checks=0).recall
            )
        logger.info("salt %s done", salt)
    seed = get_seed()
    counts = {"v1_purchase_history", "v2_view_history", "v3_conversion"}
    best_count = max(counts, key=lambda n: primary[n].recall)
    neural = "feature_two_tower_e23"
    pairs = [
        (neural, best_count),
        (neural, "cell_popularity"),
        (neural, "global_popularity"),
        (neural, "id_two_tower"),
        (best_count, "cell_popularity"),
    ]
    comparisons = {}
    for a, b in pairs:
        cmp_ = ev.compare(primary[a], primary[b], iterations=BOOTSTRAP, seed=seed)
        comparisons[f"{a}_vs_{b}"] = {
            **cmp_.__dict__,
            "gate": ev.gate(
                cmp_, superiority_margin=SUPERIORITY, noninferiority_margin=NONINFERIORITY
            ),
        }
    rolling = {}
    if not args.skip_rolling:
        for name, make in base.items():
            rolling[name] = summary(
                ev.evaluate_rolling(
                    make,
                    events,
                    products,
                    meta.train_end,
                    meta.valid_end,
                    HistoryFeatureUpdater(),
                    metrics,
                    k,
                )  # fmt: skip
            )
            logger.info("rolling %-24s recall %.5f", name, rolling[name]["recall"])
    result = {
        "protocol": f"EVALUATION.md; official src/evaluation/metrics.py; k={k}",
        "split_meta": meta.model_dump(mode="json"),
        "primary_generator_only": {n: summary(r) for n, r in primary.items()},
        "secondary_with_cell_popularity_fallback": {
            n: {
                **summary(r),
                "fallback_share": primary[n].empty_candidate_queries / primary[n].n_queries,
            }
            for n, r in secondary.items()
        },
        "tie_salt_expected_recall": {
            n: {
                "mean": float(np.mean(v)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "realized": primary[n].recall,
                "salts": len(v),
            }
            for n, v in salted.items()
        },  # fmt: skip
        "best_count_variant": best_count,
        "comparisons": comparisons,
        "rolling_generator_only": rolling,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    logger.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()

"""Build the Two-Tower v2 FAISS artifact and evaluate it (Part C). faiss only, no torch.

1. Item vectors [v ; b] for every product registered <= train_end (numpy towers).
2. HNSW index (two_tower.faiss, primary) + IndexFlatIP exact oracle.
3. ANN agreement@k (HNSW Top-k vs exact Top-k; NOT Recall@300) and generate() p50/p95
   (warm-up 10 calls, then 100 calls).
4. Write models/two_tower/v<N>/ (format v2, ModelMeta, checksums). CURRENT untouched.
5. Reload through loader.load and Part D's ModelSet in a temporary models dir.
6. Official snapshot evaluation (src/evaluation/metrics.py), generator-only and with the
   common cell-popularity fallback, paired against the count variants.

Run: GYEOL_CONFIG_PATH=<config with two_tower> uv run python -m \
     src.recommendation.candidate.build_v2 --pilot-dir models/_pilots/<run> --archive <zip>
"""

import argparse
import io
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import get_config, get_path
from src.common.seed import get_seed
from src.contracts.model_registry import CURRENT_FILE, ModelDeps, ModelMeta, TrainingData
from src.contracts.schemas import Product, SplitMeta, User
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import evaluate as ev
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.artifacts_v2 import write_v2
from src.recommendation.candidate.category import (
    CatalogIndex,
    CellPopularityGenerator,
    ConversionGenerator,
    PurchaseHistoryGenerator,
    TrainStats,
    ViewHistoryGenerator,
)
from src.recommendation.candidate.composite import FallbackGenerator
from src.recommendation.candidate.features_v2 import ItemTable, VocabV2
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.candidate.settings import FaissSettings, TrainSettings
from src.recommendation.candidate.tower_np import TowerWeights

logger = logging.getLogger(__name__)


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name:
        raise ValueError("TEST members are never read.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


def _p(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def _latency(gen: FaissCandidateGenerator, users: list[str], k: int) -> dict[str, float]:
    from src.contracts.recommendation import SessionState

    times = []
    for i, uid in enumerate(users[:110]):
        tick = time.perf_counter()
        gen.generate(uid, k, SessionState())
        if i >= 10:  # warm-up 10 calls, then up to 100 measured calls
            times.append((time.perf_counter() - tick) * 1000)
    return {"calls": len(times), "p50_ms": _p(times, 50), "p95_ms": _p(times, 95)}


def _next_version(root: Path) -> int:
    existing = [int(p.name[1:]) for p in root.glob("v*") if p.name[1:].isdigit()]
    return max(existing, default=0) + 1


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level="INFO", stream=sys.stdout, format="%(asctime)s %(message)s")
    config = get_config()
    train_settings = TrainSettings.from_config(config)
    fs = FaissSettings.from_config(config)
    k = fs.candidate_n
    metrics = ev.load_metrics()
    training = json.loads((args.pilot_dir / "report.json").read_text(encoding="utf-8"))
    vocab = VocabV2.from_json(
        json.loads((args.pilot_dir / "vocab.json").read_text(encoding="utf-8"))
    )
    with np.load(args.pilot_dir / "weights.npz", allow_pickle=False) as arrays:
        weights = {name: arrays[name] for name in arrays.files}
    tower = TowerWeights(weights)
    with ZipFile(args.archive) as zipped:
        meta = SplitMeta.model_validate_json(zipped.read("Twotower/meta.json"))
        train, valid = _read(zipped, "train.parquet"), _read(zipped, "valid.parquet")
        ranking = _read(zipped, "ranking_train.parquet")
        products = [
            Product.model_validate(r) for r in _read(zipped, "products.parquet").to_dict("records")
        ]
        users = [User.model_validate(r) for r in _read(zipped, "users.parquet").to_dict("records")]
    if pd.Timestamp(vocab.cutoff) != pd.Timestamp(meta.train_end):
        raise ValueError("Vocabulary cutoff must equal SplitMeta.train_end.")
    table = ItemTable(vocab, products)
    vectors = tower.faiss_vectors(table.fields, table.z)
    tick = time.perf_counter()
    hnsw = faiss_v2.build_index(vectors, "hnsw", fs)
    hnsw_build = time.perf_counter() - tick
    flat = faiss_v2.build_index(vectors, "flat", fs)
    events = pd.concat([train, valid], ignore_index=True)
    context = ev.prepare_snapshot(
        events,
        products,
        meta.train_end,
        meta.valid_end,
        HistoryFeatureUpdater(train_settings.history_limit),
    )
    users_by_id = {u.user_id: u for u in users}

    def make(index: Any, store: Any) -> FaissCandidateGenerator:
        return FaissCandidateGenerator(
            tower,
            table,
            vectors,
            index,
            store,
            users_by_id,
            history_limit=train_settings.history_limit,
            search_k=fs.search_k,
        )

    hnsw_gen, flat_gen = make(hnsw, context.store), make(flat, context.store)
    from src.contracts.recommendation import SessionState

    with_history = [q.user_id for q in context.queries if hnsw_gen.query(q.user_id) is not None]
    overlaps, identical = [], 0
    for uid in with_history:
        a = [c.product_id for c in hnsw_gen.generate(uid, k, SessionState())]
        b = [c.product_id for c in flat_gen.generate(uid, k, SessionState())]
        overlaps.append(len(set(a) & set(b)) / max(len(b), 1))
        identical += int(a == b)
    ann = {"users": len(with_history), "mean_overlap_at_k": float(np.mean(overlaps)),
           "min_overlap_at_k": float(np.min(overlaps)), "identical_lists": identical,
           "hnsw_exact_fallbacks": hnsw_gen.exact_fallbacks,
           "hnsw_build_seconds": round(hnsw_build, 2),
           "latency_hnsw": _latency(hnsw_gen, with_history, k),
           "latency_flat": _latency(flat_gen, with_history, k)}  # fmt: skip
    logger.info("ANN agreement %s", ann)

    root = get_path("models_dir", config) / "two_tower"
    version = _next_version(root)
    best = training["history"][training["best_epoch"]]["valid"]
    model_meta = ModelMeta(
        model="two_tower", version=version, created_at=datetime.now(UTC),
        data=TrainingData(train_end=meta.train_end, valid_end=meta.valid_end,
                          n_events=int(training["train_events"])),
        metrics={"valid_full_catalog_nll": float(best["full_catalog_nll"]),
                 "valid_sampled_loss": float(best["sampled_loss"]),
                 "ann_mean_overlap_at_300": float(np.mean(overlaps))},
        params={"train": training["settings"], "faiss": fs.__dict__, "seed": get_seed(),
                "objective": training["objective"], "best_epoch": training["best_epoch"],
                "archive_sha256": training["archive_sha256"], "pilot_dir": args.pilot_dir.name},
        git_commit=_git_commit(),
    )  # fmt: skip
    version_dir = root / f"v{version}"
    write_v2(version_dir, model_meta, vocab, weights, table, vectors, hnsw, fs,
             train_settings.history_limit, {"pilot_dir": args.pilot_dir.name})  # fmt: skip
    logger.info("Wrote %s (CURRENT untouched)", version_dir)

    # Round trip through the real loader and Part D's ModelSet (temporary CURRENT only).
    from src.serving.models import ModelSet

    deps = ModelDeps(config=config, products=products, users=users, feature_store=context.store)
    direct = load(version_dir, model_meta, deps)
    with tempfile.TemporaryDirectory() as tmp:
        temp_root = Path(tmp) / "models"
        shutil.copytree(version_dir, temp_root / "two_tower" / f"v{version}")
        (temp_root / "two_tower" / CURRENT_FILE).write_text(f"v{version}\n")
        model_set = ModelSet(
            temp_root,
            deps,
            _fallbacks(),
            loaders={"two_tower": load, "session_gru": None, "deepfm": None},
        )
        served = model_set.generator
        same = all(
            [c.product_id for c in served.generate(u, k, SessionState())]
            == [c.product_id for c in direct.generate(u, k, SessionState())]
            == [c.product_id for c in hnsw_gen.generate(u, k, SessionState())]
            for u in with_history[:50]
        )
        loaded_version = model_set.versions()["two_tower"]
    logger.info("ModelSet round trip: version %s identical %s", loaded_version, same)

    catalog = CatalogIndex(products, meta.train_end)
    stats = TrainStats.build(catalog, train)
    conv = ConversionGenerator(stats, ranking)
    makers = {
        "two_tower_v2": lambda store: load(version_dir, model_meta, deps),
        "cell_popularity": lambda store: CellPopularityGenerator(stats),
        "v1_purchase_history": lambda store: PurchaseHistoryGenerator(stats),
        "v2_view_history": lambda store: ViewHistoryGenerator(stats, store),
        "v3_conversion": lambda store: conv,
    }
    primary = {n: ev.evaluate_prepared(context, m, metrics, k) for n, m in makers.items()}

    def with_fallback(store: Any) -> FallbackGenerator:
        return FallbackGenerator(
            load(version_dir, model_meta, deps), CellPopularityGenerator(stats)
        )

    fallback = ev.evaluate_prepared(context, with_fallback, metrics, k)
    counts = ("v1_purchase_history", "v2_view_history", "v3_conversion")
    best_count = max(counts, key=lambda n: primary[n].recall)
    comparisons = {}
    for other in (best_count, "cell_popularity"):
        cmp_ = ev.compare(primary["two_tower_v2"], primary[other], iterations=2000, seed=get_seed())
        comparisons[f"two_tower_v2_vs_{other}"] = {
            **cmp_.__dict__,
            "gate": ev.gate(cmp_, superiority_margin=0.02, noninferiority_margin=0.01),
        }
    result = {
        "version_dir": str(version_dir.relative_to(get_path("models_dir", config).parent)),
        "model_meta": json.loads(model_meta.model_dump_json()),
        "ann_agreement_not_recall": ann,
        "modelset_round_trip": {"loaded_version": loaded_version, "identical_top_k": same},
        "primary_generator_only": {n: r.summary() for n, r in primary.items()},
        "secondary_with_cell_popularity_fallback": {
            **fallback.summary(),
            "fallback_share": primary["two_tower_v2"].empty_candidate_queries
            / primary["two_tower_v2"].n_queries,
        },
        "best_count_variant": best_count,
        "comparisons": comparisons,
        "per_query_two_tower_v2": primary["two_tower_v2"].per_query,
    }  # fmt: skip
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    logger.info(
        "Recall@%d two_tower_v2 %.5f; report %s", k, primary["two_tower_v2"].recall, args.report
    )


def _fallbacks() -> Any:
    from src.serving.catalog import Catalog, sample_products
    from src.serving.models import Fallbacks
    from src.serving.stubs import StubRanker, StubSessionEncoder

    class _Empty:
        data_cutoff = datetime(1970, 1, 1, tzinfo=UTC)

        def generate(self, user_id: str, n: int, session: Any) -> list[Any]:
            return []

    catalog = Catalog(sample_products(10))
    return Fallbacks(
        session_encoder=StubSessionEncoder(catalog), generator=_Empty(), ranker=StubRanker()
    )


if __name__ == "__main__":
    main()

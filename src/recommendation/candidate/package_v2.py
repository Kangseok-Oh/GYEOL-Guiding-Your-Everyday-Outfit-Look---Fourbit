"""Package an already-trained, FROZEN Two-Tower run into a format-2 artifact (Part C).

No training, no metric evaluation (build_v2 evaluates; this tool never does). Reads only
products / users / train / meta.json from the archive - VALID and TEST members are never
opened. faiss + numpy only (never imports torch).

1. Verify the run files against a frozen sha256 list (``--frozen-sha256``), if given.
2. Item table + item vectors from the stored vocabulary/weights; HNSW index with
   two_tower.faiss from config (stored in artifact.json; serving reads it from there).
   ``--hnsw-ef-search`` overrides efSearch for this artifact only (recorded in meta.json);
   the frozen v4 bundle was built with 2048 (RUNBOOK.md).
3. Write a NEW models/two_tower/v<--version>/ via artifacts_v2.write_v2. CURRENT untouched.
   ModelMeta.metrics carries the frozen VALID report values verbatim (``--valid-report``),
   labelled as such; nothing is recomputed here.
4. Round trip: loader.load and Part D's ModelSet (temporary CURRENT in a temp dir) on a
   FeatureStore built from TRAIN events (as-of train_end): identical deterministic Top-K,
   >= candidate_n candidates for history users, [] for a user without history, p95 latency.

Run: uv run python -m src.recommendation.candidate.package_v2 --run-dir <frozen run> \
         --archive <zip> --version 4 --frozen-sha256 <file> --valid-report <valid_result.json> \
         --hnsw-ef-search 2048 --report <fresh>.json
"""

import argparse
import hashlib
import io
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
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
from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import Product, SplitMeta, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.artifacts_v2 import write_v2
from src.recommendation.candidate.evaluate import frame_to_events
from src.recommendation.candidate.features_v2 import ItemTable, VocabV2
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.candidate.settings import FaissSettings
from src.recommendation.candidate.tower_np import TowerWeights

logger = logging.getLogger(__name__)
RUN_FILES = ("weights.npz", "vocab.json", "report.json")


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name or "valid" in name:
        raise ValueError("package_v2 never reads VALID or TEST members.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen(run_dir: Path, sha_file: Path) -> dict[str, str]:
    """Every RUN_FILES entry must be listed in ``sha_file`` (sha256sum format) and match."""
    expected: dict[str, str] = {}
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[Path(name.lstrip("*")).name] = digest
    out = {}
    for name in RUN_FILES:
        if name not in expected:
            raise ValueError(f"{name} is not listed in {sha_file}.")
        actual = _sha256(run_dir / name)
        if actual != expected[name]:
            raise ValueError(f"Frozen hash mismatch for {name}: {actual} != {expected[name]}")
        out[name] = actual
    return out


def frozen_valid_metrics(report: dict[str, Any]) -> dict[str, float]:
    """Frozen VALID values copied verbatim (ModelMeta.metrics is 'valid 기준')."""
    groups = report["groups"]
    picks = {
        "frozen_valid_recall_at_300_pm_warm_hnsw2048": (
            "PM_warm_vcp_ge5",
            "TT_ef2048_generator_only",
        ),
        "frozen_valid_recall_at_300_pm_warm_hnsw512": ("PM_warm_vcp_ge5", "TT_generator_only"),
        "frozen_valid_recall_at_300_pm_warm_exact": (
            "PM_warm_vcp_ge5",
            "TT_exact_flat_generator_only",
        ),
        "frozen_valid_recall_at_300_all_hnsw2048": ("all", "TT_ef2048_generator_only"),
        "frozen_valid_recall_at_300_all_hnsw2048_cellpop_fallback": (
            "all",
            "TT_ef2048_plus_cellpop_fallback",
        ),
    }
    out = {key: float(groups[g]["runs"][run]["recall"]) for key, (g, run) in picks.items()}
    low, high = groups["PM_warm_vcp_ge5"]["runs"]["TT_ef2048_generator_only"]["ci95"]
    out["frozen_valid_recall_at_300_pm_warm_hnsw2048_ci95_low"] = float(low)
    out["frozen_valid_recall_at_300_pm_warm_hnsw2048_ci95_high"] = float(high)
    ci512 = groups["PM_warm_vcp_ge5"]["runs"]["TT_generator_only"].get("ci95")
    if ci512 is not None:  # efSearch 512 = the config value, primary comparison vs v2
        out["frozen_valid_recall_at_300_pm_warm_hnsw512_ci95_low"] = float(ci512[0])
        out["frozen_valid_recall_at_300_pm_warm_hnsw512_ci95_high"] = float(ci512[1])
    return out


def training_aux_weight(training: dict[str, Any]) -> float | None:
    """aux_cell_weight of a training report: ``settings.aux_cell_weight`` (train_v2,
    train_v2_holdout) or the top-level ``aux_weight`` of the experiment trainer that
    produced v4 (its packaged meta.json recorded null because only the former was read)."""
    settings = training.get("settings") or {}
    for value in (settings.get("aux_cell_weight"), training.get("aux_weight")):
        if value is not None:
            return float(value)
    return None


def _git_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def _ids(cands: list[Candidate]) -> list[str]:
    return [c.product_id for c in cands]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True, help="explicit, never reused")
    parser.add_argument("--frozen-sha256", type=Path, default=None)
    parser.add_argument("--valid-report", type=Path, default=None)
    parser.add_argument("--report", type=Path, required=True, help="fresh JSON path")
    parser.add_argument(
        "--hnsw-ef-search", type=int, default=None, help="override two_tower.faiss.hnsw_ef_search"
    )
    args = parser.parse_args()
    if args.report.exists():
        parser.error("--report exists; choose a fresh path.")
    logging.basicConfig(level="INFO", stream=sys.stdout, format="%(asctime)s %(message)s")
    config = get_config()
    fs = FaissSettings.from_config(config)
    if args.hnsw_ef_search is not None:
        if args.hnsw_ef_search < 1:
            parser.error("--hnsw-ef-search must be positive.")
        fs = replace(fs, hnsw_ef_search=args.hnsw_ef_search)
    k = fs.candidate_n
    frozen = verify_frozen(args.run_dir, args.frozen_sha256) if args.frozen_sha256 else {}
    training = json.loads((args.run_dir / "report.json").read_text(encoding="utf-8"))
    vocab = VocabV2.from_json(json.loads((args.run_dir / "vocab.json").read_text(encoding="utf-8")))
    with np.load(args.run_dir / "weights.npz", allow_pickle=False) as arrays:
        weights = {name: arrays[name] for name in arrays.files}
    tower = TowerWeights(weights)
    history_limit = int(training["settings"]["history_limit"])
    archive_sha = _sha256(args.archive)
    if training.get("archive_sha256") not in (None, archive_sha):
        raise ValueError("Archive differs from the one the run was trained on.")
    with ZipFile(args.archive) as zipped:
        meta = SplitMeta.model_validate_json(zipped.read("Twotower/meta.json"))
        train = _read(zipped, "train.parquet")
        products = [
            Product.model_validate(r) for r in _read(zipped, "products.parquet").to_dict("records")
        ]
        users = [User.model_validate(r) for r in _read(zipped, "users.parquet").to_dict("records")]
    if pd.Timestamp(vocab.cutoff) != pd.Timestamp(meta.train_end):
        raise ValueError("Vocabulary cutoff must equal SplitMeta.train_end.")
    if len(train) and train["timestamp"].max() >= meta.train_end:
        raise ValueError("TRAIN events at/after train_end (leakage).")
    table = ItemTable(vocab, products)
    vectors = tower.faiss_vectors(table.fields, table.z)
    index = faiss_v2.build_index(vectors, "hnsw", fs)
    valid_metrics = (
        frozen_valid_metrics(json.loads(args.valid_report.read_text(encoding="utf-8")))
        if args.valid_report
        else {}
    )
    root = get_path("models_dir", config) / "two_tower"
    version_dir = root / f"v{args.version}"
    if version_dir.exists():
        raise ValueError(f"{version_dir} exists; versions are immutable.")
    model_meta = ModelMeta(
        model="two_tower",
        version=args.version,
        created_at=datetime.now(UTC),
        data=TrainingData(train_end=meta.train_end, valid_end=meta.valid_end, n_events=len(train)),
        metrics=valid_metrics,
        params={
            "train": training["settings"],
            "faiss": fs.__dict__,
            "seed": get_seed(),
            "objective": training.get("objective"),
            "additional_training_term": training.get("additional_training_term"),
            "aux_cell_weight": training_aux_weight(training),
            "faiss_overrides": {"hnsw_ef_search": args.hnsw_ef_search},
            "epochs": training["best_epoch"],
            "selection": training.get("selection"),
            "archive_sha256": archive_sha,
            "run_dir": args.run_dir.name,
            "frozen_sha256": frozen,
            "metrics_source": "frozen VALID report (not recomputed)",
        },
        git_commit=_git_commit(),
    )
    write_v2(
        version_dir,
        model_meta,
        vocab,
        weights,
        table,
        vectors,
        index,
        fs,
        history_limit,
        {"run_dir": args.run_dir.name, "packaged_by": "package_v2", "frozen_sha256": frozen},
    )
    logger.info("Wrote %s (CURRENT untouched)", version_dir)

    # Round trip on a TRAIN-only FeatureStore (as of train_end).
    store = InMemoryFeatureStore(HistoryFeatureUpdater(history_limit))
    store.ingest(frame_to_events(train))
    deps = ModelDeps(config=config, products=products, users=users, feature_store=store)
    direct = load(version_dir, model_meta, deps)
    if not isinstance(direct, FaissCandidateGenerator):  # the format_version 2 path was taken
        raise TypeError(f"Expected FaissCandidateGenerator, got {type(direct).__name__}.")
    viewers = sorted(set(train.loc[train["event_type"] == "view", "user_id"]))
    sample = viewers[:: max(1, len(viewers) // 200)][:200]
    no_history = sorted({u.user_id for u in users} - set(viewers))[:1]
    from src.serving.models import ModelSet

    with tempfile.TemporaryDirectory() as tmp:
        temp_root = Path(tmp) / "models"
        shutil.copytree(version_dir, temp_root / "two_tower" / f"v{args.version}")
        (temp_root / "two_tower" / CURRENT_FILE).write_text(f"v{args.version}\n")
        model_set = ModelSet(
            temp_root,
            deps,
            _fallbacks(),
            loaders={"two_tower": load, "session_gru": None, "deepfm": None},
        )
        served = model_set.generator
        lists = [_ids(direct.generate(u, k, SessionState())) for u in sample]
        identical = all(
            _ids(served.generate(u, k, SessionState()))
            == lst
            == _ids(direct.generate(u, k, SessionState()))
            for u, lst in zip(sample, lists, strict=True)
        )
        loaded_version = model_set.versions()["two_tower"]
    registered = {p.product_id: p.registered_at for p in products}
    for u in sample[:10]:
        direct.generate(u, k, SessionState())
    times = []
    for u in (sample * 2)[:100]:
        tick = time.perf_counter()
        direct.generate(u, k, SessionState())
        times.append((time.perf_counter() - tick) * 1e3)
    checks = {
        "modelset_loaded_version": loaded_version == args.version,
        "modelset_direct_identical_deterministic": identical,
        "history_users_get_candidate_n": all(len(lst) == k for lst in lists),
        "no_duplicates": all(len(set(lst)) == len(lst) for lst in lists),
        "candidates_registered_by_train_end": all(
            registered[p] <= meta.train_end for lst in lists for p in lst
        ),
        "user_without_history_gets_empty": all(
            direct.generate(u, k, SessionState()) == [] for u in no_history
        ),
        "p95_under_100ms": float(np.percentile(times, 95)) < 100.0,
        "exact_fallbacks_zero": direct.exact_fallbacks == 0,
    }
    result = {
        "version_dir": str(version_dir),
        "dim": tower.dim,
        "n_items": len(table),
        "faiss": fs.__dict__,
        "frozen_sha256_verified": frozen,
        "frozen_valid_metrics_recorded": valid_metrics,
        "sample_history_users": len(sample),
        "latency_ms": {
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
        },
        "checks": checks,
        "all_passed": all(checks.values()),
        "valid_or_test_read": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Round trip checks %s", checks)
    if not result["all_passed"]:
        raise SystemExit("Packaging round-trip checks failed (artifact kept for inspection).")


def _fallbacks() -> Any:
    """Same stubs as build_v2; an empty fallback generator makes a silent fallback visible
    (served lists would be empty and the identical-lists check would fail)."""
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

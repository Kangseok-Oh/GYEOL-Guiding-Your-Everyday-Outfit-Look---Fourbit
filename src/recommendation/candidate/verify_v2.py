"""Verify a Two-Tower v2 FAISS artifact end to end on a teammate's machine (no torch).

Checks, in order (exit code 1 on any failure):
1. artifact.json checksums and meta.json (ModelMeta) of models/two_tower/v<N>.
2. Loading through Part D's real ModelSet (src/serving/models.py), using a TEMPORARY
   copy of the version with a temporary CURRENT - the real models/two_tower/CURRENT is
   never read or written.
3. FAISS candidate generation: for users with history, >= recommendation.candidate_n
   unique candidates, all registered by the artifact cutoff, deterministic, p95 latency.
4. Cold user (no history) -> [] from Stage 1 (Part D's popular/trending fallback serves them).
5. Part C popularity strategy (Part D's popular_items) returns a deterministic list.

Data comes from configs/config.yaml paths (products, users, events). Only events strictly
before the artifact's data cutoff are read (pyarrow filter), so no future/TEST rows are used.

Run: uv run python -m src.recommendation.candidate.verify_v2 --version-dir models/two_tower/v2
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.common.config import get_config, get_path
from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelDeps, ModelMeta
from src.contracts.popularity import PopularityParams
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Product, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate.artifacts_v2 import ARTIFACT_FILE, FILES, _sha256
from src.recommendation.candidate.evaluate import frame_to_events
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.popular_strategy import PopularRecommender


def _events_before(path: Path, cutoff: datetime) -> Any:
    dataset = ds.dataset(path, format="parquet")
    stamp = pa.scalar(cutoff, type=dataset.schema.field("timestamp").type)
    return dataset.to_table(filter=pc.field("timestamp") < stamp).to_pandas()


class _Empty:
    def generate(self, user_id: str, n: int, session: SessionState) -> list[Any]:
        return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version-dir", type=Path, required=True)
    parser.add_argument("--users", type=int, default=100, help="history users to sample")
    args = parser.parse_args()
    config = get_config()
    k = int(config["recommendation"]["candidate_n"])
    vdir: Path = args.version_dir
    report: dict[str, Any] = {"version_dir": str(vdir), "checks": {}}
    ok = True

    def check(name: str, passed: bool, detail: Any = None) -> None:
        nonlocal ok
        ok = ok and passed
        report["checks"][name] = {"pass": passed, "detail": detail}

    artifact = json.loads((vdir / ARTIFACT_FILE).read_text(encoding="utf-8"))
    bad = [f for f in FILES if _sha256(vdir / f) != artifact["sha256"][f]]
    check("checksums", not bad, {"files": list(FILES), "mismatched": bad})
    meta = ModelMeta.model_validate_json((vdir / META_FILE).read_text(encoding="utf-8"))
    check(
        "meta",
        meta.model == "two_tower" and vdir.name == f"v{meta.version}",
        {
            "version": meta.version,
            "train_end": meta.data.train_end.isoformat(),
            "valid_end": meta.data.valid_end.isoformat(),
            "metrics": meta.metrics,
            "objective": meta.params.get("objective"),
        },
    )

    import pandas as pd

    products = [
        Product.model_validate(r)
        for r in pd.read_parquet(get_path("products", config)).to_dict("records")
    ]
    users = [
        User.model_validate(r)
        for r in pd.read_parquet(get_path("users", config)).to_dict("records")
    ]
    events = _events_before(get_path("events", config), meta.data.train_end)
    store = InMemoryFeatureStore(HistoryFeatureUpdater.from_config(config))
    store.ingest(frame_to_events(events))
    deps = ModelDeps(config=config, products=products, users=users, feature_store=store)

    from src.serving.catalog import Catalog, sample_products
    from src.serving.models import Fallbacks, ModelSet
    from src.serving.stubs import StubRanker, StubSessionEncoder

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "models"
        shutil.copytree(vdir, root / "two_tower" / vdir.name)
        (root / "two_tower" / CURRENT_FILE).write_text(f"{vdir.name}\n")
        cat = Catalog(sample_products(5))
        models = ModelSet(
            root,
            deps,
            Fallbacks(StubSessionEncoder(cat), _Empty(), StubRanker()),
            loaders={"two_tower": load, "session_gru": None, "deepfm": None},
        )
        check(
            "modelset_load",
            models.versions()["two_tower"] == meta.version,
            {"loaded_version": models.versions()["two_tower"]},
        )
        gen = models.generator
        registered = {p.product_id: p.registered_at for p in products}
        with_history = sorted(
            {u for u in events["user_id"].unique() if store.get(str(u)).recent_views}
        )[: args.users]
        sizes, valid, deterministic, times = [], True, True, []
        for i, uid in enumerate(with_history):
            tick = time.perf_counter()
            out = gen.generate(uid, k, SessionState())
            times.append((time.perf_counter() - tick) * 1000)
            ids = [c.product_id for c in out]
            sizes.append(len(set(ids)))
            valid &= all(registered[p] <= meta.data.train_end for p in ids)
            if i < 10:
                deterministic &= ids == [c.product_id for c in gen.generate(uid, k, SessionState())]
        check(
            "candidates_ge_k",
            bool(sizes) and min(sizes) >= k,
            {"users": len(sizes), "k": k, "min_unique": min(sizes, default=0)},
        )
        check("candidates_registered_by_cutoff", valid)
        check("deterministic", deterministic)
        lat = times[10:] or times
        check(
            "latency_p95_under_100ms",
            float(np.percentile(lat, 95)) < 100.0,
            {
                "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)),
                "calls": len(lat),
            },
        )
        check("cold_user_empty_stage1", gen.generate("U_NO_HISTORY_CHECK", k, SessionState()) == [])

    popular = PopularRecommender(
        events=lambda: events,
        now=lambda: meta.data.train_end,
        products=products,
        feature_store=store,
        params=PopularityParams.from_config(config),
    )
    first = [i.product_id for i in popular.recommend("U_NO_HISTORY_CHECK", 50).items]
    again = [i.product_id for i in popular.recommend("U_NO_HISTORY_CHECK", 50).items]
    check("popular_strategy", len(first) == 50 and first == again, {"top5": first[:5]})
    report["ok"] = ok
    report["checked_at"] = datetime.now(UTC).isoformat()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

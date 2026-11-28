"""Validate staged retrained versions with the production loaders and Part D's ModelSet.

    python -m src.pipeline.retrain.validate --staging S --models-dir M --data-dir D \
        --new two_tower=v7 [--new deepfm=v4 ...] --report out.json

Builds a throwaway models dir: each new version from staging, every other model at its
CURRENT version from M (copied, never modified). Then
  1. each new version through its own loader (src/recommendation/<pkg>/loader.py),
  2. all models through ModelSet via the offline runner (as_of = the new data's
     train_end, so Part D's train_end gate is exercised) and an end-to-end
     recommendation for a sample of users with history.
A model passes only if both steps pass. Reads the job's data dir only (train part).
"""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import pandas as pd

from src.common.config import get_config
from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelDeps, ModelMeta
from src.contracts.recommendation import SessionEncoder
from src.contracts.schemas import Product, SplitMeta, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.pipeline.monitor.registry import read_current
from src.recommendation.pipeline import OfflineRunner, events_from_frame
from src.serving.models import LOAD_ORDER, import_loader

logger = logging.getLogger(__name__)
SAMPLE_USERS = 20


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--new", action="append", required=True, help="model=v<N>")
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    new = dict(item.split("=", 1) for item in a.new)
    config = get_config()
    split = SplitMeta.model_validate_json((a.data_dir / "meta.json").read_text("utf-8"))
    report: dict[str, Any] = {"models": {m: {"ok": False} for m in new}}
    root = Path(tempfile.mkdtemp(prefix="ct_validate_")) / "models"
    try:
        expected: dict[str, int | None] = {}
        for model in LOAD_ORDER:
            if model in new:
                src, name = a.staging / model / new[model], new[model]
            elif (current := read_current(a.models_dir, model)) is not None:
                src, name = current.path, current.path.name
            else:
                expected[model] = None
                continue
            shutil.copytree(src, root / model / name)
            (root / model / CURRENT_FILE).write_text(f"{name}\n", encoding="utf-8")
            expected[model] = int(name[1:])
        cfg = json.loads(json.dumps(config, default=str))
        cfg["paths"]["models_dir"] = str(root)
        products = [
            Product.model_validate(r)
            for r in pd.read_parquet(a.data_dir / "products.parquet").to_dict("records")
        ]
        users = [
            User.model_validate(r)
            for r in pd.read_parquet(a.data_dir / "users.parquet").to_dict("records")
        ]
        events = pd.read_parquet(a.data_dir / "train.parquet")
        store = InMemoryFeatureStore(HistoryFeatureUpdater.from_config(cfg))
        store.ingest(events_from_frame(events))
        encoder: SessionEncoder | None = None
        # 1. each model through its own production loader (dependency order)
        for model in LOAD_ORDER:
            if expected.get(model) is None:
                continue
            vdir = root / model / f"v{expected[model]}"
            meta = ModelMeta.model_validate_json((vdir / META_FILE).read_text("utf-8"))
            loader = import_loader(model)
            deps = ModelDeps(
                config=cfg,
                products=products,
                users=users,
                feature_store=store,
                session_encoder=encoder,
            )
            try:
                if loader is None:
                    raise RuntimeError("no loader module")
                obj = loader(vdir, meta, deps)
                if model == "session_gru":
                    encoder = cast(SessionEncoder, obj)
                if model in new:
                    report["models"][model].update(loader=type(obj).__name__)
            except Exception as error:  # noqa: BLE001
                if model in new:
                    report["models"][model]["error"] = f"loader: {error}"
                else:
                    raise
        if any("error" in r for r in report["models"].values()):
            return _finish(a.report, report, 1)
        # 2. Part D ModelSet + end-to-end recommendation (offline runner, as_of = train_end)
        runner = OfflineRunner.from_events(cfg, events, split.train_end)
        versions = runner.services.models.versions()
        report["modelset_versions"] = versions
        warm = [
            u
            for u in sorted(events["user_id"].unique())
            if runner.services.feature_store.get(u).n_events_total >= 5
        ]
        sample = warm[:: max(1, len(warm) // SAMPLE_USERS)][:SAMPLE_USERS]
        results = runner.run(sample, 50, with_trace=True)
        n_items = [len(r.items) for r in results]
        n_cands = [len(r.trace.candidates) if r.trace else 0 for r in results]
        scores = [i.score for r in results for i in r.items if str(i.reason) == "personalized"]
        e2e_ok = (
            versions == {m: expected.get(m) for m in LOAD_ORDER}
            and len(sample) > 0
            and all(n == 50 for n in n_items)
            and any(n > 0 for n in n_cands)
            and all(0.0 < s < 1.0 for s in scores)
        )
        summary = (
            f"ModelSet {versions}, {len(sample)} users x 50 items, candidates/user "
            f"min {min(n_cands, default=0)}, personalized scores {len(scores)} in (0,1)"
        )
        report["e2e"] = {"ok": e2e_ok, "summary": summary, "items": n_items, "candidates": n_cands}
        for model in new:
            report["models"][model].update(ok=e2e_ok, summary=summary)
            if not e2e_ok:
                report["models"][model]["error"] = f"end-to-end check failed: {summary}"
        return _finish(a.report, report, 0 if e2e_ok else 1)
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


def _finish(path: Path, report: dict[str, Any], code: int) -> int:
    """Per-model verdicts live in the report; the exit code is 0 whenever it was written
    (non-zero only for a crash), so one failing model never hides the others."""
    report["all_ok"] = code == 0
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

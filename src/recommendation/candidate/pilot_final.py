"""One authorized BCE baseline on Part A's final dataset; experimental only.

Reuses the existing pilot pipeline (run_pilot, score_diagnostics, save_result) with
the same fixed settings as the November-12 comparison, so results stay comparable.
Shared config, contracts, datasets, official artifacts and CURRENT are untouched.
TEST members are listed by name only and never opened.
"""

import argparse
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd
import torch

from src.common.seed import get_seed
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Product, SplitMeta
from src.recommendation.candidate.pilot import PilotSettings, parquet_member, run_pilot
from src.recommendation.candidate.pilot_checkpoint import restore_experiment
from src.recommendation.candidate.pilot_compare import (
    configure_live_logging,
    save_result,
    score_diagnostics,
)
from src.recommendation.candidate.retrieval import InMemoryCandidateGenerator

logger = logging.getLogger(__name__)

PREFIX = "Twotower/"
REQUIRED = ("meta.json", "two_tower_train.parquet", "two_tower_valid.parquet", "products.parquet")
RESERVED = ("test.parquet", "two_tower_test.parquet")
# Audited final-dataset counts: (rows, positives)
EXPECTED = {"train": (111020, 22204), "valid": (13785, 2757)}


def archive_preflight(archive: Path) -> dict[str, Any]:
    """Fail before fitting unless layout, SplitMeta and sample boundaries all hold."""
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        missing = [m for m in REQUIRED if PREFIX + m not in names]
        if missing:
            raise ValueError(f"Archive layout differs; missing {missing}. No guessing.")
        meta = SplitMeta.model_validate(json.loads(zipped.read(PREFIX + "meta.json")))
        boundaries: dict[str, Any] = {}
        for split in ("train", "valid"):
            with parquet_member(zipped, f"{PREFIX}two_tower_{split}.parquet") as parquet:
                table = parquet.read(columns=["label", "timestamp"])
            frame = table.to_pandas()
            lo, hi = frame["timestamp"].min(), frame["timestamp"].max()
            rows, positives = len(frame), int(frame["label"].sum())
            if (rows, positives) != EXPECTED[split]:
                raise ValueError(f"{split} counts {(rows, positives)} != {EXPECTED[split]}")
            train_end, valid_end = pd.Timestamp(meta.train_end), pd.Timestamp(meta.valid_end)
            ok = hi < train_end if split == "train" else train_end <= lo and hi < valid_end
            if not ok:
                raise ValueError(f"{split} samples violate SplitMeta boundaries")
            boundaries[split] = {"rows": rows, "positives": positives,
                                 "min": lo.isoformat(), "max": hi.isoformat()}  # fmt: skip
        sidecar = PREFIX + "two_tower_meta.json"
        if sidecar in names:
            side = json.loads(zipped.read(sidecar))
            if (pd.Timestamp(side["train_end"]), pd.Timestamp(side["valid_end"])) != (
                pd.Timestamp(meta.train_end),
                pd.Timestamp(meta.valid_end),
            ):
                raise ValueError("two_tower_meta.json boundaries differ from meta.json")
    return {
        "archive": str(archive.resolve()),
        "archive_sha256": digest,
        "members": sorted(names),
        "reserved_members_present_not_opened": [m for m in RESERVED if PREFIX + m in names],
        "split_meta": meta.model_dump(mode="json"),
        "sample_boundaries": boundaries,
    }


def generator_top300(directory: Path, archive: Path, user_id: str) -> list[dict[str, Any]]:
    """Top-300 through the production InMemoryCandidateGenerator from the reloaded pilot."""
    model, info = restore_experiment(directory)
    with ZipFile(archive) as zipped, parquet_member(zipped, PREFIX + "products.parquet") as parquet:
        records = parquet.read().to_pylist()
    catalog = [Product.model_validate(r) for r in records if r["product_id"] in info.item_mapping]
    generator = InMemoryCandidateGenerator(model, info.user_mapping, info.item_mapping, catalog)
    return [c.model_dump() for c in generator.generate(user_id, 300, SessionState())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.output_dir
    if out.exists() or out.parent.name != "_pilots" or out.parent.parent.name != "models":
        parser.error("Choose a fresh models/_pilots/<run> output directory")
    configure_live_logging("INFO")
    settings = PilotSettings(
        archive=args.archive,
        train_rows=EXPECTED["train"][0],
        valid_rows=EXPECTED["valid"][0],
        read_batch_size=20000,
        embedding_dim=16,
        learning_rate=0.01,
        batch_size=4096,
        epochs=3,
        threads=2,
        seed=get_seed(),
        max_steps=math.ceil(EXPECTED["train"][0] / 4096) * 3,
        weight_decay=1e-5,
        embedding_l2=0,
    )
    started = time.perf_counter()
    logger.info("Startup: final-dataset BCE baseline settings=%s", asdict(settings))
    preflight = archive_preflight(settings.archive)
    logger.info("Preflight OK: sha256=%s boundaries=%s", preflight["archive_sha256"],
                preflight["sample_boundaries"])  # fmt: skip
    result = run_pilot(settings, grouped_diagnostics=True)
    # Replace run_pilot's historical (earlier-archive) claims with this dataset's audit.
    result.report.update(
        experiment_mode="BCE",
        archive_preflight=preflight,
        selection_bias="TRAIN-known IDs and Part A's supplied 1:4 negatives only",
        registration_filter={
            "applied": False,
            "reason": "Audit of the final dataset found 0 pre-registration events and 0 "
            "negatives registered after their sample timestamp; nothing to filter.",
        },
        artifact_save={
            "status": "experimental_only",
            "reason": "Pilot checkpoint under models/_pilots; no ModelMeta, official "
            "version or CURRENT. Official metrics.py and training config do not exist yet.",
        },
        limitations=[
            "ID-only model: VALID users/items unseen in TRAIN cannot be scored; BCE and "
            "ordering are conditional on TRAIN-known IDs (coverage reported).",
            "BCE uses supplied random 1:4 negatives; ordering is a same-user/same-timestamp "
            "diagnostic, not AUC or Recall@300.",
            "Checkpoint chosen by VALID BCE including epoch 0; VALID never used for "
            "gradients or mappings. TEST never opened.",
            "Generation code provenance (commit) for the archive is not recorded by Part A.",
        ],
    )
    result.report["selected_diagnostics"] = score_diagnostics(result, settings)
    save_result(result, settings, out)
    user = result.report["demo_user_id"]
    via_generator = generator_top300(out, settings.archive, user)
    pilot_top = result.report["reload_demo"]["top_300"]
    same = [(c["product_id"], c["score"]) for c in via_generator] == [
        (c["product_id"], c["score"]) for c in pilot_top
    ]
    if not same:
        raise ValueError("InMemoryCandidateGenerator Top-300 differs from pilot ranking")
    result.report["generator_top300_check"] = {
        "user_id": user,
        "count": len(via_generator),
        "identical_ids_and_scores_to_reload_demo": same,
        "torch_threads": torch.get_num_threads(),
    }
    result.report["total_experiment_seconds"] = time.perf_counter() - started
    (out / "report.json").write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Report: %s", out / "report.json")


if __name__ == "__main__":
    main()

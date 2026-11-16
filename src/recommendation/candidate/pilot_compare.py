"""One authorized November-12 comparison; fixed settings, no search or activation.

Explicit pilot settings are authorized by the experiment request; shared config
is untouched. TEST payloads and full event records are never opened.
"""

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zipfile import ZipFile

import torch

from src.common.seed import get_seed
from src.recommendation.candidate.pilot import (
    PilotResult,
    PilotSettings,
    encode_pairs,
    parquet_member,
    run_pilot,
    sample_archive,
)
from src.recommendation.candidate.pilot_checkpoint import save_experiment, verify_demo
from src.recommendation.candidate.pilot_pairwise import (
    encode_triplets,
    evaluate_triplets,
    run_pairwise,
)

logger = logging.getLogger(__name__)


def configure_live_logging(level: str) -> None:
    """CLI-only stdout handler; StreamHandler flushes after every record."""
    logging.basicConfig(
        level=level,
        stream=sys.stdout,
        force=True,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def archive_preflight(settings: PilotSettings) -> dict[str, Any]:
    """Fail before fitting unless complete corrected splits match the request."""
    logger.info("Archive validation started: %s", settings.archive)
    if settings.archive.name != "Twotower-20261112T150158Z-1-001.zip":
        raise ValueError("This comparison requires the November 12 archive, never November 11")
    with settings.archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    result: dict[str, Any] = {"archive_sha256": digest, "members": [], "splits": {}}
    logger.info("Archive SHA-256=%s; validating TRAIN/VALID only", digest)
    with ZipFile(settings.archive) as archive:
        result["members"] = [
            {"name": i.filename, "bytes": i.file_size, "crc32": f"{i.CRC:08x}"}
            for i in archive.infolist()
        ]
        meta = json.loads(archive.read("Twotower/meta.json"))
        if (
            meta.get("negative_exclusion")
            != "products_purchased_by_user_at_or_before_sample_timestamp"
        ):
            raise ValueError("Expected corrected temporal negative-exclusion metadata")
        result["source_metadata"] = meta
        logger.info("Data loading started for preflight")
        split_counts: list[tuple[Literal["train", "valid"], int]] = [
            ("train", settings.train_rows),
            ("valid", settings.valid_rows),
        ]
        samples = {
            split: sample_archive(
                archive,
                split,
                limit=count,
                read_batch_size=settings.read_batch_size,
                seed=settings.seed,
            )
            for split, count in split_counts
        }
        logger.info("Data loading complete; mapping creation started")
        users = {u: i for i, u in enumerate(sorted({r.user_id for r in samples["train"].rows}))}
        items = {p: i for i, p in enumerate(sorted({r.product_id for r in samples["train"].rows}))}
        if (len(users), len(items)) != (9037, 76297):
            raise ValueError("Corrected TRAIN-only mapping sizes differ")
        logger.info("Mapping creation complete: users=%d items=%d", len(users), len(items))
        expected_counts: list[tuple[Literal["train", "valid"], tuple[int, int]]] = [
            ("train", (172490, 34498)),
            ("valid", (21560, 4312)),
        ]
        for split, expected in expected_counts:
            sample = samples[split]
            if (len(sample.rows), sum(r.label for r in sample.rows)) != expected:
                raise ValueError(f"Unexpected {split} sample/label counts")
            if sample.provenance["source_rows"] != expected[0]:
                raise ValueError("Full splits required")
            triples = encode_triplets(sample.rows, users, items)
            _, coverage = encode_pairs(sample.rows, users, items)
            if split == "valid" and coverage["known_both_rows"] != 13692:
                raise ValueError("Unexpected both-known VALID coverage")
            with archive.open(sample.provenance["member"]) as source:
                member_digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    member_digest.update(chunk)
                member_hash = member_digest.hexdigest()
            result["splits"][split] = {
                **sample.provenance,
                "sha256": member_hash,
                "coverage": coverage,
                "grouping": triples.summary,
            }
        train_max = max(r.timestamp for r in samples["train"].rows)
        valid_min = min(r.timestamp for r in samples["valid"].rows)
        valid_max = max(r.timestamp for r in samples["valid"].rows)
        if not train_max < datetime.fromisoformat(meta["train_end"]) <= valid_min:
            raise ValueError("TRAIN/VALID boundary mismatch")
        if not valid_max < datetime.fromisoformat(meta["valid_end"]):
            raise ValueError("VALID exceeds declared boundary")
        # Catalog is provenance only; no attributes become model inputs or filters.
        with parquet_member(archive, "Twotower/products.parquet") as parquet:
            result["catalog_schema"] = str(parquet.schema_arrow)
            registrations = {}
            for batch in parquet.iter_batches(
                columns=["product_id", "registered_at"], batch_size=settings.read_batch_size
            ):
                for row in batch.to_pylist():
                    pid = row["product_id"]
                    if pid in registrations:
                        raise ValueError("Duplicate catalog IDs require Part A clarification")
                    registrations[pid] = row["registered_at"]
        for split, sample in samples.items():
            before: Counter[str] = Counter()
            for row in sample.rows:
                registered = registrations[row.product_id]
                # Source catalog uses naive Asia/Seoul wall times; disclose assumption.
                stamp = row.timestamp if registered.tzinfo else row.timestamp.replace(tzinfo=None)
                if registered > stamp:
                    before[str(row.label)] += 1
            result["splits"][split]["pre_registration_rows_by_label"] = dict(before)
    result["test_access"] = (
        "Central-directory inventory and opaque ZIP hash only; TEST never opened"
    )
    result["catalog_time_handling"] = (
        "Corrected source catalog is timezone-aware Asia/Seoul; direct aware comparison. "
        "Naive fallback, if needed for other sources, assumes Asia/Seoul wall time."
    )
    logger.info(
        "Archive validation complete: exact counts, schema, 1:4 groups, mappings, "
        "coverage, chronology checked"
    )
    return result


def score_diagnostics(result: PilotResult, settings: PilotSettings) -> dict[str, Any]:
    """Describe selected scores and train-prior BCE on exactly the scorable rows."""
    logger.info("%s selected-checkpoint validation started", result.report["experiment_mode"])
    with ZipFile(settings.archive) as archive:
        train = sample_archive(
            archive,
            "train",
            limit=settings.train_rows,
            read_batch_size=settings.read_batch_size,
            seed=settings.seed,
        )
        valid = sample_archive(
            archive,
            "valid",
            limit=settings.valid_rows,
            read_batch_size=settings.read_batch_size,
            seed=settings.seed,
        )
    diagnostics: dict[str, Any] = {}
    prior = sum(r.label for r in train.rows) / len(train.rows)
    for split, sample in (("train", train), ("valid", valid)):
        pairs, summary = encode_pairs(sample.rows, result.user_mapping, result.item_mapping)
        triples = encode_triplets(sample.rows, result.user_mapping, result.item_mapping)
        entry = {
            "ordering": evaluate_triplets(result.model, triples, settings.batch_size),
            "excluded_cold_start_positives": summary["positives"] - summary["known_both_positives"],
        }
        if split == "valid":
            with torch.no_grad():
                scores = torch.cat(
                    [
                        result.model(
                            pairs.users[i : i + settings.batch_size],
                            pairs.items[i : i + settings.batch_size],
                        )
                        for i in range(0, len(pairs.labels), settings.batch_size)
                    ]
                ).double()
            distributions = {}
            for label, name in ((None, "all"), (1, "positive"), (0, "negative")):
                selected = scores if label is None else scores[pairs.labels == label]
                distributions[name] = {
                    "count": len(selected),
                    "mean": float(selected.mean()),
                    "std_population": float(selected.std(unbiased=False)),
                    "quantiles_min_p05_p25_p50_p75_p95_max": torch.quantile(
                        selected,
                        torch.tensor([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1], dtype=torch.float64),
                    ).tolist(),
                }
            entry["logit_distributions"] = distributions
            entry["constant_train_prior_bce"] = {
                "probability": prior,
                "denominator": len(pairs.labels),
                "positives": summary["known_both_positives"],
                "negatives": summary["known_both_negatives"],
                "bce": -(
                    summary["known_both_positives"] * math.log(prior)
                    + summary["known_both_negatives"] * math.log1p(-prior)
                )
                / len(pairs.labels),
            }
        diagnostics[split] = entry
    logger.info("%s selected-checkpoint validation complete", result.report["experiment_mode"])
    return diagnostics


def save_result(result: PilotResult, settings: PilotSettings, directory: Path) -> None:
    """Save an isolated experimental checkpoint and verify exact inference reloads."""
    logger.info("Checkpoint saving started: %s", directory)
    save_experiment(
        directory, result.model, result.user_mapping, result.item_mapping, result.report
    )
    logger.info("Checkpoint saving complete; reload verification started")
    result.report["reload_demo"] = verify_demo(
        directory,
        settings_archive=str(settings.archive),
        user_id=result.report["demo_user_id"],
        batch_size=settings.read_batch_size,
        original_model=result.model,
    )
    logger.info(
        "Reload verification complete: exact Top-10/300, two independent restores and pre-save"
    )
    (directory / "report.json").write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Fit each objective once; refuse existing output directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bce-dir", type=Path, required=True)
    parser.add_argument("--pairwise-dir", type=Path, required=True)
    parser.add_argument(
        "--log-level", choices=("INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO"
    )
    args = parser.parse_args()
    for directory in (args.bce_dir, args.pairwise_dir):
        if (
            directory.exists()
            or directory.parent.name != "_pilots"
            or directory.parent.parent.name != "models"
        ):
            parser.error("Choose fresh distinct models/_pilots/<run> output directories")
    if args.bce_dir.resolve() == args.pairwise_dir.resolve():
        parser.error("Output directories must differ")
    configure_live_logging(args.log_level)
    settings = PilotSettings(
        archive=args.archive,
        train_rows=172490,
        valid_rows=21560,
        read_batch_size=20000,
        embedding_dim=16,
        learning_rate=0.01,
        batch_size=4096,
        epochs=3,
        threads=2,
        seed=get_seed(),
        max_steps=129,
        weight_decay=1e-5,
        embedding_l2=0,
    )
    logger.info(
        "Startup: archive=%s modes=BCE then Pairwise device=cpu seed=%d dim=16 "
        "Adam lr=0.01 weight_decay=1e-5 batch=4096 epochs=3 threads=2 "
        "TRAIN=172490 (34498+/137992-) VALID=21560 (4312+/17248-) "
        "TRAIN-only mappings expected users=9037 items=76297",
        args.archive,
        settings.seed,
    )
    preflight = archive_preflight(settings)
    limitations = [
        "Corrected source metadata declares past-only purchase exclusions and "
        "registration eligibility; generator source/preference rules are unavailable, "
        "so not independently certified leakage-free.",
        "SplitMeta incompatibility persists: source counts purchase groups, not "
        "complete event splits, with extra metadata fields. No production metadata "
        "invented.",
        "Corrected catalog timestamps are aware Asia/Seoul; full historical catalog "
        "eligibility is not certified. Retrieval uses TRAIN-known catalog IDs without "
        "historical filtering.",
        "Repeat-purchase policy remains unresolved: source excludes past purchases "
        "from negatives; serving may permit/filter repeats differently.",
        "Absent impression evidence prevents CTR/nonclick-negative validation; "
        "incomplete image coverage remains unresolved and no image features are used.",
        "Conditional known-ID VALID only; excluded cold-start positives disclosed. "
        "Ordering is a supplied-negative diagnostic, not AUC or Recall@300.",
        "No TEST payload or full event records opened. Source data unchanged; no "
        "CURRENT or production activation.",
    ]
    results = []
    for mode, directory in (("BCE", args.bce_dir), ("Pairwise", args.pairwise_dir)):
        started = time.perf_counter()
        logger.info("%s experiment started: fixed settings=%s", mode, asdict(settings))
        result = (
            run_pilot(settings, grouped_diagnostics=True)
            if mode == "BCE"
            else run_pairwise(settings, args.bce_dir)
        )
        result.report.update(
            experiment_mode=mode, archive_preflight=preflight, limitations=limitations
        )
        # Replace obsolete historical claims from the earlier archive, without source repair.
        result.report["selection_bias"] = (
            "Known TRAIN IDs and supplied corrected sampled negatives only"
        )
        result.report["registration_filter"] = {
            "applied": False,
            "reason": "Source supplied as-is; see current preflight audit",
        }
        if mode == "Pairwise":
            result.report["comparison_caveats"] = [
                "Same initialization, TRAIN mappings, settings and 43 updates/epoch; "
                "different objective scales and row vs intact-group batching.",
                "137992 pairwise comparisons vs 172490 BCE rows/epoch; positives "
                "reused four times.",
                "Checkpoint selection unchanged: BCE minimizes VALID BCE; pairwise "
                "minimizes VALID pair loss, including epoch 0.",
                "Corrected November-12 provenance supersedes prior archive temporal "
                "claims; remaining limitations recorded separately.",
            ]
        result.report["selected_diagnostics"] = score_diagnostics(result, settings)
        result.report["budget_verification"] = {
            "rows_per_epoch": settings.train_rows,
            "updates_per_epoch": 43,
            "total_updates": result.report["optimizer_steps"],
            "all_examples_participate": True,
            "mechanism": "Full randperm rows"
            if mode == "BCE"
            else "Full randperm groups, all 4 negatives retained",
        }
        save_result(result, settings, directory)
        result.report["total_experiment_seconds"] = time.perf_counter() - started
        (directory / "report.json").write_text(
            json.dumps(result.report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        results.append(result)
    if results[0].report["initial_state_sha256"] != results[1].report["initial_state_sha256"]:
        raise ValueError("Initialization fingerprints differ")
    logger.info(
        "Final side-by-side: objective | best epoch | VALID BCE | ranking wins/total (rate)"
    )
    for result in results:
        report = result.report
        epoch = report["best_validation_epoch"]
        history = report["history"][epoch]
        order = report["selected_diagnostics"]["valid"]["ordering"]
        logger.info(
            "%s | %d | %.9f | %d/%d (%.6f%%)",
            report["experiment_mode"],
            epoch,
            history["valid_known_ids_bce"],
            order["wins"],
            order["pairs"],
            100 * order["strict_win_fraction"],
        )
    logger.info(
        "Comparison complete. Testing is a separate pytest/Ruff/mypy stage; no extra "
        "fitting authorized."
    )


if __name__ == "__main__":
    main()

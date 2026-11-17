"""Bounded real-data CPU pilot; never a production training/activation command.

Explicit CLI settings are a pilot-only exception authorized by the task. Shared
configuration, datasets and metrics implementations are not changed. See PILOT.md.
"""

import argparse
import hashlib
import json
import logging
import math
import platform
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from src.common.log import get_logger
from src.common.seed import derive_seed, get_seed, make_rng, set_seed
from src.contracts.schemas import SplitMeta, TwoTowerSample
from src.recommendation.candidate.model import TwoTowerModel

logger = get_logger(__name__)


@dataclass(frozen=True)
class PilotSettings:
    """All experiment/resource settings come explicitly from the pilot caller."""

    archive: Path
    train_rows: int
    valid_rows: int
    read_batch_size: int
    embedding_dim: int
    learning_rate: float
    batch_size: int
    epochs: int
    threads: int
    seed: int
    max_steps: int
    weight_decay: float = 0.0
    embedding_l2: float = 0.0

    def validate(self) -> None:
        for key, value in asdict(self).items():
            if key in {"weight_decay", "embedding_l2"}:
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be finite and nonnegative")
            elif key not in {"archive", "seed"} and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be finite and positive")
        if self.seed != get_seed():
            raise ValueError("This controlled experiment requires the configured seed")
        if math.ceil(self.train_rows / self.batch_size) * self.epochs > self.max_steps:
            raise ValueError(
                "Requested epochs exceed max_steps; reduce rows/epochs or raise budget"
            )


@dataclass(frozen=True)
class PilotSample:
    """Only the selected bounded rows, plus their provenance."""

    rows: list[TwoTowerSample]
    provenance: dict[str, Any]


@dataclass(frozen=True)
class EncodedPairs:
    """Known training IDs only; excluded validation rows never get embeddings."""

    users: Tensor
    items: Tensor
    labels: Tensor


@dataclass(frozen=True)
class PilotResult:
    """In-memory experimental model; official ModelMeta remains unavailable."""

    model: TwoTowerModel
    user_mapping: dict[str, int]
    item_mapping: dict[str, int]
    report: dict[str, Any]


@contextmanager
def parquet_member(archive: ZipFile, member: str) -> Iterator[pq.ParquetFile]:
    """Seekable disk scratch prevents repeated DEFLATE seeks; never extracts paths.

    One member at a time, automatically removed on success/failure. Copy buffer
    is 1 MiB; scratch disk use is at most the current member's uncompressed size.
    This is transport only, not a changed/preprocessed dataset.
    """
    with archive.open(member) as source, tempfile.TemporaryFile() as scratch:
        shutil.copyfileobj(source, scratch, length=1024 * 1024)
        scratch.seek(0)
        yield pq.ParquetFile(scratch)


def sample_archive(
    archive: ZipFile,
    split: Literal["train", "valid"],
    *,
    limit: int,
    read_batch_size: int,
    seed: int,
) -> PilotSample:
    """Uniform row offsets over the full split, independent of labels/IDs/time.

    Python random.sample(range(...)) avoids a population-sized permutation.
    Only selected rows and a decoded batch are retained; all row groups are eligible.
    """
    if split not in {"train", "valid"}:
        raise ValueError("Only train/valid are allowed")
    if min(limit, read_batch_size) < 1:
        raise ValueError("Require positive limit and read_batch_size")
    member = f"Twotower/two_tower_{split}.parquet"
    info = archive.getinfo(member)
    if info.flag_bits & 1:
        raise ValueError("Encrypted Parquet members are unsupported")
    with parquet_member(archive, member) as parquet:
        schema = parquet.schema_arrow
        columns = list(TwoTowerSample.model_fields)
        if set(schema.names) != set(columns):
            raise ValueError("Parquet columns differ from TwoTowerSample")
        for column in ("user_id", "product_id"):
            dtype = schema.field(column).type
            if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                raise ValueError(f"{column} must have a string dtype")
        if not pa.types.is_integer(schema.field("label").type):
            raise ValueError("label must have an integer dtype")
        timestamp_type = schema.field("timestamp").type
        if not pa.types.is_timestamp(timestamp_type) or timestamp_type.tz != "Asia/Seoul":
            raise ValueError("timestamp must explicitly declare Asia/Seoul")
        population = parquet.metadata.num_rows
        if population == 0:
            raise ValueError("Empty sample source")
        offsets = np.array(
            sorted(
                random.Random(derive_seed(f"two_tower_pilot_full_{split}", seed)).sample(
                    range(population), k=min(limit, population)
                )
            ),
            dtype=np.int64,
        )
        boundaries = np.cumsum(
            [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)]
        )
        group_counts = np.bincount(
            np.searchsorted(boundaries, offsets, side="right"), minlength=parquet.num_row_groups
        )
        rows: list[TwoTowerSample] = []
        start = 0
        for batch in parquet.iter_batches(
            batch_size=read_batch_size, columns=columns, use_threads=False
        ):
            end = start + batch.num_rows
            left, right = np.searchsorted(offsets, [start, end])
            if left < right:
                selected = batch.take(pa.array(offsets[left:right] - start))
                rows.extend(TwoTowerSample.model_validate(row) for row in selected.to_pylist())
            start = end
            if start > int(offsets[-1]):
                break
        if len(rows) != len(offsets):
            raise ValueError("Could not read every selected offset")
        if {row.label for row in rows} != {0, 1}:
            raise ValueError("Selected sample must contain both labels; no automatic resampling")
        return PilotSample(
            rows,
            {
                "member": member,
                "member_crc32": f"{info.CRC:08x}",
                "member_bytes": info.file_size,
                "source_rows": parquet.metadata.num_rows,
                "sampling_population_rows": population,
                "row_groups": parquet.num_row_groups,
                "selected_rows_per_group": group_counts.tolist(),
                "min_selected_offset": int(offsets[0]),
                "max_selected_offset": int(offsets[-1]),
                "decoded_rows": start,
                "selected_rows": len(rows),
                "offset_sha256": hashlib.sha256(offsets.astype("<i8").tobytes()).hexdigest(),
                "schema": str(schema),
            },
        )


def encode_pairs(
    rows: list[TwoTowerSample], users: dict[str, int], items: dict[str, int]
) -> tuple[EncodedPairs, dict[str, Any]]:
    """Skip unknown IDs and disclose both row-level and unique-ID coverage."""
    known = [row for row in rows if row.user_id in users and row.product_id in items]
    summary: dict[str, Any] = {
        "rows": len(rows),
        "positives": sum(row.label for row in rows),
        "negatives": sum(1 - row.label for row in rows),
        "unique_users": len({row.user_id for row in rows}),
        "unique_items": len({row.product_id for row in rows}),
        "unseen_unique_users": len({row.user_id for row in rows} - users.keys()),
        "unseen_unique_items": len({row.product_id for row in rows} - items.keys()),
        "unknown_user_rows": sum(row.user_id not in users for row in rows),
        "unknown_item_rows": sum(row.product_id not in items for row in rows),
        "known_user_rows": sum(row.user_id in users for row in rows),
        "known_item_rows": sum(row.product_id in items for row in rows),
        "known_both_rows": len(known),
        "known_both_fraction": len(known) / len(rows) if rows else 0.0,
        "known_both_positives": sum(row.label for row in known),
        "known_both_negatives": sum(1 - row.label for row in known),
        "sample_min_timestamp": min(row.timestamp for row in rows).isoformat(),
        "sample_max_timestamp": max(row.timestamp for row in rows).isoformat(),
    }
    summary["negative_per_positive"] = (
        summary["negatives"] / summary["positives"] if summary["positives"] else None
    )
    for kind in ("user", "item", "both"):
        summary[f"known_{kind}_coverage"] = {
            "numerator": summary[f"known_{kind}_rows"],
            "denominator": len(rows),
            "fraction": summary[f"known_{kind}_rows"] / len(rows) if rows else 0.0,
        }
    summary["bce_denominator"] = len(known)
    return EncodedPairs(
        torch.tensor([users[row.user_id] for row in known], dtype=torch.long),
        torch.tensor([items[row.product_id] for row in known], dtype=torch.long),
        torch.tensor([row.label for row in known], dtype=torch.float32),
    ), summary


def _loss(model: TwoTowerModel, pairs: EncodedPairs, batch_size: int) -> float | None:
    if not len(pairs.labels):
        return None
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(pairs.labels), batch_size):
            end = start + batch_size
            logits = model(pairs.users[start:end], pairs.items[start:end])
            total += float(
                nn.functional.binary_cross_entropy_with_logits(
                    logits, pairs.labels[start:end], reduction="sum"
                ).item()
            )
    value = total / len(pairs.labels)
    if not math.isfinite(value):
        raise ValueError("Nonfinite loss")
    return value


def sampled_ordering(model: TwoTowerModel, pairs: EncodedPairs, seed: int) -> dict[str, Any]:
    """Experimental descriptive count: one random positive/negative per eligible user.

    Authorized pilot diagnostic, not Part A's AUC/Recall or an official metric.
    No cross-user comparisons, training feedback or validation-based selection.
    """
    groups: dict[int, tuple[list[int], list[int]]] = {}
    for index, (user, label) in enumerate(
        zip(pairs.users.tolist(), pairs.labels.tolist(), strict=True)
    ):
        positive, negative = groups.setdefault(user, ([], []))
        (positive if label == 1 else negative).append(index)
    rng = make_rng("pilot_validation_ordering", seed)
    selected = [
        (int(rng.choice(p)), int(rng.choice(n))) for _, (p, n) in sorted(groups.items()) if p and n
    ]
    wins = ties = same_item = 0
    model.eval()
    with torch.no_grad():
        for positive_index, negative_index in selected:
            indices = torch.tensor([positive_index, negative_index], dtype=torch.long)
            scores = model(pairs.users[indices], pairs.items[indices])
            wins += int(scores[0] > scores[1])
            ties += int(scores[0] == scores[1])
            same_item += int(pairs.items[positive_index] == pairs.items[negative_index])
    return {
        "kind": "one_positive_vs_one_sampled_negative_per_scorable_validation_user",
        "compared_users_and_pairs": len(selected),
        "wins": wins,
        "ties": ties,
        "losses": len(selected) - wins - ties,
        "same_item_pairs": same_item,
        "strict_win_fraction": wins / len(selected) if selected else None,
        "selection_bias": "Only sampled, scorable users with both labels; one pair each. "
        "Not AUC, Recall@300 or full-population quality.",
    }


def run_pilot(settings: PilotSettings, *, grouped_diagnostics: bool = False) -> PilotResult:
    """Fit every supplied train row; select a checkpoint using scorable VALID BCE."""
    settings.validate()
    logger.info("BCE data loading started: %s", settings.archive)
    started = time.perf_counter()
    set_seed(settings.seed, deterministic_torch=True)
    torch.set_num_threads(settings.threads)
    with ZipFile(settings.archive) as archive:
        raw_meta = json.loads(archive.read("Twotower/meta.json"))
        try:
            SplitMeta.model_validate(raw_meta)
            meta_errors: list[dict[str, Any]] = []
        except ValidationError as error:
            meta_errors = [
                dict(detail) for detail in error.errors(include_url=False, include_input=False)
            ]
        logger.info("Reading complete revised TRAIN and VALID; test is never opened")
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
    for sample, expected in ((train, settings.train_rows), (valid, settings.valid_rows)):
        if len(sample.rows) != expected or sample.provenance["source_rows"] != expected:
            raise ValueError(
                "Controlled pilot requires exact full-split row counts; no subsampling"
            )
    if max(row.timestamp for row in train.rows) >= min(row.timestamp for row in valid.rows):
        raise ValueError("Selected train/valid timestamps overlap or are reversed")
    users = {uid: index for index, uid in enumerate(sorted({r.user_id for r in train.rows}))}
    items = {pid: index for index, pid in enumerate(sorted({r.product_id for r in train.rows}))}
    training, train_summary = encode_pairs(train.rows, users, items)
    validation, valid_summary = encode_pairs(valid.rows, users, items)
    logger.info(
        "BCE data loading/mapping creation complete: TRAIN=%d VALID=%d users=%d items=%d",
        len(train.rows),
        len(valid.rows),
        len(users),
        len(items),
    )
    if grouped_diagnostics:
        from src.recommendation.candidate.pilot_pairwise import encode_triplets, evaluate_triplets

        train_triples = encode_triplets(train.rows, users, items)
        valid_triples = encode_triplets(valid.rows, users, items)
    if not len(validation.labels):
        raise ValueError("No scorable validation pairs for checkpoint selection")
    model = TwoTowerModel(len(users), len(items), settings.embedding_dim).cpu()
    from src.recommendation.candidate.pilot_pairwise import state_digest

    initial_digest = state_digest(model)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, Any]] = []
    preparation_seconds = time.perf_counter() - started
    fit_started = time.perf_counter()
    steps = 0
    best_bce = math.inf
    best_epoch = -1
    best_state: dict[str, Tensor] = {}
    logger.info("BCE training started; validation follows each epoch (including initialization)")
    for epoch in range(settings.epochs + 1):
        epoch_started = time.perf_counter()
        if epoch:
            model.train()
            order = torch.randperm(len(training.labels))
            for offset in range(0, len(order), settings.batch_size):
                if steps >= settings.max_steps:
                    raise RuntimeError("Training step budget exhausted")
                indices = order[offset : offset + settings.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(
                    model(training.users[indices], training.items[indices]),
                    training.labels[indices],
                )
                if settings.embedding_l2:
                    loss = loss + settings.embedding_l2 * (
                        model.user_embedding(training.users[indices]).square().mean()
                        + model.item_embedding(training.items[indices]).square().mean()
                    )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                optimizer.step()
                steps += 1
        train_bce = _loss(model, training, settings.batch_size)
        valid_bce = _loss(model, validation, settings.batch_size)
        if valid_bce is None:
            raise ValueError("Scorable validation BCE is required")
        record: dict[str, Any] = {
            "epoch": epoch,
            "train_bce": train_bce,
            "valid_known_ids_bce": valid_bce,
            "seconds": time.perf_counter() - epoch_started,
        }
        if grouped_diagnostics:
            record["train_ordering"] = evaluate_triplets(model, train_triples, settings.batch_size)
            record["valid_ordering"] = evaluate_triplets(model, valid_triples, settings.batch_size)
            logger.info(
                "BCE epoch %d/%d: TRAIN BCE=%.9f VALID BCE=%.9f ranking=%d/%d "
                "(sampled-negative diagnostic, NOT Recall@300) coverage=%d/%d elapsed=%.3fs",
                epoch,
                settings.epochs,
                train_bce,
                valid_bce,
                record["valid_ordering"]["wins"],
                record["valid_ordering"]["pairs"],
                valid_summary["known_both_rows"],
                len(valid.rows),
                time.perf_counter() - epoch_started,
            )
        history.append(record)
        # Include initialization as a guard against every trained epoch getting worse.
        if valid_bce < best_bce:
            best_bce = valid_bce
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if not grouped_diagnostics:
            logger.info(
                "BCE epoch %d: TRAIN BCE=%s VALID BCE=%s elapsed=%.3fs",
                epoch,
                train_bce,
                valid_bce,
                record["seconds"],
            )
    logger.info("BCE training/validation complete; selected epoch %d", best_epoch)
    model.load_state_dict(best_state)
    model.eval()
    report: dict[str, Any] = {
        "kind": "real_data_training_pilot_not_production",
        "settings": {**asdict(settings), "archive": str(settings.archive.resolve())},
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "device": "cpu",
        },
        "sampling": "Every supplied TRAIN and VALID row in source order; exact counts enforced.",
        "selection_bias": "Validation BCE is conditional on training-known IDs and supplied "
        "sampled negatives; future purchases were excluded during source negative sampling.",
        "train_source": train.provenance,
        "source_metadata": {"raw": raw_meta, "split_meta_validation_errors": meta_errors},
        "valid_source": valid.provenance,
        "train": train_summary,
        "valid": valid_summary,
        "history": history,
        "initial_state_sha256": initial_digest,
        "best_validation_epoch": best_epoch,
        "best_validation_bce": best_bce,
        "checkpoint_selection": "Minimum scorable VALID BCE, including epoch 0; earliest tie wins",
        "optimizer_steps": steps,
        "embedding_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "preparation_seconds": preparation_seconds,
        "fit_and_loss_seconds": time.perf_counter() - fit_started,
        "elapsed_seconds": time.perf_counter() - started,
        "registration_filter": {
            "applied": False,
            "reason": "Known audit: 7699 positive purchases precede registered_at. "
            "All supplied records retained without repair or registration filtering.",
        },
        "sampled_validation_ordering": sampled_ordering(model, validation, settings.seed),
        "artifact_save": {
            "status": "official_model_save_blocked",
            "reason": "Source meta.json is not SplitMeta-compliant: purchase counts instead of "
            "event split counts, plus extra fields. No ModelMeta is fabricated; "
            "no official version, ModelMeta or CURRENT is written. Experimental checkpoint only.",
        },
        "limitations": [
            "Train/valid sample timestamps checked across complete supplied splits only; "
            "not a leakage-free evaluation certification.",
            "Known prior audit: 7699 positive purchases precede product registered_at; "
            "this run does not re-audit or repair those records.",
            "Source negative sampling excludes future purchases across all splits, including "
            "test. Test-informed sampling contamination remains even though test is never opened.",
            "Source meta.json is not fully compliant with SplitMeta; no missing metadata invented.",
            "Unseen-ID validation rows excluded from BCE; no fallback/validation embeddings.",
            "Raw dot products, not calibrated probabilities; BCE is a diagnostic objective.",
            "Validation labels select checkpoint only; never used for embeddings, "
            "gradients or mappings.",
            "ID-only baseline; no persona, session fusion, cold-start model "
            "or production integration.",
            "No test member opened; no negatives resampled and no dataset repairs performed.",
        ],
    }
    positive_users = Counter(row.user_id for row in train.rows if row.label == 1)
    report["demo_user_id"] = min(users, key=lambda uid: (-positive_users[uid], uid))
    return PilotResult(model, users, items, report)


def main() -> None:
    """Run one pilot, save experimental weights, reload and demonstrate ID ranking."""
    from src.recommendation.candidate.pilot_checkpoint import save_experiment, verify_demo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in (
        "train-rows",
        "valid-rows",
        "read-batch-size",
        "embedding-dim",
        "batch-size",
        "epochs",
        "threads",
        "max-steps",
    ):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--embedding-l2", type=float, required=True)
    parser.add_argument("--seed", type=int, default=get_seed())
    parser.add_argument("--objective", choices=("bce", "pairwise"), default="bce")
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument(
        "--log-level", choices=("INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO"
    )
    args = vars(parser.parse_args())
    directory: Path = args.pop("output_dir")
    objective = args.pop("objective")
    baseline = args.pop("baseline_dir")
    log_level = args.pop("log_level")
    if objective == "pairwise" and baseline is None:
        parser.error("Pairwise comparison requires --baseline-dir")
    if objective == "bce" and baseline is not None:
        parser.error("--baseline-dir is only used by pairwise mode")
    if directory.exists():
        parser.error("Output directory exists; choose a fresh path")
    started = time.perf_counter()
    logging.basicConfig(
        level=log_level,
        stream=sys.stdout,
        force=True,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logger.info("Startup: mode=%s device=cpu settings=%s", objective, args)
    if objective == "pairwise":
        from src.recommendation.candidate.pilot_pairwise import run_pairwise

        result = run_pairwise(PilotSettings(**args), baseline)
    else:
        result = run_pilot(PilotSettings(**args))
    logger.info("Checkpoint saving started: %s", directory)
    save_experiment(
        directory, result.model, result.user_mapping, result.item_mapping, result.report
    )
    logger.info("Checkpoint saving complete; reload verification started")
    result.report["reload_demo"] = verify_demo(
        directory,
        settings_archive=result.report["settings"]["archive"],
        user_id=result.report["demo_user_id"],
        batch_size=result.report["settings"]["read_batch_size"],
        original_model=result.model,
    )
    result.report["total_experiment_seconds"] = time.perf_counter() - started
    report_path = directory / "report.json"
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(result.report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    logger.info("Pilot report: %s", report_path)
    logger.info(
        "Reload verified Top-10/300 for %s; complete IDs/scores in %s",
        result.report["demo_user_id"],
        report_path,
    )


if __name__ == "__main__":
    main()

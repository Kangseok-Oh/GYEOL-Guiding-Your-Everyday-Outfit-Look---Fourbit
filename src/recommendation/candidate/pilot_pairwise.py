"""Separate experimental pairwise pilot; pointwise BCE fitting is unchanged."""

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import torch
from torch import Tensor
from torch.nn import functional as F

from src.common.log import get_logger
from src.common.seed import set_seed
from src.contracts.schemas import TwoTowerSample
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot import (
    PilotResult,
    PilotSettings,
    _loss,
    encode_pairs,
    sample_archive,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class Triplets:
    """Each row compares one positive against one source negative."""

    users: Tensor
    positives: Tensor
    negatives: Tensor
    summary: dict[str, Any]


def group_samples(rows: list[TwoTowerSample]) -> list[tuple[TwoTowerSample, list[TwoTowerSample]]]:
    """Require exactly 1:4 within user/timestamp; preserve first source-group order.

    Fail on malformed groups; never infer adjacency, merge timestamps, or repair rows.
    """
    groups: dict[tuple[str, datetime], tuple[list[TwoTowerSample], list[TwoTowerSample]]] = {}
    for row in rows:
        positive, negative = groups.setdefault((row.user_id, row.timestamp), ([], []))
        (positive if row.label == 1 else negative).append(row)
    if not groups or any(len(p) != 1 or len(n) != 4 for p, n in groups.values()):
        raise ValueError(
            "Every source user/timestamp group must contain 1 positive and 4 negatives"
        )
    return [(positive[0], negative) for positive, negative in groups.values()]


def encode_triplets(
    rows: list[TwoTowerSample], users: dict[str, int], items: dict[str, int]
) -> Triplets:
    """Check source groups BEFORE known-ID exclusions; disclose every denominator."""
    groups = group_samples(rows)
    encoded: list[tuple[int, int, int]] = []
    eligible_users: set[str] = set()
    eligible_groups = known_positives = known_negatives = used_negatives = 0
    for positive, negatives in groups:
        positive_known = positive.user_id in users and positive.product_id in items
        negatives_known = [
            row for row in negatives if row.user_id in users and row.product_id in items
        ]
        known_positives += int(positive_known)
        known_negatives += len(negatives_known)
        if not positive_known or not negatives_known:
            continue
        eligible_groups += 1
        eligible_users.add(positive.user_id)
        used_negatives += len(negatives_known)
        for negative in negatives_known:
            encoded.append(
                (users[positive.user_id], items[positive.product_id], items[negative.product_id])
            )
    return Triplets(
        users=torch.tensor([row[0] for row in encoded], dtype=torch.long),
        positives=torch.tensor([row[1] for row in encoded], dtype=torch.long),
        negatives=torch.tensor([row[2] for row in encoded], dtype=torch.long),
        summary={
            "source_rows": len(rows),
            "source_groups": len(groups),
            "source_pairs": 4 * len(groups),
            "eligible_groups": eligible_groups,
            "eligible_users": len(eligible_users),
            "pairs": len(encoded),
            "excluded_source_pairs": 4 * len(groups) - len(encoded),
            "scorable_positive_rows": known_positives,
            "scorable_negative_rows": known_negatives,
            "participating_positive_rows": eligible_groups,
            "participating_negative_rows": used_negatives,
            "scorable_positive_rows_without_comparison": known_positives - eligible_groups,
            "scorable_negative_rows_without_comparison": known_negatives - used_negatives,
        },
    )


def pairwise_logistic(positive_scores: Tensor, negative_scores: Tensor) -> Tensor:
    """Stable mean softplus(negative - positive); higher positive scores reduce loss."""
    if positive_scores.shape != negative_scores.shape or positive_scores.numel() == 0:
        raise ValueError("Require matching nonempty score tensors")
    return F.softplus(negative_scores - positive_scores).mean()


def evaluate_triplets(model: TwoTowerModel, triples: Triplets, batch_size: int) -> dict[str, Any]:
    """Conditional supplied-negative ordering counts; not AUC or Recall@300."""
    if not len(triples.users):
        raise ValueError("No scorable same-user/same-timestamp validation comparisons")
    model.eval()
    wins = losses = ties = 0
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(triples.users), batch_size):
            sl = slice(start, start + batch_size)
            positive = model(triples.users[sl], triples.positives[sl])
            negative = model(triples.users[sl], triples.negatives[sl])
            delta = positive - negative
            if not torch.isfinite(delta).all():
                raise ValueError("Nonfinite comparison scores")
            wins += int((delta > 0).sum())
            losses += int((delta < 0).sum())
            ties += int((delta == 0).sum())
            total_loss += float(F.softplus(-delta).sum())
    return {
        **triples.summary,
        "kind": "same_user_same_timestamp_supplied_negative_ordering_not_auc_or_recall",
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "strict_win_fraction": wins / len(triples.users),
        "pairwise_logistic_loss": total_loss / len(triples.users),
    }


def state_digest(model: TwoTowerModel) -> str:
    """Fingerprint embedding state without serialization or RNG side effects."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def group_batches(n_groups: int, updates: int) -> list[Tensor]:
    """Shuffle intact groups once; visit every four-comparison group exactly once."""
    if not 0 < updates <= n_groups:
        raise ValueError("Require one or more whole groups per optimizer update")
    order = torch.randperm(n_groups)
    return [
        (indices[:, None] * 4 + torch.arange(4)[None, :]).reshape(-1)
        for indices in torch.tensor_split(order, updates)
    ]


def run_pairwise(settings: PilotSettings, baseline_directory: Path | None = None) -> PilotResult:
    """One group-shuffled fit with the original pointwise optimizer-update budget.

    VALID is used only for reporting and minimum pairwise-loss checkpoint selection.
    Baseline is restored for inference only; it is never trained or overwritten.
    """
    settings.validate()
    if settings.embedding_l2:
        raise ValueError("Controlled pairwise experiment requires embedding_l2=0")
    started = time.perf_counter()
    logger.info("Pairwise data loading started: %s", settings.archive)
    torch.set_num_threads(settings.threads)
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
    for sample, count in ((train, settings.train_rows), (valid, settings.valid_rows)):
        if len(sample.rows) != count or sample.provenance["source_rows"] != count:
            raise ValueError("Exact full-split row counts required; no subsampling")
    if max(row.timestamp for row in train.rows) >= min(row.timestamp for row in valid.rows):
        raise ValueError("Train/valid timestamps overlap")
    users = {uid: i for i, uid in enumerate(sorted({r.user_id for r in train.rows}))}
    items = {pid: i for i, pid in enumerate(sorted({r.product_id for r in train.rows}))}
    training, train_summary = encode_pairs(train.rows, users, items)
    validation, valid_summary = encode_pairs(valid.rows, users, items)
    train_triples = encode_triplets(train.rows, users, items)
    valid_triples = encode_triplets(valid.rows, users, items)
    logger.info(
        "Pairwise data loading/mapping creation complete: TRAIN=%d VALID=%d users=%d items=%d",
        len(train.rows),
        len(valid.rows),
        len(users),
        len(items),
    )
    if train_triples.summary["excluded_source_pairs"]:
        raise ValueError("Every TRAIN row must contribute; incomplete TRAIN mappings")
    updates_per_epoch = math.ceil(settings.train_rows / settings.batch_size)
    n_groups = train_triples.summary["source_groups"]
    if updates_per_epoch > n_groups:
        raise ValueError("More optimizer updates than source groups; cannot form nonempty batches")
    baseline: dict[str, Any] | None = None
    inherited: dict[str, Any] = {}
    if baseline_directory is not None:
        from src.recommendation.candidate.pilot_checkpoint import restore_experiment

        old = json.loads((baseline_directory / "report.json").read_text("utf-8"))
        old_model, info = restore_experiment(baseline_directory)
        if info.user_mapping != users or info.item_mapping != items:
            raise ValueError("Baseline mappings differ from sorted TRAIN IDs")
        for key, value in asdict(settings).items():
            if key != "archive" and old["settings"][key] != value:
                raise ValueError(f"Baseline setting differs: {key}")
        for split, sample in (("train", train), ("valid", valid)):
            if old[f"{split}_source"] != sample.provenance:
                raise ValueError(f"Baseline {split} source provenance differs")
        if old["valid"] != valid_summary:
            raise ValueError("Baseline VALID population differs")
        baseline = {
            "directory": str(baseline_directory.resolve()),
            "checkpoint_epoch": old["best_validation_epoch"],
            "checkpoint_selection": old["checkpoint_selection"],
            "optimizer_steps": old["optimizer_steps"],
            "valid_bce": _loss(old_model, validation, settings.batch_size),
            "valid_ordering": evaluate_triplets(old_model, valid_triples, settings.batch_size),
            "history": old["history"],
        }
        inherited = {key: old[key] for key in ("source_metadata", "limitations", "artifact_save")}
    set_seed(settings.seed, deterministic_torch=True)
    torch.set_num_threads(settings.threads)
    model = TwoTowerModel(len(users), len(items), settings.embedding_dim).cpu()
    initial_digest = state_digest(model)
    if (
        baseline_directory is not None
        and old.get("initial_state_sha256", initial_digest) != initial_digest
    ):
        raise ValueError("Initialization fingerprints differ from saved BCE")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    history: list[dict[str, Any]] = []
    best_loss = math.inf
    best_epoch = -1
    best_state: dict[str, Tensor] = {}
    fit_started = time.perf_counter()
    steps = 0
    logger.info(
        "Pairwise training started; validation follows each epoch (including initialization)"
    )
    for epoch in range(settings.epochs + 1):
        epoch_started = time.perf_counter()
        if epoch:
            model.train()
            for indices in group_batches(n_groups, updates_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                positive = model(train_triples.users[indices], train_triples.positives[indices])
                negative = model(train_triples.users[indices], train_triples.negatives[indices])
                loss = pairwise_logistic(positive, negative)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite pairwise objective")
                if steps >= settings.max_steps:
                    raise RuntimeError("Training update budget exhausted")
                torch.autograd.backward(loss)
                optimizer.step()
                steps += 1
        record: dict[str, Any] = {
            "epoch": epoch,
            "train_bce": _loss(model, training, settings.batch_size),
            "valid_known_ids_bce": _loss(model, validation, settings.batch_size),
            "train_ordering": evaluate_triplets(model, train_triples, settings.batch_size),
            "valid_ordering": evaluate_triplets(model, valid_triples, settings.batch_size),
            "seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        if epoch == 0 and baseline is not None:
            old_initial = baseline["history"][0]
            if any(
                not math.isclose(record[key], old_initial[key], rel_tol=0, abs_tol=1e-12)
                for key in ("train_bce", "valid_known_ids_bce")
            ):
                raise ValueError("Initialization losses differ from prior BCE run")
        selection_loss = record["valid_ordering"]["pairwise_logistic_loss"]
        if selection_loss < best_loss:
            best_loss, best_epoch = selection_loss, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        logger.info(
            "Pairwise epoch %s: TRAIN BCE %.9f, VALID BCE %.9f, ranking %s/%s "
            "(sampled-negative diagnostic, NOT Recall@300), VALID pair loss %.9f, "
            "TRAIN pair loss %.9f, coverage %d/%d, elapsed %.3fs",
            epoch,
            record["train_bce"],
            record["valid_known_ids_bce"],
            record["valid_ordering"]["wins"],
            len(valid_triples.users),
            selection_loss,
            record["train_ordering"]["pairwise_logistic_loss"],
            valid_summary["known_both_rows"],
            len(valid.rows),
            time.perf_counter() - epoch_started,
        )
    logger.info("Pairwise training/validation complete; selected epoch %d", best_epoch)
    final_digest = state_digest(model)
    model.load_state_dict(best_state)
    model.eval()
    positive_users = Counter(row.user_id for row in train.rows if row.label == 1)
    group_sizes = [
        len(chunk) for chunk in torch.tensor_split(torch.arange(n_groups), updates_per_epoch)
    ]
    report = {
        **inherited,
        "kind": "experimental_pairwise_vs_saved_bce_not_production",
        "settings": {
            **asdict(settings),
            "archive": str(settings.archive.resolve()),
            "objective": "mean_softplus_negative_minus_positive",
        },
        "train_source": train.provenance,
        "valid_source": valid.provenance,
        "train": train_summary,
        "valid": valid_summary,
        "train_grouping": train_triples.summary,
        "valid_grouping": valid_triples.summary,
        "baseline": baseline,
        "history": history,
        "best_validation_epoch": best_epoch,
        "checkpoint_selection": "Minimum VALID pairwise logistic loss including epoch 0; earliest "
        "tie wins",
        "selected_valid_bce": history[best_epoch]["valid_known_ids_bce"],
        "selected_valid_ordering": history[best_epoch]["valid_ordering"],
        "initial_state_sha256": initial_digest,
        "final_state_sha256_before_selection": final_digest,
        "selected_state_sha256": state_digest(model),
        "optimizer_steps": steps,
        "budget": {
            "updates_per_epoch": updates_per_epoch,
            "groups_per_update_min": min(group_sizes),
            "groups_per_update_max": max(group_sizes),
            "source_rows_per_update_min": 5 * min(group_sizes),
            "source_rows_per_update_max": 5 * max(group_sizes),
            "comparisons_per_update_min": 4 * min(group_sizes),
            "comparisons_per_update_max": 4 * max(group_sizes),
            "all_train_rows_once_per_epoch": True,
        },
        "comparison_caveats": [
            "Identical initialization, mappings, source samples, Adam "
            "settings, epochs and update counts.",
            "BCE shuffles rows (4096 except last); pairwise shuffles intact "
            "groups into balanced batches.",
            "137968 comparisons vs 172460 pointwise terms per epoch; positive reused four times.",
            "Losses have different gradients/scales; equal update count is "
            "not equal compute or gradient exposure.",
            "Pairwise checkpoint minimizes pairwise VALID loss; prior BCE "
            "checkpoint minimizes VALID BCE. "
            "Both final-epoch and selected results are reported; selection rules differ.",
            "Conditional sampled-negative ordering only; not Recall@300 or official AUC.",
            "Source future-purchase exclusion and 7699 pre-registration "
            "positives remain uncorrected; "
            "not leakage-free evaluation. TEST is never opened.",
        ],
        "demo_user_id": min(users, key=lambda uid: (-positive_users[uid], uid)),
        "preparation_seconds": fit_started - started,
        "fit_and_evaluation_seconds": time.perf_counter() - fit_started,
        "elapsed_seconds": time.perf_counter() - started,
        "runtime": {"device": "cpu", "threads": settings.threads, "torch": torch.__version__},
    }
    return PilotResult(model, users, items, report)

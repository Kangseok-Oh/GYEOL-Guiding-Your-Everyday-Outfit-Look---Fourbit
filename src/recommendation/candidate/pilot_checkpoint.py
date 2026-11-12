"""Experimental weights-only checkpoint and read-only ID ranking; no official API.

Not the production artifact format. No ModelMeta, Product records or CURRENT are
constructed. Conflicting catalog records are counted, never resolved or rewritten.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import torch
from pydantic import BaseModel, ConfigDict, Field

from src.common.log import get_logger, setup_logging
from src.contracts.recommendation import Candidate
from src.contracts.schemas import ProductId, UserId
from src.recommendation.candidate.artifacts import _validate_vectors
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot import parquet_member

logger = get_logger(__name__)


class ExperimentInfo(BaseModel):
    """Private experimental manifest; intentionally unrelated to ModelMeta."""

    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["experimental_two_tower_not_for_serving"]
    format_version: Literal[1]
    embedding_dim: int = Field(gt=0)
    user_mapping: dict[UserId, int]
    item_mapping: dict[ProductId, int]
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provenance: dict[str, Any]

    def validate_mappings(self) -> None:
        for mapping in (self.user_mapping, self.item_mapping):
            if not mapping or sorted(mapping.values()) != list(range(len(mapping))):
                raise ValueError(
                    "Experimental mappings must be nonempty bijections onto table rows"
                )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_experiment(
    directory: Path,
    model: TwoTowerModel,
    users: dict[str, int],
    items: dict[str, int],
    provenance: dict[str, Any],
) -> None:
    """Save fresh models/_pilots/<run> with tensor-only .pt and JSON manifest.

    No optimizer state: supports exact inference restoration, not mid-epoch resume.
    SHA-256 detects accidental corruption; manifest is written last as completion.
    """
    if directory.parent.name != "_pilots" or directory.parent.parent.name != "models":
        raise ValueError("Experimental checkpoints must be under models/_pilots/<run>")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    user, item = state["user_embedding.weight"], state["item_embedding.weight"]
    _validate_vectors(user, item, item)
    info = ExperimentInfo(
        kind="experimental_two_tower_not_for_serving",
        format_version=1,
        embedding_dim=user.shape[1],
        user_mapping=users,
        item_mapping=items,
        weights_sha256="0" * 64,
        provenance=provenance,
    )
    info.validate_mappings()
    if len(users) != user.shape[0] or len(items) != item.shape[0]:
        raise ValueError("Mappings and embedding table sizes differ")
    directory.mkdir(parents=True, exist_ok=False)
    torch.save(state, directory / "checkpoint.pt")
    info.weights_sha256 = _sha256(directory / "checkpoint.pt")
    with (directory / "experiment.json").open("x", encoding="utf-8") as file:
        file.write(info.model_dump_json(indent=2))


def restore_experiment(directory: Path) -> tuple[TwoTowerModel, ExperimentInfo]:
    """Restore CPU inference with weights_only=True; never load arbitrary objects."""
    info = ExperimentInfo.model_validate_json((directory / "experiment.json").read_text("utf-8"))
    info.validate_mappings()
    path = directory / "checkpoint.pt"
    if _sha256(path) != info.weights_sha256:
        raise ValueError("Experimental checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or set(state) != {"user_embedding.weight", "item_embedding.weight"}
        or not all(isinstance(value, torch.Tensor) for value in state.values())
    ):
        raise ValueError("Checkpoint must contain exactly the two embedding tensors")
    user, item = state["user_embedding.weight"], state["item_embedding.weight"]
    _validate_vectors(user, item, item)
    if user.shape != (len(info.user_mapping), info.embedding_dim) or item.shape != (
        len(info.item_mapping),
        info.embedding_dim,
    ):
        raise ValueError("Checkpoint dimensions differ from experimental manifest")
    with torch.device("meta"):
        model = TwoTowerModel(len(info.user_mapping), len(info.item_mapping), info.embedding_dim)
    model.load_state_dict(state, assign=True)
    model.eval()
    return model, info


def catalog_membership(
    archive: Path, item_mapping: dict[str, int], batch_size: int
) -> tuple[list[str], dict[str, Any]]:
    """Project IDs/prices for eligibility and conflict counts, never choose a row.

    All duplicate source records remain unchanged. ID set membership is the only
    eligibility rule; price and registered_at do not influence scoring/selection.
    Naive registration timestamps cannot certify temporal product availability.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    counts: dict[str, tuple[int, int | None, int | None]] = {}
    null_prices = total = 0
    with (
        ZipFile(archive) as zipped,
        parquet_member(zipped, "Twotower/products.parquet") as parquet,
    ):
        registered_type = str(parquet.schema_arrow.field("registered_at").type)
        for batch in parquet.iter_batches(
            batch_size=batch_size, columns=["product_id", "price"], use_threads=False
        ):
            table = pa.Table.from_batches([batch])
            if (
                table["product_id"].null_count
                or pc.any(
                    pc.invert(pc.match_substring_regex(table["product_id"], r"^P\d+$"))
                ).as_py()
            ):
                raise ValueError("Invalid catalog product IDs; no silent repair")
            total += len(table)
            null_prices += table["price"].null_count
            grouped = table.group_by("product_id").aggregate(
                [("product_id", "count"), ("price", "min"), ("price", "max")]
            )
            for row in grouped.to_pylist():
                pid = row["product_id"]
                if pid not in item_mapping:
                    continue
                count, low, high = counts.get(pid, (0, None, None))
                prices = [
                    p for p in [low, high, row["price_min"], row["price_max"]] if p is not None
                ]
                counts[pid] = (
                    count + row["product_id_count"],
                    min(prices) if prices else None,
                    max(prices) if prices else None,
                )
    eligible = sorted(item_mapping.keys() & counts.keys())
    return eligible, {
        "catalog_rows": total,
        "unique_training_known_catalog_ids": len(counts),
        "duplicate_ids": sum(count > 1 for count, _, _ in counts.values()),
        "conflicting_price_ids": sum(low != high for _, low, high in counts.values()),
        "null_price_rows": null_prices,
        "registered_at_dtype": registered_type,
        "training_known_catalog_ids": len(eligible),
        "availability_rule": "ID present in catalog and training mapping only; temporal "
        "availability is not certified. No attributes/prices selected.",
        "conflict_policy": "Count conflicting rows; ID membership only, no canonical row chosen.",
        "conflict_counts_scope": "Training-known IDs only; state bounded by train mapping size.",
    }


def rank_ids(
    model: TwoTowerModel, info: ExperimentInfo, user_id: str, product_ids: list[str], top_n: int
) -> list[Candidate]:
    """Read-only dot-product demonstration; ties use ascending string product ID."""
    if user_id not in info.user_mapping:
        raise ValueError("Demo user must be training-known")
    if top_n < 1:
        raise ValueError("top_n must be positive")
    ids = sorted(set(product_ids) & info.item_mapping.keys())
    indices = torch.tensor([info.item_mapping[pid] for pid in ids], dtype=torch.long)
    with torch.no_grad():
        scores = torch.sum(
            model.item_embedding.weight[indices]
            * model.user_embedding.weight[info.user_mapping[user_id]],
            dim=-1,
        )
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite ranking scores")
    result = [
        Candidate(product_id=pid, score=score)
        for pid, score in zip(ids, scores.tolist(), strict=True)
    ]
    return sorted(result, key=lambda candidate: (-candidate.score, candidate.product_id))[:top_n]


def verify_demo(
    directory: Path,
    *,
    settings_archive: str,
    user_id: str,
    batch_size: int,
    original_model: TwoTowerModel | None = None,
) -> dict[str, Any]:
    """Require identical Top-10/300 across two reloads and the pre-save model."""
    first, info = restore_experiment(directory)
    second, other_info = restore_experiment(directory)
    ids, catalog = catalog_membership(Path(settings_archive), info.item_mapping, batch_size)
    if not ids:
        raise ValueError("No training-known products available in catalog")
    if len(ids) != len(info.item_mapping):
        raise ValueError(
            "Training-known items missing from catalog; no silent eligibility filtering"
        )
    top = rank_ids(first, info, user_id, ids, 300)
    if top != rank_ids(second, other_info, user_id, ids, 300):
        raise ValueError("Reloaded ranking is not repeatable")
    if original_model is not None and top != rank_ids(original_model, info, user_id, ids, 300):
        raise ValueError("Reloaded ranking differs from pre-save ranking")
    return {
        "kind": "experimental_read_only_id_ranking_not_api_integration",
        "user_id": user_id,
        "user_selection": "Most positive training rows; ID tie-break",
        "catalog": catalog,
        "top_10": [c.model_dump() for c in top[:10]],
        "top_300": [c.model_dump() for c in top],
        "verified_cutoffs": [10, 300],
        "two_independent_reloads_equal": True,
        "matches_pre_save": True if original_model is not None else None,
        "score_semantics": "Uncalibrated embedding dot products; not probabilities.",
    }


def main() -> None:
    """Read-only checkpoint/catalog demo; does not train or write files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--read-batch-size", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    setup_logging()
    torch.set_num_threads(args.threads)
    _, info = restore_experiment(args.checkpoint_dir)
    result = verify_demo(
        args.checkpoint_dir,
        settings_archive=args.archive,
        user_id=info.provenance["demo_user_id"],
        batch_size=args.read_batch_size,
    )
    logger.info("Read-only demo: %s", json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

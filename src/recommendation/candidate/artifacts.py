"""Two-Tower artifact format v1; no pickle or dataset access.

Each immutable models/two_tower/v<N>/ contains tensors.npz (state dict arrays
and item_vectors in embedding-row order), artifact.json (dimensions, explicit
ID mappings, format version and SHA-256), and the shared meta.json completion
marker. Metadata and metrics come from the caller; this module invents neither.
Publication is opt-in: activate=True atomically replaces ../CURRENT only after
all files are complete. Failed writes leave an incomplete directory for inspection.
"""

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta, parse_version
from src.contracts.schemas import ProductId, UserId
from src.recommendation.candidate.model import TwoTowerModel

TENSORS_FILE = "tensors.npz"
ARTIFACT_FILE = "artifact.json"
_Index = Annotated[int, Field(strict=True, ge=0)]
_Size = Annotated[int, Field(strict=True, gt=0)]


class _Artifact(BaseModel):
    """Private serialization details; not a new shared or dataset contract."""

    model_config = ConfigDict(extra="forbid", strict=True)

    format_version: Literal[1]
    num_users: _Size
    num_items: _Size
    embedding_dim: _Size
    user_id_to_index: dict[UserId, _Index]
    product_id_to_index: dict[ProductId, _Index]
    tensors_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    def validate_indices(self) -> None:
        for mapping, size in (
            (self.user_id_to_index, self.num_users),
            (self.product_id_to_index, self.num_items),
        ):
            if any(index >= size for index in mapping.values()):
                raise ValueError("Artifact mapping index is outside its embedding table.")


def _validate_version(path: Path, meta: ModelMeta) -> None:
    if (
        meta.model != "two_tower"
        or path.parent.name != meta.model
        or parse_version(path.name) != meta.version
        or path.name != f"v{meta.version}"
    ):
        raise ValueError("Version directory must be two_tower/v<N> matching ModelMeta.")


def _validate_vectors(user: Tensor, item: Tensor, vectors: Tensor) -> None:
    if (
        user.ndim != 2
        or item.ndim != 2
        or min(user.shape) <= 0
        or min(item.shape) <= 0
        or user.shape[1] != item.shape[1]
        or user.dtype not in (torch.float32, torch.float64)
        or user.dtype != item.dtype
        or vectors.dtype != item.dtype
        or vectors.shape != item.shape
    ):
        raise ValueError("Incompatible embedding dimensions or dtype (expected float32/float64).")
    if not torch.isfinite(user).all() or not torch.isfinite(item).all():
        raise ValueError("Embedding weights must be finite.")
    # This ID-only item's tower is an embedding lookup; cached vectors must match exactly.
    if not torch.equal(item, vectors):
        raise ValueError("Precomputed item vectors do not match item weights.")


def _atomic_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_artifacts(
    version_dir: Path,
    model: TwoTowerModel,
    user_id_to_index: Mapping[str, int],
    product_id_to_index: Mapping[str, int],
    meta: ModelMeta,
    *,
    activate: bool = False,
) -> None:
    """Save a fresh immutable version; optionally publish CURRENT atomically.

    The caller must finish training before saving. Only float32/float64 tables
    are supported. No training, live features, or metrics computation occurs.
    """
    _validate_version(version_dir, meta)
    user = model.user_embedding.weight.detach().cpu().clone()
    item = model.item_embedding.weight.detach().cpu().clone()
    _validate_vectors(user, item, item)
    info = _Artifact(
        format_version=1,
        num_users=user.shape[0],
        num_items=item.shape[0],
        embedding_dim=user.shape[1],
        user_id_to_index=dict(user_id_to_index),
        product_id_to_index=dict(product_id_to_index),
        tensors_sha256="0" * 64,
    )
    info.validate_indices()
    version_dir.mkdir(parents=True, exist_ok=False)
    tensor_path = version_dir / TENSORS_FILE
    np.savez(
        tensor_path,
        user_embedding=user.numpy(),
        item_embedding=item.numpy(),
        item_vectors=item.numpy(),
    )
    info.tensors_sha256 = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    (version_dir / ARTIFACT_FILE).write_text(info.model_dump_json(indent=2), encoding="utf-8")
    _atomic_text(version_dir / META_FILE, meta.model_dump_json(indent=2))
    if activate:
        _atomic_text(version_dir.parent / CURRENT_FILE, f"{version_dir.name}\n")

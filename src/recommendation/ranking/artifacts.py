"""DeepFM artifact format v1 (Part C); no pickle, training, dataset or live-feature access.

Each immutable models/deepfm/v<N>/ contains:
- tensors.npz: every DeepFM state_dict entry as a plain array (loaded with
  allow_pickle=False), CPU copies of the fitted weights.
- artifact.json: format version, the fitted AttributeEncoder state, the architecture
  (ordered categorical field sizes, embedding_dim, hidden_layers), the tensor entry
  names and the SHA-256 of tensors.npz.
- meta.json: the shared ModelMeta, written last as the completion marker.

ModelMeta (including data.train_end/valid_end, metrics and params) comes from the
caller and is never invented or modified here; only its identity and time ordering
are checked. Publication is opt-in: activate=True atomically replaces ../CURRENT
only after every file is complete and the version reloads cleanly. Failed writes
leave an incomplete directory (no meta.json) for inspection, which serving ignores.
"""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any, Literal
from zipfile import BadZipFile

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta, parse_version
from src.recommendation.ranking.features import CATEGORICAL_FIELDS, MISSING_INDEX, AttributeEncoder
from src.recommendation.ranking.model import DeepFM

MODEL_NAME = "deepfm"
TENSORS_FILE = "tensors.npz"
ARTIFACT_FILE = "artifact.json"
_Size = Annotated[int, Field(strict=True, gt=0)]
_FLOAT_DTYPES = (torch.float32, torch.float64)


class _Artifact(BaseModel):
    """Private serialization details; not a new shared or dataset contract."""

    model_config = ConfigDict(extra="forbid", strict=True)

    format_version: Literal[1]
    encoder_state: dict[str, Any]  # AttributeEncoder.to_state(); validated by from_state()
    field_sizes: dict[str, _Size]  # ordered as CATEGORICAL_FIELDS, including MISSING_INDEX
    embedding_dim: _Size
    hidden_layers: list[_Size]
    tensor_names: list[str]
    tensors_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def validate_version(version_dir: Path, meta: ModelMeta) -> None:
    """Directory must be deepfm/v<N> matching ModelMeta; split times must be ordered."""
    if (
        meta.model != MODEL_NAME
        or version_dir.parent.name != MODEL_NAME
        or version_dir.name != f"v{meta.version}"
        or parse_version(version_dir.name) != meta.version
    ):
        raise ValueError("Version directory must be deepfm/v<N> matching ModelMeta.")
    if meta.data.train_end > meta.data.valid_end:
        raise ValueError("ModelMeta data.train_end must not be after data.valid_end.")


def _check_compatible(encoder: AttributeEncoder, model: DeepFM) -> None:
    expected = tuple(encoder.field_sizes[f] for f in CATEGORICAL_FIELDS)
    if tuple(model.field_sizes) != expected:
        raise ValueError(f"DeepFM field sizes {model.field_sizes} do not match encoder {expected}.")


def _check_weights(model: DeepFM) -> None:
    # The index-bounds buffer must agree with the declared table sizes.
    if model._size_limits.tolist() != list(model.field_sizes):
        raise ValueError("DeepFM size-limit buffer does not match its field sizes.")
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            if tensor.dtype not in _FLOAT_DTYPES:
                raise ValueError(f"Unsupported dtype {tensor.dtype} for {name}.")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"DeepFM weight {name} must be finite.")
    for table in [*model.linear_tables, *model.vector_tables]:
        assert isinstance(table, torch.nn.Embedding)
        if torch.count_nonzero(table.weight[MISSING_INDEX]) != 0:
            raise ValueError("Embedding padding rows (MISSING_INDEX) must be zero.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    encoder: AttributeEncoder,
    model: DeepFM,
    meta: ModelMeta,
    *,
    activate: bool = False,
) -> None:
    """Save a fitted encoder + model as a fresh immutable version; optionally publish it.

    The caller must have finished TRAIN-only fitting and training and must supply
    truthful ModelMeta. The directory must not exist yet. CURRENT is untouched unless
    activate=True, in which case it is replaced atomically after meta.json is written.
    """
    validate_version(version_dir, meta)
    _check_compatible(encoder, model)
    _check_weights(model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    info = _Artifact(
        format_version=1,
        encoder_state=encoder.to_state(),
        field_sizes={f: encoder.field_sizes[f] for f in CATEGORICAL_FIELDS},
        embedding_dim=model.embedding_dim,
        hidden_layers=list(model.hidden_layers),
        tensor_names=sorted(state),
        tensors_sha256="0" * 64,
    )
    version_dir.mkdir(parents=True, exist_ok=False)
    tensor_path = version_dir / TENSORS_FILE
    with tensor_path.open("wb") as file:
        np.savez(file, **{name: tensor.numpy() for name, tensor in state.items()})
    info.tensors_sha256 = _sha256(tensor_path)
    _atomic_text(version_dir / ARTIFACT_FILE, info.model_dump_json(indent=2))
    _atomic_text(version_dir / META_FILE, meta.model_dump_json(indent=2))
    if activate:
        load_artifacts(version_dir, meta)  # publish only a version that reloads cleanly
        _atomic_text(version_dir.parent / CURRENT_FILE, f"{version_dir.name}\n")


def load_artifacts(version_dir: Path, meta: ModelMeta) -> tuple[AttributeEncoder, DeepFM]:
    """Validate a complete version and restore the encoder and an eval-mode CPU model.

    Raises ValueError for incomplete, corrupt or incompatible versions. Never trains,
    never writes, and leaves the caller's torch RNG state untouched.
    """
    try:
        validate_version(version_dir, meta)
        meta_path = version_dir / META_FILE
        if not meta_path.is_file():
            raise ValueError("meta.json is missing (incomplete version).")
        if ModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8")) != meta:
            raise ValueError("Stored meta.json does not match supplied ModelMeta.")
        info = _Artifact.model_validate_json(
            (version_dir / ARTIFACT_FILE).read_text(encoding="utf-8")
        )
        encoder = AttributeEncoder.from_state(info.encoder_state)
        if list(info.field_sizes) != list(CATEGORICAL_FIELDS) or info.field_sizes != dict(
            encoder.field_sizes
        ):
            raise ValueError("Artifact field sizes do not match the encoder state.")
        tensor_path = version_dir / TENSORS_FILE
        if _sha256(tensor_path) != info.tensors_sha256:
            raise ValueError("Tensor file checksum mismatch.")
        with np.load(tensor_path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != info.tensor_names:
                raise ValueError("Unexpected tensor archive entries.")
            state = {name: torch.from_numpy(arrays[name].copy()) for name in arrays.files}
        with torch.random.fork_rng(devices=[]):
            model = DeepFM(info.field_sizes, info.embedding_dim, info.hidden_layers)
        expected = model.state_dict()
        if sorted(expected) != info.tensor_names:
            raise ValueError("Tensor entries do not match the DeepFM architecture.")
        for name, tensor in state.items():
            if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                raise ValueError(
                    f"Tensor {name} has shape {tuple(tensor.shape)}/{tensor.dtype}; "
                    f"expected {tuple(expected[name].shape)}/{expected[name].dtype}."
                )
        model.load_state_dict(state, strict=True)
        _check_compatible(encoder, model)
        _check_weights(model)
        model.eval()
        return encoder, model
    except ValueError:
        raise
    except (OSError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"Invalid DeepFM artifacts in {version_dir}: {error}") from error

"""DeepFM artifact format v2 (Part C); no pickle.

models/deepfm/v<N>/ contains:
- tensors.npz: DeepFMV2 state_dict as plain arrays (np.load allow_pickle=False)
- artifact.json: format_version 2, RankingEncoder state (vocabularies, price edges,
  dense standardization, history limit), architecture, tensor names and the SHA-256
  of tensors.npz
- meta.json: shared ModelMeta, written last (completion marker)

The v1 format (artifacts.py, attribute-only) is unchanged; loader.py dispatches on
artifact.json format_version. CURRENT is only written when activate=True.
"""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal
from zipfile import BadZipFile

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta
from src.recommendation.ranking.artifacts import ARTIFACT_FILE, TENSORS_FILE, _atomic_text
from src.recommendation.ranking.artifacts import validate_version as _validate_version
from src.recommendation.ranking.features_v2 import MISSING_INDEX, TABLES, RankingEncoder
from src.recommendation.ranking.model_v2 import DeepFMV2

FORMAT_VERSION = 2
_Size = Annotated[int, Field(strict=True, gt=0)]


class _ArtifactV2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    format_version: Literal[2]
    encoder_state: dict[str, Any]
    table_sizes: dict[str, _Size]
    embedding_dim: _Size
    hidden_layers: list[_Size]
    dropout: float
    max_position: Annotated[int, Field(strict=True, ge=0)]
    tensor_names: list[str]
    tensors_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def artifact_format(version_dir: Path) -> int:
    """format_version in artifact.json (1 attribute-only, 2 history, 3 history + item stats)."""
    try:
        data = json.loads((version_dir / ARTIFACT_FILE).read_text(encoding="utf-8"))
        version = data["format_version"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot read {ARTIFACT_FILE} in {version_dir}: {error}") from error
    if version not in (1, 2, 3):
        raise ValueError(f"Unknown DeepFM artifact format {version!r}.")
    return int(version)


def _check(encoder: RankingEncoder, model: DeepFMV2) -> None:
    if model.table_sizes != encoder.table_sizes:
        raise ValueError("DeepFM v2 table sizes do not match the encoder.")
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"DeepFM v2 weight {name} must be finite.")
    for emb in [*model.vectors.values(), *model.single_linear, *model.multi_linear]:
        assert isinstance(emb, torch.nn.Embedding)
        if torch.count_nonzero(emb.weight[MISSING_INDEX]) != 0:
            raise ValueError("Embedding padding rows must be zero.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_artifacts_v2(
    version_dir: Path,
    encoder: RankingEncoder,
    model: DeepFMV2,
    meta: ModelMeta,
    *,
    activate: bool = False,
) -> None:
    """Write a fresh immutable version; CURRENT changes only when activate=True."""
    _validate_version(version_dir, meta)
    _check(encoder, model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    info = _ArtifactV2(
        format_version=2,
        encoder_state=encoder.to_state(),
        table_sizes=dict(encoder.table_sizes),
        embedding_dim=model.embedding_dim,
        hidden_layers=list(model.hidden_layers),
        dropout=model.dropout,
        max_position=model.max_position,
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
        load_artifacts_v2(version_dir, meta)
        _atomic_text(version_dir.parent / CURRENT_FILE, f"{version_dir.name}\n")


def load_artifacts_v2(version_dir: Path, meta: ModelMeta) -> tuple[RankingEncoder, DeepFMV2]:
    """Validate and restore (encoder, eval-mode CPU model); ValueError if invalid."""
    try:
        _validate_version(version_dir, meta)
        meta_path = version_dir / META_FILE
        if not meta_path.is_file():
            raise ValueError("meta.json is missing (incomplete version).")
        if ModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8")) != meta:
            raise ValueError("Stored meta.json does not match supplied ModelMeta.")
        info = _ArtifactV2.model_validate_json(
            (version_dir / ARTIFACT_FILE).read_text(encoding="utf-8")
        )
        encoder = RankingEncoder.from_state(info.encoder_state)
        if list(info.table_sizes) != list(TABLES) or info.table_sizes != encoder.table_sizes:
            raise ValueError("Artifact table sizes do not match the encoder state.")
        tensor_path = version_dir / TENSORS_FILE
        if _sha256(tensor_path) != info.tensors_sha256:
            raise ValueError("Tensor file checksum mismatch.")
        with np.load(tensor_path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != info.tensor_names:
                raise ValueError("Unexpected tensor archive entries.")
            state = {name: torch.from_numpy(arrays[name].copy()) for name in arrays.files}
        with torch.random.fork_rng(devices=[]):
            model = DeepFMV2(
                info.table_sizes,
                info.embedding_dim,
                info.hidden_layers,
                dropout=info.dropout,
                max_position=info.max_position,
            )
        expected = model.state_dict()
        if sorted(expected) != info.tensor_names:
            raise ValueError("Tensor entries do not match the DeepFM v2 architecture.")
        for name, tensor in state.items():
            if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                raise ValueError(f"Tensor {name} has an unexpected shape or dtype.")
        model.load_state_dict(state, strict=True)
        _check(encoder, model)
        model.eval()
        return encoder, model
    except ValueError:
        raise
    except (OSError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"Invalid DeepFM v2 artifacts in {version_dir}: {error}") from error

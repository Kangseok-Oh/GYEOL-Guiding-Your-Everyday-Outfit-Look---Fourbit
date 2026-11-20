"""Session GRU artifact format v1 (Part C); no pickle.

models/session_gru/v<N>/:
- tensors.npz: SessionGRU state_dict (np.load allow_pickle=False)
- artifact.json: format_version, vocabulary state, architecture, max_len, tensor names,
  SHA-256 of tensors.npz
- meta.json: shared ModelMeta, written last (completion marker)
CURRENT is written only when activate=True (never by the training CLI).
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
from src.recommendation.session.features import INPUT_TABLES, PAD, SessionVocab
from src.recommendation.session.model import SessionGRU

MODEL_NAME = "session_gru"
TENSORS_FILE = "tensors.npz"
ARTIFACT_FILE = "artifact.json"
_Pos = Annotated[int, Field(strict=True, gt=0)]


class _Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    format_version: Literal[1]
    vocab_state: dict[str, Any]
    table_sizes: dict[str, _Pos]
    n_targets: _Pos
    embedding_dim: _Pos
    hidden_dim: _Pos
    dropout: float
    max_len: _Pos
    tensor_names: list[str]
    tensors_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def validate_version(version_dir: Path, meta: ModelMeta) -> None:
    if (
        meta.model != MODEL_NAME
        or version_dir.parent.name != MODEL_NAME
        or version_dir.name != f"v{meta.version}"
        or parse_version(version_dir.name) != meta.version
    ):
        raise ValueError("Version directory must be session_gru/v<N> matching ModelMeta.")
    if meta.data.train_end > meta.data.valid_end:
        raise ValueError("ModelMeta data.train_end must not be after data.valid_end.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        with temporary.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check(vocab: SessionVocab, model: SessionGRU) -> None:
    if model.table_sizes != vocab.table_sizes or model.n_targets != vocab.n_targets:
        raise ValueError("Session GRU shape does not match the vocabulary.")
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Session GRU weight {name} must be finite.")
    for emb in model.embeddings:
        assert isinstance(emb, torch.nn.Embedding)
        if torch.count_nonzero(emb.weight[PAD]) != 0:
            raise ValueError("Embedding padding rows must be zero.")


def save_artifacts(
    version_dir: Path,
    vocab: SessionVocab,
    model: SessionGRU,
    max_len: int,
    meta: ModelMeta,
    *,
    activate: bool = False,
) -> None:
    validate_version(version_dir, meta)
    _check(vocab, model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    info = _Artifact(
        format_version=1,
        vocab_state=vocab.to_state(),
        table_sizes=dict(model.table_sizes),
        n_targets=model.n_targets,
        embedding_dim=model.embedding_dim,
        hidden_dim=model.hidden_dim,
        dropout=model.dropout,
        max_len=max_len,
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
        load_artifacts(version_dir, meta)
        _atomic_text(version_dir.parent / CURRENT_FILE, f"{version_dir.name}\n")


def load_artifacts(version_dir: Path, meta: ModelMeta) -> tuple[SessionVocab, SessionGRU, int]:
    """(vocab, eval-mode CPU model, max_len); ValueError if incomplete or corrupt."""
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
        vocab = SessionVocab.from_state(info.vocab_state)
        if list(info.table_sizes) != list(INPUT_TABLES) or info.table_sizes != vocab.table_sizes:
            raise ValueError("Artifact table sizes do not match the vocabulary.")
        tensor_path = version_dir / TENSORS_FILE
        if _sha256(tensor_path) != info.tensors_sha256:
            raise ValueError("Tensor file checksum mismatch.")
        with np.load(tensor_path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != info.tensor_names:
                raise ValueError("Unexpected tensor archive entries.")
            state = {name: torch.from_numpy(arrays[name].copy()) for name in arrays.files}
        with torch.random.fork_rng(devices=[]):
            model = SessionGRU(
                info.table_sizes, info.n_targets, info.embedding_dim, info.hidden_dim, info.dropout
            )
        expected = model.state_dict()
        if sorted(expected) != info.tensor_names:
            raise ValueError("Tensor entries do not match the Session GRU architecture.")
        for name, tensor in state.items():
            if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                raise ValueError(f"Tensor {name} has an unexpected shape or dtype.")
        model.load_state_dict(state, strict=True)
        _check(vocab, model)
        return vocab, model.eval(), info.max_len
    except ValueError:
        raise
    except (OSError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"Invalid Session GRU artifacts in {version_dir}: {error}") from error

"""DeepFM artifact format v3 (Part C): v2 + frozen item-statistics snapshot; no pickle.

models/deepfm/v<N>/ contains:
- tensors.npz: DeepFMItemStats state_dict as plain arrays
- item_snapshot.npz: per-item counts / decayed sums at the snapshot time K (product IDs as a
  unicode array), built from TRAIN events before K only
- artifact.json: format_version 3, RankingEncoder state, ItemFeatureState (features, prior,
  standardisation, half-life), snapshot time, architecture, tensor names, SHA-256 of both files
- meta.json: shared ModelMeta, written last (completion marker)

Formats 1 and 2 are unchanged; loader.py dispatches on artifact.json format_version.
CURRENT is only written when activate=True.
"""

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from zipfile import BadZipFile

import numpy as np
import torch
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta
from src.recommendation.ranking.artifacts import ARTIFACT_FILE, TENSORS_FILE, _atomic_text
from src.recommendation.ranking.artifacts import validate_version as _validate_version
from src.recommendation.ranking.features_v2 import MISSING_INDEX, TABLES, RankingEncoder
from src.recommendation.ranking.item_stats import (
    ItemFeatureEncoder,
    ItemFeatureState,
    ItemSnapshot,
    time_us,
)
from src.recommendation.ranking.model_item import DeepFMItemStats

FORMAT_VERSION = 3
SNAPSHOT_FILE = "item_snapshot.npz"
_SNAPSHOT_KEYS = ["d_click", "d_imp", "n_click", "n_imp", "product_ids"]
_Size = Annotated[int, Field(strict=True, gt=0)]
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _ArtifactV3(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    format_version: Literal[3]
    encoder_state: dict[str, Any]
    item_feature_state: dict[str, Any]
    snapshot_time: AwareDatetime
    snapshot_items: _Size
    table_sizes: dict[str, _Size]
    embedding_dim: _Size
    hidden_layers: list[_Size]
    n_item_fields: _Size
    dropout: float
    max_position: Annotated[int, Field(strict=True, ge=0)]
    seed: int
    tensor_names: list[str]
    tensors_sha256: _Sha
    snapshot_sha256: _Sha


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(encoder: RankingEncoder, items: ItemFeatureEncoder, model: DeepFMItemStats) -> None:
    if model.table_sizes != encoder.table_sizes:
        raise ValueError("DeepFM table sizes do not match the encoder.")
    if model.n_item_fields != items.n_features:
        raise ValueError("Item field count does not match the item feature state.")
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"DeepFM weight {name} must be finite.")
    base = model.base
    for emb in [*base.vectors.values(), *base.single_linear, *base.multi_linear]:
        assert isinstance(emb, torch.nn.Embedding)
        if torch.count_nonzero(emb.weight[MISSING_INDEX]) != 0:
            raise ValueError("Embedding padding rows must be zero.")


def save_artifacts_v3(
    version_dir: Path,
    encoder: RankingEncoder,
    items: ItemFeatureEncoder,
    model: DeepFMItemStats,
    meta: ModelMeta,
    *,
    activate: bool = False,
) -> None:
    """Write a fresh immutable version; CURRENT changes only when activate=True."""
    _validate_version(version_dir, meta)
    _check(encoder, items, model)
    snap = items.snapshot
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    snapshot_time = (epoch + timedelta(microseconds=snap.k_us)).astimezone(
        meta.data.train_end.tzinfo
    )
    if time_us(snapshot_time) != snap.k_us:
        raise ValueError("Snapshot time is not representable in microseconds.")
    if snapshot_time > meta.data.train_end:
        raise ValueError("Item snapshot is later than the training data end (leakage).")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    version_dir.mkdir(parents=True, exist_ok=False)
    tensor_path = version_dir / TENSORS_FILE
    with tensor_path.open("wb") as file:
        np.savez(file, **{name: tensor.numpy() for name, tensor in state.items()})
    snapshot_path = version_dir / SNAPSHOT_FILE
    with snapshot_path.open("wb") as file:
        np.savez(
            file,
            product_ids=np.asarray(snap.product_ids, dtype=np.str_),
            n_imp=snap.n_imp,
            n_click=snap.n_click,
            d_imp=snap.d_imp,
            d_click=snap.d_click,
        )
    info = _ArtifactV3(
        format_version=3,
        encoder_state=encoder.to_state(),
        item_feature_state=items.state.model_dump(mode="json"),
        snapshot_time=snapshot_time,
        snapshot_items=len(snap.product_ids),
        table_sizes=dict(encoder.table_sizes),
        embedding_dim=model.base.embedding_dim,
        hidden_layers=list(model.base.hidden_layers),
        n_item_fields=model.n_item_fields,
        dropout=model.base.dropout,
        max_position=model.max_position,
        seed=model.seed,
        tensor_names=sorted(state),
        tensors_sha256=_sha256(tensor_path),
        snapshot_sha256=_sha256(snapshot_path),
    )
    _atomic_text(version_dir / ARTIFACT_FILE, info.model_dump_json(indent=2))
    _atomic_text(version_dir / META_FILE, meta.model_dump_json(indent=2))
    if activate:
        load_artifacts_v3(version_dir, meta)
        _atomic_text(version_dir.parent / CURRENT_FILE, f"{version_dir.name}\n")


def load_artifacts_v3(
    version_dir: Path, meta: ModelMeta
) -> tuple[RankingEncoder, ItemFeatureEncoder, DeepFMItemStats]:
    """Validate and restore (encoder, item encoder, eval-mode CPU model); ValueError if invalid."""
    try:
        _validate_version(version_dir, meta)
        meta_path = version_dir / META_FILE
        if not meta_path.is_file():
            raise ValueError("meta.json is missing (incomplete version).")
        if ModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8")) != meta:
            raise ValueError("Stored meta.json does not match supplied ModelMeta.")
        info = _ArtifactV3.model_validate_json(
            (version_dir / ARTIFACT_FILE).read_text(encoding="utf-8")
        )
        if info.snapshot_time > meta.data.train_end:
            raise ValueError("Item snapshot is later than the training data end (leakage).")
        encoder = RankingEncoder.from_state(info.encoder_state)
        if list(info.table_sizes) != list(TABLES) or info.table_sizes != encoder.table_sizes:
            raise ValueError("Artifact table sizes do not match the encoder state.")
        tensor_path, snapshot_path = version_dir / TENSORS_FILE, version_dir / SNAPSHOT_FILE
        if _sha256(tensor_path) != info.tensors_sha256:
            raise ValueError("Tensor file checksum mismatch.")
        if _sha256(snapshot_path) != info.snapshot_sha256:
            raise ValueError("Item snapshot checksum mismatch.")
        feature_state = ItemFeatureState.model_validate(info.item_feature_state)
        with np.load(snapshot_path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != _SNAPSHOT_KEYS:
                raise ValueError("Unexpected item snapshot entries.")
            snapshot = ItemSnapshot(
                k_us=time_us(info.snapshot_time),
                product_ids=tuple(str(p) for p in arrays["product_ids"]),
                n_imp=arrays["n_imp"].astype(np.float64),
                n_click=arrays["n_click"].astype(np.float64),
                d_imp=arrays["d_imp"].astype(np.float64),
                d_click=arrays["d_click"].astype(np.float64),
                half_life_days=feature_state.half_life_days,
            )
        if len(snapshot.product_ids) != info.snapshot_items:
            raise ValueError("Item snapshot size does not match artifact.json.")
        items = ItemFeatureEncoder(feature_state, snapshot)
        with np.load(tensor_path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != info.tensor_names:
                raise ValueError("Unexpected tensor archive entries.")
            state = {name: torch.from_numpy(arrays[name].copy()) for name in arrays.files}
        with torch.random.fork_rng(devices=[]):
            model = DeepFMItemStats(
                info.table_sizes,
                info.embedding_dim,
                info.hidden_layers,
                info.n_item_fields,
                dropout=info.dropout,
                max_position=info.max_position,
                seed=info.seed,
            )
        expected = model.state_dict()
        if sorted(expected) != info.tensor_names:
            raise ValueError("Tensor entries do not match the DeepFM item-stats architecture.")
        for name, tensor in state.items():
            if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                raise ValueError(f"Tensor {name} has an unexpected shape or dtype.")
        model.load_state_dict(state, strict=True)
        _check(encoder, items, model)
        model.eval()
        return encoder, items, model
    except ValueError:
        raise
    except (OSError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"Invalid DeepFM v3 artifacts in {version_dir}: {error}") from error

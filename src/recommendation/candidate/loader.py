"""Part D entry point for Two-Tower versions (contracts.model_registry.TwoTowerLoader).

Dispatches on artifact.json ``format_version``:
  1  fixed ID-only baseline (unchanged behaviour; torch imported only on this path)
  2  feature Two-Tower + FAISS (artifacts_v2; numpy + faiss, never torch), optionally
     wrapped with the session GRU fusion (session_fusion.py, deps.session_encoder)
Every failure is raised as ValueError so ModelSet keeps the previous version on reload.
"""

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from src.contracts.model_registry import META_FILE, ModelDeps, ModelMeta
from src.contracts.recommendation import CandidateGenerator

_ERRORS = (OSError, ValueError, TypeError, RuntimeError, EOFError, BadZipFile, KeyError)


def load(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> CandidateGenerator:
    """Validate a complete version and restore CPU inference without training."""
    try:
        data = json.loads((version_dir / "artifact.json").read_text(encoding="utf-8"))
        version = data.get("format_version") if isinstance(data, dict) else None
        if version == 2:
            from src.recommendation.candidate.artifacts_v2 import load_v2
            from src.recommendation.candidate.session_fusion import with_session_fusion

            # two_tower.session_fusion (absent or weight 0 = the plain generator, unchanged)
            return with_session_fusion(load_v2(version_dir, meta, deps), deps)
        return _load_v1(version_dir, meta, deps)
    except _ERRORS as error:
        raise ValueError(f"Invalid Two-Tower artifacts in {version_dir}: {error}") from error


def _load_v1(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> CandidateGenerator:
    """ID-only v1: reads only the version directory; catalog from deps.products.
    FeatureStore and SessionEncoder are unused by this long-term ID-only baseline."""
    import torch

    from src.recommendation.candidate.artifacts import (
        ARTIFACT_FILE,
        TENSORS_FILE,
        _Artifact,
        _validate_vectors,
        _validate_version,
    )
    from src.recommendation.candidate.model import TwoTowerModel
    from src.recommendation.candidate.retrieval import InMemoryCandidateGenerator

    _validate_version(version_dir, meta)
    stored_meta = ModelMeta.model_validate_json(
        (version_dir / META_FILE).read_text(encoding="utf-8")
    )
    if stored_meta != meta:
        raise ValueError("Stored meta.json does not match supplied ModelMeta.")
    info = _Artifact.model_validate_json((version_dir / ARTIFACT_FILE).read_text(encoding="utf-8"))
    info.validate_indices()
    tensor_path = version_dir / TENSORS_FILE
    if hashlib.sha256(tensor_path.read_bytes()).hexdigest() != info.tensors_sha256:
        raise ValueError("Tensor file checksum mismatch.")
    with np.load(tensor_path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != ["item_embedding", "item_vectors", "user_embedding"]:
            raise ValueError("Unexpected tensor archive entries.")
        user = torch.from_numpy(arrays["user_embedding"].copy())
        item = torch.from_numpy(arrays["item_embedding"].copy())
        vectors = torch.from_numpy(arrays["item_vectors"].copy())
    _validate_vectors(user, item, vectors)
    if user.shape != (info.num_users, info.embedding_dim) or item.shape != (
        info.num_items,
        info.embedding_dim,
    ):
        raise ValueError("Tensor dimensions do not match artifact.json.")
    # Meta-device construction avoids random initialization and preserves caller RNG.
    with torch.device("meta"):
        model = TwoTowerModel(info.num_users, info.num_items, info.embedding_dim)
    model.load_state_dict(
        {"user_embedding.weight": user, "item_embedding.weight": item}, assign=True
    )
    model.eval()
    return InMemoryCandidateGenerator(
        model, info.user_id_to_index, info.product_id_to_index, deps.products, item_vectors=vectors
    )

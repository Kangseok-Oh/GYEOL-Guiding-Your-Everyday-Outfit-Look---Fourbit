"""Part D entry point for the session GRU (SessionEncoderLoader contract).

load() validates a complete models/session_gru/v<N>/ version and returns a CPU
GRUSessionEncoder. It reads only the version directory and deps.products (catalog
attributes); it never trains, never writes and does not use deps.feature_store or
deps.users (the caller passes the session clicks). Leakage gating by
meta.data.valid_end is done by the caller (ModelSet), as the contract specifies.
"""

from pathlib import Path

from src.contracts.model_registry import ModelDeps, ModelMeta
from src.contracts.recommendation import SessionEncoder
from src.recommendation.session.artifacts import load_artifacts
from src.recommendation.session.encoder import GRUSessionEncoder


def load(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> SessionEncoder:
    vocab, model, max_len = load_artifacts(version_dir, meta)
    try:
        return GRUSessionEncoder(vocab, model, deps.products, max_len)
    except ValueError as error:
        raise ValueError(f"Invalid Session GRU dependencies for {version_dir}: {error}") from error

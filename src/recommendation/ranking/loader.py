"""Part D entry point for the attribute-only DeepFM ranker (RankerLoader contract).

load() validates a complete models/deepfm/v<N>/ version and builds an
AttributeDeepFMRanker for CPU inference. It never trains and never writes. Only the
version directory, deps.products and deps.users (age_group and gender; never
persona) are read. deps.feature_store, deps.session_encoder, Redis and event files
are not used by this MVP. Leakage gating by meta.data.valid_end is done by the
caller (serving / offline runner), as the model_registry contract specifies.
"""

from pathlib import Path

from src.contracts.model_registry import ModelDeps, ModelMeta
from src.contracts.recommendation import Ranker
from src.recommendation.ranking.artifacts import load_artifacts
from src.recommendation.ranking.ranker import AttributeDeepFMRanker


def load(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> Ranker:
    """Restore a saved DeepFM version as a Ranker; raises ValueError if invalid."""
    encoder, model = load_artifacts(version_dir, meta)
    try:
        return AttributeDeepFMRanker(encoder, model, deps.products, deps.users)
    except ValueError as error:
        raise ValueError(f"Invalid DeepFM dependencies for {version_dir}: {error}") from error

"""Part D entry point for the DeepFM ranker (RankerLoader contract).

load() validates a complete models/deepfm/v<N>/ version and builds a Ranker for CPU
inference. It never trains and never writes. artifact.json format_version selects:

- 1: attribute-only AttributeDeepFMRanker (reads deps.products, deps.users).
- 2: history DeepFM v2 HistoryDeepFMRanker (also reads deps.feature_store for the
     user's OnlineUserFeatures at scoring time; persona is never read).

Leakage gating by meta.data.valid_end is done by the caller (serving / offline
runner), as the model_registry contract specifies.
"""

from pathlib import Path

from src.contracts.model_registry import ModelDeps, ModelMeta
from src.contracts.recommendation import Ranker
from src.recommendation.ranking.artifacts import load_artifacts
from src.recommendation.ranking.artifacts_v2 import artifact_format, load_artifacts_v2
from src.recommendation.ranking.ranker import AttributeDeepFMRanker
from src.recommendation.ranking.ranker_v2 import HistoryDeepFMRanker


def load(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> Ranker:
    """Restore a saved DeepFM version as a Ranker; raises ValueError if invalid."""
    if artifact_format(version_dir) == 2:
        encoder_v2, model_v2 = load_artifacts_v2(version_dir, meta)
        try:
            return HistoryDeepFMRanker(
                encoder_v2, model_v2, deps.products, deps.users, deps.feature_store
            )
        except ValueError as error:
            message = f"Invalid DeepFM v2 dependencies for {version_dir}: {error}"
            raise ValueError(message) from error
    encoder, model = load_artifacts(version_dir, meta)
    try:
        return AttributeDeepFMRanker(encoder, model, deps.products, deps.users)
    except ValueError as error:
        raise ValueError(f"Invalid DeepFM dependencies for {version_dir}: {error}") from error

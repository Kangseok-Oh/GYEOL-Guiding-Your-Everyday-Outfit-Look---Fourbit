from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from src.common.config import get_config
from src.contracts.features import OnlineUserFeatures
from src.contracts.model_registry import (
    ModelDeps,
    ModelMeta,
    RetrainRequest,
    SessionEncoderLoader,
    TrainingData,
    parse_version,
    version_dir,
)
from src.contracts.pipeline import (
    STRATEGY_FULL_PIPELINE,
    STRATEGY_POPULAR,
    STRATEGY_TWO_TOWER_ONLY,
    RecommendationResult,
)
from src.contracts.recommendation import SessionEncoder, SessionState
from src.feature_store.memory import InMemoryFeatureStore
from src.serving.catalog import load_catalog
from src.serving.stubs import StubFeatureUpdater, StubSessionEncoder

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=KST)


def test_online_features_default_is_empty_and_maps_to_session_state() -> None:
    f = OnlineUserFeatures(user_id="U1")
    assert f.n_events_total == 0
    assert f.session_state() == SessionState()

    f = OnlineUserFeatures(user_id="U1", session_id="S1", session_clicks=["P1", "P2"])
    assert f.session_state() == SessionState(session_id="S1", recent_clicks=["P1", "P2"])


def test_version_dir_and_parse_version() -> None:
    assert version_dir(Path("models"), "two_tower", 3) == Path("models/two_tower/v3")
    assert parse_version("v12\n") == 12
    with pytest.raises(ValueError):
        parse_version("3")


def test_model_meta_requires_aware_times_and_positive_version() -> None:
    data = TrainingData(train_end=NOW, valid_end=NOW, n_events=800_000)
    ModelMeta(
        model="deepfm",
        version=1,
        created_at=NOW,
        data=data,
        metrics={"auc": 0.72},
        params={"embedding_dim": 16},
    )
    with pytest.raises(ValidationError):
        ModelMeta(model="deepfm", version=0, created_at=NOW, data=data, metrics={}, params={})
    with pytest.raises(ValidationError):
        RetrainRequest(models=["unknown"], reason="manual", triggered_at=NOW)  # type: ignore[list-item]


def test_configured_strategy_is_a_known_name() -> None:
    known = {STRATEGY_POPULAR, STRATEGY_TWO_TOWER_ONLY, STRATEGY_FULL_PIPELINE}
    assert get_config()["recommendation"]["strategy"] in known


def test_recommendation_result_latency_defaults_to_zero() -> None:
    r = RecommendationResult(user_id="U1", strategy="popular", items=[], session=SessionState())
    assert r.latency.total_ms == 0.0
    assert r.trace is None


def test_loader_receives_version_dir_meta_and_deps(tmp_path: Path) -> None:
    catalog = load_catalog(get_config())
    deps = ModelDeps(
        config=get_config(),
        products=catalog.all(),
        users=[],
        feature_store=InMemoryFeatureStore(StubFeatureUpdater()),
    )
    meta = ModelMeta(
        model="session_gru",
        version=1,
        created_at=NOW,
        data=TrainingData(train_end=NOW, valid_end=NOW, n_events=0),
        metrics={},
        params={},
    )

    def load(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> SessionEncoder:
        assert version_dir.name == f"v{meta.version}"
        return StubSessionEncoder(catalog)

    loader: SessionEncoderLoader = load
    encoder = loader(version_dir(tmp_path, "session_gru", 1), meta, deps)
    assert encoder.interest([]) is None

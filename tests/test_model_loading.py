from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from src.common.config import get_config
from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    ModelDeps,
    ModelMeta,
    ModelName,
    TrainingData,
    version_dir,
)
from src.contracts.recommendation import Candidate, RankingContext, SessionState
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.pipeline import OfflineRunner
from src.serving import models as models_module
from src.serving.catalog import load_catalog
from src.serving.models import Fallbacks, Loader, ModelSet
from src.serving.stubs import (
    StubCandidateGenerator,
    StubFeatureUpdater,
    StubRanker,
    StubSessionEncoder,
)

KST = ZoneInfo("Asia/Seoul")
TRAINED_UNTIL = datetime(2026, 11, 1, tzinfo=KST)


class FakeEncoder:
    def __init__(self, version: int) -> None:
        self.version = version

    def encode(self, clicks: Sequence[str]) -> NDArray[np.float32]:
        return np.zeros(1, dtype=np.float32)

    def interest(self, clicks: Sequence[str]) -> str | None:
        return f"gru-v{self.version}"


class FakeGenerator:
    def __init__(self, version: int, encoder: object, product_id: str) -> None:
        self.version = version
        self.encoder = encoder
        self.product_id = product_id

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return [Candidate(product_id=self.product_id, score=float(self.version))][:n]


class FakeRanker:
    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        return [0.5] * len(product_ids)


def _publish(
    models_dir: Path,
    model: ModelName,
    version: int,
    train_end: datetime = TRAINED_UNTIL,
    valid_end: datetime | None = None,
) -> None:
    path = version_dir(models_dir, model, version)
    path.mkdir(parents=True)
    valid_end = valid_end or train_end
    meta = ModelMeta(
        model=model,
        version=version,
        created_at=valid_end + timedelta(hours=1),
        data=TrainingData(train_end=train_end, valid_end=valid_end, n_events=10),
        metrics={},
        params={},
    )
    (path / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    (models_dir / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")


def _loaders(calls: list[tuple[str, int]]) -> dict[ModelName, Loader | None]:
    def gru(path: Path, meta: ModelMeta, deps: ModelDeps) -> FakeEncoder:
        calls.append(("session_gru", meta.version))
        return FakeEncoder(meta.version)

    def two_tower(path: Path, meta: ModelMeta, deps: ModelDeps) -> FakeGenerator:
        calls.append(("two_tower", meta.version))
        pid = deps.products[0].product_id if deps.products else "P1"
        return FakeGenerator(meta.version, deps.session_encoder, pid)

    def deepfm(path: Path, meta: ModelMeta, deps: ModelDeps) -> FakeRanker:
        calls.append(("deepfm", meta.version))
        return FakeRanker()

    return {"session_gru": gru, "two_tower": two_tower, "deepfm": deepfm}


@pytest.fixture
def fallbacks() -> Fallbacks:
    catalog = load_catalog(get_config())
    return Fallbacks(StubSessionEncoder(catalog), StubCandidateGenerator(catalog), StubRanker())


def _deps() -> ModelDeps:
    return ModelDeps(config=get_config(), products=[], users=[],
                     feature_store=InMemoryFeatureStore(StubFeatureUpdater()))  # fmt: skip


def _set(
    tmp_path: Path, fallbacks: Fallbacks, calls: list[tuple[str, int]], **kw: object
) -> ModelSet:
    return ModelSet(tmp_path / "models", _deps(), fallbacks, loaders=_loaders(calls), **kw)  # type: ignore[arg-type]


def test_missing_models_use_stubs(tmp_path: Path, fallbacks: Fallbacks) -> None:
    models = _set(tmp_path, fallbacks, [])
    assert models.versions() == {"session_gru": None, "two_tower": None, "deepfm": None}
    assert models.generator is fallbacks.generator and models.ranker is fallbacks.ranker


def test_each_model_swaps_in_independently(tmp_path: Path, fallbacks: Fallbacks) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    models = _set(tmp_path, fallbacks, [])
    assert models.versions() == {"session_gru": None, "two_tower": 1, "deepfm": None}
    assert isinstance(models.generator, FakeGenerator)
    assert models.generator.encoder is None  # session_gru가 없으면 deps.session_encoder는 None
    assert models.ranker is fallbacks.ranker


def test_load_order_passes_session_encoder_to_two_tower(
    tmp_path: Path, fallbacks: Fallbacks
) -> None:
    for model in ("deepfm", "two_tower", "session_gru"):
        _publish(tmp_path / "models", model, 1)  # type: ignore[arg-type]
    calls: list[tuple[str, int]] = []
    models = _set(tmp_path, fallbacks, calls)
    assert [m for m, _ in calls] == ["session_gru", "two_tower", "deepfm"]
    generator = models.generator
    assert isinstance(generator, FakeGenerator) and generator.encoder is models.session_encoder


def test_current_change_reloads_model_and_dependents(tmp_path: Path, fallbacks: Fallbacks) -> None:
    for model in ("session_gru", "two_tower", "deepfm"):
        _publish(tmp_path / "models", model, 1)  # type: ignore[arg-type]
    calls: list[tuple[str, int]] = []
    models = _set(tmp_path, fallbacks, calls)
    calls.clear()

    assert models.refresh() == []
    _publish(tmp_path / "models", "session_gru", 2)
    assert models.refresh() == ["session_gru", "two_tower"]  # two_tower는 새 인코더로 다시 만든다
    assert calls == [("session_gru", 2), ("two_tower", 1)]
    assert models.session_encoder.interest([]) == "gru-v2"


def test_failed_reload_keeps_previous_version(tmp_path: Path, fallbacks: Fallbacks) -> None:
    _publish(tmp_path / "models", "deepfm", 1)
    calls: list[tuple[str, int]] = []
    loaders = _loaders(calls)

    def broken(path: Path, meta: ModelMeta, deps: ModelDeps) -> FakeRanker:
        if meta.version == 2:
            raise OSError("가중치 파일 손상")
        return FakeRanker()

    loaders["deepfm"] = broken
    models = ModelSet(tmp_path / "models", _deps(), fallbacks, loaders=loaders)
    first = models.ranker
    _publish(tmp_path / "models", "deepfm", 2)
    assert models.refresh() == []
    assert models.ranker is first and models.versions()["deepfm"] == 1


def test_initial_load_failure_raises(tmp_path: Path, fallbacks: Fallbacks) -> None:
    _publish(tmp_path / "models", "deepfm", 1)

    def broken(path: Path, meta: ModelMeta, deps: ModelDeps) -> FakeRanker:
        raise OSError("가중치 파일 손상")

    with pytest.raises(OSError, match="손상"):
        ModelSet(tmp_path / "models", _deps(), fallbacks, loaders={"deepfm": broken})


def test_offline_rejects_model_trained_past_as_of(tmp_path: Path, fallbacks: Fallbacks) -> None:
    _publish(tmp_path / "models", "two_tower", 1, train_end=TRAINED_UNTIL)
    _set(tmp_path, fallbacks, [], as_of=TRAINED_UNTIL)  # train_end == as_of는 허용
    with pytest.raises(ValueError, match="leakage"):
        _set(tmp_path, fallbacks, [], as_of=TRAINED_UNTIL - timedelta(days=1))


def test_offline_loads_model_tuned_on_valid_for_valid_evaluation(
    tmp_path: Path, fallbacks: Fallbacks
) -> None:
    # TRAIN으로 학습하고 VALID로 튜닝한 최종 모델: VALID 평가(as_of = train_end)에 쓸 수 있다
    _publish(
        tmp_path / "models",
        "two_tower",
        1,
        train_end=TRAINED_UNTIL,
        valid_end=TRAINED_UNTIL + timedelta(days=10),
    )
    models = _set(tmp_path, fallbacks, [], as_of=TRAINED_UNTIL)
    assert models.versions()["two_tower"] == 1


def test_offline_does_not_hot_reload(tmp_path: Path, fallbacks: Fallbacks) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    models = _set(tmp_path, fallbacks, [], as_of=TRAINED_UNTIL + timedelta(days=1))
    _publish(tmp_path / "models", "two_tower", 2)
    assert models.refresh() == [] and models.versions()["two_tower"] == 1


def test_missing_loader_module_falls_back_to_stub(
    tmp_path: Path, fallbacks: Fallbacks, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        models_module.LOADER_MODULES,
        "two_tower",
        "src.recommendation.candidate._missing_loader_for_test",
    )
    _publish(tmp_path / "models", "two_tower", 1)
    models = ModelSet(tmp_path / "models", _deps(), fallbacks)
    assert models.versions()["two_tower"] is None and models.generator is fallbacks.generator


def test_offline_runner_uses_loaded_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    calls: list[tuple[str, int]] = []
    loaders = _loaders(calls)
    monkeypatch.setattr(models_module, "import_loader", lambda model: loaders[model])
    config = get_config()
    config["paths"]["models_dir"] = str(tmp_path / "models")
    pids = [p.product_id for p in load_catalog(config).all()]
    as_of = TRAINED_UNTIL + timedelta(days=1)
    events = pd.DataFrame([
        {"event_id": f"E{i}", "user_id": "U1", "session_id": "S1", "event_type": "view",
         "product_id": pids[i], "query": None, "position": None,
         "timestamp": TRAINED_UNTIL + timedelta(minutes=i)}
        for i in range(6)
    ])  # fmt: skip

    runner = OfflineRunner.from_events(config, events, as_of)
    [result] = runner.run(["U1"], n=10, with_trace=True)
    assert runner.services.models.versions()["two_tower"] == 1
    assert result.trace is not None
    assert [c.product_id for c in result.trace.candidates] == [pids[0]]  # FakeGenerator 결과
    assert ("two_tower", 1) in calls

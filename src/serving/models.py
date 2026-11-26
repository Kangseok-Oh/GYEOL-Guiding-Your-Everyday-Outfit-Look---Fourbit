"""모델 버전 로딩·교체 (계약 src/contracts/model_registry.py, D 쪽).

모델마다 models/<model>/CURRENT 버전을 C의 로더(src/recommendation/<pkg>/loader.py의 load)로 읽는다.
- CURRENT가 없거나 로더 모듈이 아직 없으면 그 모델 자리에 stub을 쓴다 (모델별로 따로 교체된다).
- 로드 순서는 session_gru → two_tower(deps.session_encoder) → deepfm.
- 온라인(as_of 없음): 요청마다 CURRENT 내용을 확인해 바뀐 모델과 그 모델에 의존하는 모델을 다시
  로드한다. 다시 로드하다 실패하면 이전 버전을 계속 쓴다.
- 오프라인(as_of 지정): 시작할 때 한 번만 로드하고, meta.data.train_end > as_of인 버전은 거부한다
  (as_of 이후 데이터로 학습한 모델로 평가하지 않는다). valid_end(튜닝 구간)는 보지 않는다.
- 시작할 때 로더가 실패하면 예외를 그대로 낸다. 모델 파일이 깨졌는데 stub으로 조용히 돌지 않게 한다.

정적 프로필(products·users)과 FeatureStore는 ModelDeps로 넘긴다. 오프라인 러너의 as_of 시점 스토어가
모델 안까지 그대로 전달된다.
"""

import importlib
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.common.config import get_path
from src.contracts.model_registry import CURRENT_FILE, ModelDeps, ModelName
from src.contracts.recommendation import (
    Candidate,
    CandidateGenerator,
    Ranker,
    RankingContext,
    SessionEncoder,
    SessionState,
)
from src.contracts.schemas import User
from src.pipeline.monitor.registry import CurrentVersion, read_current

logger = logging.getLogger(__name__)

LOAD_ORDER: tuple[ModelName, ...] = ("session_gru", "two_tower", "deepfm")
LOADER_MODULES: dict[ModelName, str] = {
    "session_gru": "src.recommendation.session.loader",
    "two_tower": "src.recommendation.candidate.loader",
    "deepfm": "src.recommendation.ranking.loader",
}
DEPENDENTS: dict[ModelName, tuple[ModelName, ...]] = {"session_gru": ("two_tower",)}

# (version_dir, meta, deps) → 계약 객체. 계약의 TwoTowerLoader 등과 같은 모양
Loader = Callable[..., object]


def import_loader(model: ModelName) -> Loader | None:
    """C의 로더 함수. 로더 모듈이 아직 없으면 None (그 안의 import 오류는 그대로 낸다)."""
    name = LOADER_MODULES[model]
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            return None
        raise
    return cast(Loader, module.load)


@dataclass(frozen=True)
class Fallbacks:
    """모델이 없을 때 쓰는 stub."""

    session_encoder: SessionEncoder
    generator: CandidateGenerator
    ranker: Ranker


def load_users(config: dict[str, Any]) -> list[User]:
    path = get_path("users", config)
    if not path.exists():
        logger.warning("사용자 프로필 %s가 없어 로더에 빈 목록을 넘긴다", path)
        return []
    return [User.model_validate(r) for r in pd.read_parquet(path).to_dict("records")]


class ModelSet:
    def __init__(
        self,
        models_dir: Path,
        deps: ModelDeps,
        fallbacks: Fallbacks,
        as_of: datetime | None = None,
        loaders: Mapping[ModelName, Loader | None] | None = None,
    ) -> None:
        self._models_dir = models_dir
        self._deps = deps
        self._fallbacks = fallbacks
        self._as_of = as_of
        self._loaders = (
            dict(loaders) if loaders is not None else {m: import_loader(m) for m in LOAD_ORDER}
        )
        self._lock = threading.Lock()
        self._markers: dict[ModelName, str | None] = {}
        self._versions: dict[ModelName, CurrentVersion | None] = {}
        self._objects: dict[ModelName, object] = {}
        with self._lock:
            self._reload(list(LOAD_ORDER), initial=True)

    # 계약 객체 (서빙에서는 아래 Swappable* 프록시를 통해 쓴다)
    @property
    def session_encoder(self) -> SessionEncoder:
        return cast(SessionEncoder, self._get("session_gru", self._fallbacks.session_encoder))

    @property
    def generator(self) -> CandidateGenerator:
        return cast(CandidateGenerator, self._get("two_tower", self._fallbacks.generator))

    @property
    def ranker(self) -> Ranker:
        return cast(Ranker, self._get("deepfm", self._fallbacks.ranker))

    def versions(self) -> dict[ModelName, int | None]:
        """모델별 로드된 버전 (stub이면 None). /health·로그용."""
        return {m: (v.meta.version if (v := self._versions.get(m)) else None) for m in LOAD_ORDER}

    def refresh(self) -> list[ModelName]:
        """CURRENT가 바뀐 모델과 그 의존 모델을 다시 로드하고, 다시 로드한 모델을 돌려준다."""
        if self._as_of is not None:
            return []
        changed = [m for m in LOAD_ORDER if self._marker(m) != self._markers.get(m)]
        if not changed:
            return []
        with self._lock:
            changed = [m for m in LOAD_ORDER if self._marker(m) != self._markers.get(m)]
            targets = {m for c in changed for m in (c, *DEPENDENTS.get(c, ()))}
            return self._reload([m for m in LOAD_ORDER if m in targets], initial=False)

    def _get(self, model: ModelName, fallback: object) -> object:
        self.refresh()
        return self._objects.get(model, fallback)

    def _marker(self, model: ModelName) -> str | None:
        path = self._models_dir / model / CURRENT_FILE
        try:
            return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None

    def _reload(self, models: Sequence[ModelName], initial: bool) -> list[ModelName]:
        reloaded = []
        for model in models:
            marker = self._marker(model)
            try:
                loaded = self._load(model)
            except Exception:
                if initial:
                    raise
                logger.exception("%s 다시 로드 실패. 이전 버전을 계속 쓴다", model)
                self._markers[model] = marker  # 같은 실패를 요청마다 반복하지 않는다
                continue
            self._markers[model] = marker
            if loaded is None:
                self._versions.pop(model, None)
                self._objects.pop(model, None)
            else:
                self._versions[model], self._objects[model] = loaded
            reloaded.append(model)
        return reloaded

    def _load(self, model: ModelName) -> tuple[CurrentVersion, object] | None:
        current = read_current(self._models_dir, model)
        if current is None:
            logger.info("%s: 서빙할 버전이 없어 stub을 쓴다", model)
            return None
        loader = self._loaders.get(model)
        if loader is None:
            logger.warning("%s v%d가 있지만 로더(%s.load)가 없어 stub을 쓴다",
                           model, current.meta.version, LOADER_MODULES[model])  # fmt: skip
            return None
        if self._as_of is not None and current.meta.data.train_end > self._as_of:
            raise ValueError(
                f"{model} v{current.meta.version}은 {current.meta.data.train_end}까지의 데이터로 "
                f"학습했다. as_of={self._as_of} 평가에 쓰면 leakage다 (CURRENT를 이전 버전으로)"
            )
        encoder = self._objects.get("session_gru")
        deps = replace(self._deps, session_encoder=cast(SessionEncoder | None, encoder))
        obj = loader(current.path, current.meta, deps)
        logger.info("%s v%d 로딩 완료 (%s)", model, current.meta.version, current.path)
        return current, obj


class SwappableSessionEncoder:
    """요청마다 ModelSet의 현재 SessionEncoder로 넘긴다."""

    def __init__(self, models: ModelSet) -> None:
        self._models = models

    def encode(self, clicks: Sequence[str]) -> NDArray[np.float32]:
        return self._models.session_encoder.encode(clicks)

    def interest(self, clicks: Sequence[str]) -> str | None:
        return self._models.session_encoder.interest(clicks)


class SwappableGenerator:
    def __init__(self, models: ModelSet) -> None:
        self._models = models

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self._models.generator.generate(user_id, n, session)


class SwappableRanker:
    def __init__(self, models: ModelSet) -> None:
        self._models = models

    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        return self._models.ranker.score(user_id, product_ids, context)

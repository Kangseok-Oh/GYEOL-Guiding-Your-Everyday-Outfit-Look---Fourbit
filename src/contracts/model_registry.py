"""모델 버전 규약 · 재학습 트리거 계약 (C ↔ D).

디렉터리 (paths.models_dir 기준):
    models/<model>/v<N>/            # 버전별 산출물. 한 번 쓰면 수정하지 않는다
    models/<model>/v<N>/meta.json   # ModelMeta
    models/<model>/CURRENT          # 서빙할 버전 이름 한 줄 (예: "v3")

- 재학습 job(C)은 새 v<N+1>을 다 쓴 뒤 meta.json을 마지막에 쓰고, CURRENT를 임시 파일 +
  rename으로 원자적으로 바꾼다. meta.json이 없는 디렉터리는 미완성으로 보고 무시한다.
- 서빙(D)은 CURRENT가 바뀌면 다시 로드한다. 롤백은 CURRENT를 이전 버전으로 되돌린다.
- 같은 버전에 함께 쓰여야 하는 산출물은 같은 디렉터리에 둔다
  (예: two_tower/v3/ 안에 tower 가중치 + item 임베딩 + FAISS 인덱스).
- 재학습 트리거(D 모니터)는 RetrainRequest를 models/_retrain/requests/<시각>.json으로 쓰고,
  재학습 job은 `python -m src.pipeline.retrain --request <파일>`로 실행된다.

로더 (버전 디렉터리 → 계약 객체, C 구현 · D 호출):
- 모델마다 아래 위치에 `load` 함수 하나를 둔다. 시그니처는 TwoTowerLoader 등 Protocol을 따른다.
      two_tower   → src/recommendation/candidate/loader.py  load(...) -> CandidateGenerator
      deepfm      → src/recommendation/ranking/loader.py    load(...) -> Ranker
      session_gru → src/recommendation/session/loader.py    load(...) -> SessionEncoder
- 서빙·오프라인 러너(D)는 CURRENT 버전 디렉터리와 meta.json, ModelDeps를 넘긴다.
  호출 순서는 session_gru → two_tower(SessionEncoder 필요) → deepfm.
- 로더는 CPU에서 동작해야 하고(GPU는 torch.cuda.is_available()일 때만), 학습을 하지 않는다.
  실시간 행동 피처는 deps.feature_store로만 읽는다. 오프라인 러너는 as_of 이전 이벤트만 담은
  스토어를 넘기므로, 로더·모델이 Redis나 이벤트 파일을 직접 읽으면 leakage가 생긴다.
  상품·사용자 프로필 같은 정적 정보는 deps.products·deps.users로 받고, 버전 디렉터리 산출물
  (학습 기간 데이터로 만든 것)은 직접 읽는다.
- 오프라인 평가에서 D는 meta.data.train_end <= as_of인 버전만 로드한다 (as_of 이후 데이터로 학습한
  모델 방지). valid_end는 튜닝(epoch·변형 선택)에 쓴 구간이라 로드 기준으로 쓰지 않는다. 그래서
  VALID 평가(as_of = SplitMeta.train_end)에도 TRAIN으로 학습한 최종 모델을 쓸 수 있다. VALID로 고른
  모델을 VALID로 재면 약간 낙관적일 수 있어, 최종 보고는 test 평가(as_of = valid_end)로 한다.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.features import FeatureStore
from src.contracts.recommendation import CandidateGenerator, Ranker, SessionEncoder
from src.contracts.schemas import Product, User

ModelName = Literal["two_tower", "deepfm", "session_gru"]

CURRENT_FILE = "CURRENT"
META_FILE = "meta.json"
RETRAIN_REQUEST_DIR = "_retrain/requests"
_VERSION_RE = re.compile(r"^v(\d+)$")


class TrainingData(BaseModel):
    model_config = ConfigDict(frozen=True)

    train_end: AwareDatetime  # 학습에 쓴 마지막 이벤트 시각 이전 (오프라인 평가 leakage 검사 기준)
    valid_end: AwareDatetime  # 튜닝에 쓴 구간의 끝 (기록용)
    n_events: Annotated[int, Field(ge=0)]


class ModelMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: ModelName
    version: Annotated[int, Field(ge=1)]
    created_at: AwareDatetime
    data: TrainingData
    metrics: dict[str, float]  # valid 기준 (예: {"recall_at_300": 0.34}, {"auc": 0.72})
    params: dict[str, object]  # 하이퍼파라미터 스냅샷
    git_commit: str | None = None
    parent_version: int | None = None  # 재학습이면 이전 버전


class RetrainRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    models: list[ModelName]
    reason: Literal["new_logs", "metric_drop", "manual"]
    triggered_at: AwareDatetime
    new_log_count: Annotated[int, Field(ge=0)] = 0
    metrics: dict[str, float] = Field(default_factory=dict)  # 트리거 시점 모니터링 값


def version_dir(models_dir: Path, model: ModelName, version: int) -> Path:
    return models_dir / model / f"v{version}"


def parse_version(name: str) -> int:
    """'v3' → 3. 형식이 틀리면 ValueError."""
    m = _VERSION_RE.match(name.strip())
    if m is None:
        raise ValueError(f"버전 이름 형식은 v<N>이어야 한다: {name!r}")
    return int(m.group(1))


@dataclass(frozen=True)
class ModelDeps:
    """로더가 받는 실행 시점 의존성 (D가 만든다)."""

    config: dict[str, Any]  # configs/config.yaml 전체
    products: list[Product]  # 상품 카탈로그 (paths.products)
    # 사용자 프로필 (paths.users). persona는 decisions.md 미결(A·C) 결론 전까지 피처로 쓰지 않는다
    users: list[User]
    feature_store: FeatureStore  # 온라인 사용자 피처. 오프라인 러너는 as_of 시점 스토어
    session_encoder: SessionEncoder | None = None  # two_tower 로드 시 session_gru 결과


class TwoTowerLoader(Protocol):
    def __call__(
        self, version_dir: Path, meta: ModelMeta, deps: ModelDeps
    ) -> CandidateGenerator: ...


class RankerLoader(Protocol):
    def __call__(self, version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> Ranker: ...


class SessionEncoderLoader(Protocol):
    def __call__(self, version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> SessionEncoder: ...

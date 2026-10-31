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
"""

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ModelName = Literal["two_tower", "deepfm", "session_gru"]

CURRENT_FILE = "CURRENT"
META_FILE = "meta.json"
RETRAIN_REQUEST_DIR = "_retrain/requests"
_VERSION_RE = re.compile(r"^v(\d+)$")


class TrainingData(BaseModel):
    model_config = ConfigDict(frozen=True)

    train_end: AwareDatetime  # 학습에 쓴 마지막 이벤트 시각 이전 (test 기간 미포함 확인용)
    valid_end: AwareDatetime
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

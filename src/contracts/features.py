"""공통 피처 · Feature Store 계약 (C → D).

training-serving skew 방지: 이벤트로 온라인 피처를 갱신하는 순수 함수(FeatureUpdater)는
C가 src/features/에 하나만 구현한다. 오프라인 학습(로그 재생)과 온라인 서빙(D의 Redis
저장)이 같은 함수를 쓴다. D의 FeatureStore는 결과를 저장·조회만 한다.
"""

from collections.abc import Sequence
from typing import Annotated, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.recommendation import SessionState
from src.contracts.schemas import Event, ProductId, SessionId


class OnlineUserFeatures(BaseModel):
    """사용자 1명의 실시간 피처 (Redis 값). 명세: 최근 조회 상품, 세션 내 클릭 수."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    recent_views: list[ProductId] = Field(default_factory=list)  # 최근 조회, 오래된 것 → 최신
    session_id: SessionId | None = None
    session_clicks: list[ProductId] = Field(default_factory=list)  # 현재 세션 클릭(view) 순서
    session_click_count: Annotated[int, Field(ge=0)] = 0
    # 행동 이력 수: search·view·cart·purchase만 센다 (impression 제외). cold start 판별 (5개 미만)
    n_events_total: Annotated[int, Field(ge=0)] = 0
    updated_at: AwareDatetime | None = None

    def session_state(self) -> SessionState:
        return SessionState(session_id=self.session_id, recent_clicks=self.session_clicks)


class FeatureUpdater(Protocol):
    """C 구현 (src/features/). 상태를 바꾸지 않고 새 상태를 돌려주는 순수 함수."""

    def apply(self, state: OnlineUserFeatures, event: Event) -> OnlineUserFeatures:
        """이벤트 1건을 반영한다. 세션이 바뀌면 세션 피처를 초기화한다.

        impression은 n_events_total에 세지 않는다 (노출만 받은 사용자는 아직 신규 사용자다).
        """
        ...


class FeatureStore(Protocol):
    """D 구현 (src/feature_store/). 조회 p95 ≤ 10ms."""

    def get(self, user_id: str) -> OnlineUserFeatures:
        """없는 사용자는 빈 피처(OnlineUserFeatures(user_id=...))를 돌려준다."""
        ...

    def ingest(self, events: Sequence[Event]) -> None:
        """이벤트를 FeatureUpdater로 반영해 저장한다. 같은 사용자 이벤트는 시간순으로 적용한다."""
        ...

"""추천 전략 · 오프라인 러너 · MAB 피드백 계약 (C·D → A, D → B).

- 추천 전략은 모두 Recommender를 구현하고 이름으로 고른다 (config recommendation.strategy).
  A/B 테스트(B)는 전략 이름 두 개를 골라 비교한다.
- 오프라인 러너(src/recommendation/pipeline.py)는 API 없이 같은 Recommender를 호출한다.
  평가(A)는 as_of를 test 기간 시작 시각으로 넘겨, 그 이후 이벤트가 피처에 섞이지 않게 한다.
- 피드백(클릭·구매)은 FeedbackSink로 MAB 등에 전달한다.
"""

from collections.abc import Sequence
from typing import Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.recommendation import Candidate, RecommendedItem, ScoredItem, SessionState
from src.contracts.schemas import Event

# 기본 제공 전략 이름. 새 전략은 이름을 추가하고 config로 전환한다.
STRATEGY_POPULAR = "popular"  # 베이스라인: 인기도
STRATEGY_TWO_TOWER_ONLY = "two_tower_only"  # 베이스라인: 후보 생성만 (Ranking 없음)
STRATEGY_FULL_PIPELINE = "full_pipeline"  # 3-Stage + 세션


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class StageLatency(_Frozen):
    candidate_ms: float = 0.0
    ranking_ms: float = 0.0
    reranking_ms: float = 0.0
    total_ms: float = 0.0


class StageTrace(_Frozen):
    """Stage별 중간 결과. 평가(Recall@300, AUC)와 디버깅용. 서빙에서는 생략할 수 있다."""

    candidates: list[Candidate] = Field(default_factory=list)
    ranked: list[ScoredItem] = Field(default_factory=list)


class RecommendationResult(_Frozen):
    user_id: str
    strategy: str
    items: list[RecommendedItem]
    session: SessionState
    session_interest: str | None = None
    latency: StageLatency = Field(default_factory=StageLatency)
    trace: StageTrace | None = None


class Recommender(Protocol):
    """추천 전략. API 서빙, 오프라인 러너, A/B 테스트가 모두 이 인터페이스로 호출한다."""

    name: str

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: AwareDatetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        """user_id에게 n개를 추천한다.

        as_of: None이면 현재(온라인). 지정하면 그 시각 이전 데이터만 써서 추천한다 (오프라인 평가).
        with_trace: True면 Stage별 중간 결과를 trace에 담는다.
        """
        ...


class FeedbackSink(Protocol):
    """D 구현. 노출·클릭·구매 이벤트를 MAB 보상 등에 반영한다.

    호출하는 곳: POST /api/events (실시간), A/B 테스트 러너 (시뮬레이터 응답 직후).
    보상 정의 (v0): 탐색 슬롯으로 노출된 상품에 같은 세션 내 view가 있으면 1, 없으면 0.
    """

    def observe(self, events: Sequence[Event]) -> None: ...

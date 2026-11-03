"""인기·트렌딩 집계 계약 (D → C, D).

구현은 src/recommendation/reranking/popularity.py의 popular_items, trending_items 하나뿐이다.
- D: cold start 폴백(이력 5개 미만 사용자 → 인기 + 트렌딩)
- C: popular 베이스라인 전략
두 곳이 같은 함수를 써서 "인기"의 정의가 하나로 유지된다.

공통 규칙:
- events: Event 컬럼(schemas.Event)의 DataFrame. timestamp는 timezone-aware
- as_of 이전(timestamp < as_of) 이벤트만 쓴다 (leakage 방지)
- 점수는 이벤트 유형별 가중치(params.event_weights)의 합. 가중치가 없는 유형은 제외
- 결과는 점수 내림차순, 같은 점수는 product_id 오름차순 (결정적)
"""

from typing import Annotated, Any, Protocol

import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.schemas import EventType, ProductId


class ItemScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    product_id: ProductId
    score: float


class PopularityParams(BaseModel):
    """configs/config.yaml의 recommendation.popularity."""

    model_config = ConfigDict(frozen=True)

    event_weights: dict[EventType, float]
    popular_window_days: Annotated[int, Field(ge=1)]
    trending_recent_days: Annotated[int, Field(ge=1)]
    trending_baseline_days: Annotated[int, Field(ge=1)]
    trending_min_score: Annotated[float, Field(ge=0)]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PopularityParams":
        return cls.model_validate(config["recommendation"]["popularity"])


class PopularItemsFn(Protocol):
    def __call__(
        self, events: pd.DataFrame, as_of: AwareDatetime, n: int, params: PopularityParams
    ) -> list[ItemScore]:
        """[as_of - popular_window_days, as_of) 구간의 가중 합 상위 n개."""
        ...


class TrendingItemsFn(Protocol):
    def __call__(
        self, events: pd.DataFrame, as_of: AwareDatetime, n: int, params: PopularityParams
    ) -> list[ItemScore]:
        """최근 구간이 직전 비교 구간보다 얼마나 늘었는지(증가율) 상위 n개.

        최근 구간: [as_of - trending_recent_days, as_of)
        비교 구간: 최근 구간 바로 앞 trending_baseline_days일
        점수: (최근 가중 합 + 1) / (비교 구간을 최근 구간 길이로 환산한 가중 합 + 1)
        최근 가중 합이 trending_min_score 미만이면 제외한다.
        """
        ...

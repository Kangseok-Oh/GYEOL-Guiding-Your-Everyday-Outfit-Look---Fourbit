"""Cold start 폴백 (명세: 행동 이력 5개 미만 사용자 → 인기 + 트렌딩 상품).

StagedRecommender가 FeatureStore의 n_events_total로 신규 사용자를 판별하고, 후보 생성·랭킹 대신
이 폴백 목록을 ReRanker에 넘긴다. 다양성·탐색 슬롯·신규 상품 규칙은 일반 사용자와 똑같이 적용된다.

폴백 목록은 인기와 트렌딩을 한 개씩 번갈아 섞는다 (인기 먼저, 중복은 앞의 것만 남김).
점수는 섞은 순서를 지키도록 순위 기반 값(1위 1.0 → 마지막 1/len)으로 매긴다.
"""

import logging
from collections.abc import Sequence
from datetime import datetime
from itertools import zip_longest
from typing import Any, NamedTuple

import pandas as pd

from src.contracts.features import OnlineUserFeatures
from src.contracts.popularity import ItemScore, PopularityParams
from src.contracts.recommendation import Reason
from src.recommendation.reranking.popularity import popular_items, trending_items

logger = logging.getLogger(__name__)


class FallbackItem(NamedTuple):
    product_id: str
    score: float
    reason: Reason


class ColdStartFallback:
    def __init__(
        self,
        popular: Sequence[ItemScore],
        trending: Sequence[ItemScore],
        min_events: int,
        limit: int,
    ) -> None:
        self._min_events = min_events
        self._items = _interleave(popular, trending, limit)

    @classmethod
    def from_events(
        cls, events: pd.DataFrame, as_of: datetime, config: dict[str, Any]
    ) -> "ColdStartFallback":
        """as_of 이전 이벤트로 인기·트렌딩을 집계해 폴백 목록을 만든다."""
        params = PopularityParams.from_config(config)
        rec = config["recommendation"]
        limit = int(rec["candidate_n"])
        popular = popular_items(events, as_of, limit, params)
        trending = trending_items(events, as_of, limit, params)
        if not popular:
            logger.warning("cold start 폴백: %s 기준 인기 상품이 없다 (이벤트 구간 확인)", as_of)
        logger.info("cold start 폴백: 인기 %d개, 트렌딩 %d개 (as_of=%s)",
                    len(popular), len(trending), as_of)  # fmt: skip
        return cls(popular, trending, int(rec["reranking"]["cold_start_min_events"]), limit)

    def is_cold(self, features: OnlineUserFeatures) -> bool:
        return features.n_events_total < self._min_events

    def items(self) -> list[FallbackItem]:
        return list(self._items)


def _interleave(
    popular: Sequence[ItemScore], trending: Sequence[ItemScore], limit: int
) -> list[FallbackItem]:
    reasons: dict[str, Reason] = {}
    for pair in zip_longest(popular, trending):
        for item, reason in zip(pair, (Reason.POPULAR, Reason.TRENDING), strict=True):
            if item is not None and item.product_id not in reasons and len(reasons) < limit:
                reasons[item.product_id] = reason
    total = len(reasons)
    return [
        FallbackItem(product_id=pid, score=(total - i) / total, reason=reason)
        for i, (pid, reason) in enumerate(reasons.items())
    ]

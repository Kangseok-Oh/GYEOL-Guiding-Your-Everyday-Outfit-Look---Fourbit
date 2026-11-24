"""Cold start 폴백 (명세: 행동 이력 5개 미만 사용자 → 인기 + 트렌딩 상품).

StagedRecommender가 FeatureStore의 n_events_total로 신규 사용자를 판별하고, 후보 생성·랭킹 대신
이 폴백 목록을 ReRanker에 넘긴다. 다양성·탐색 슬롯·신규 상품 규칙은 일반 사용자와 똑같이 적용된다.

기본 목록은 인기 상품 trending_every개마다 트렌딩 상품 1개를 섞는다 (인기 먼저, 중복은 앞의 것만
남김). 조회 이력(recent_views)이 있는 사용자는 본 상품의 카테고리 셀(대분류, 소분류) 안 인기 상품을
기본 목록 앞에 둔다. 셀이 여러 개면 본 횟수에 비례해 번갈아 넣는다 (셀 c의 r번째 상품 순서 키
(r + 1) / 본 횟수). 셀 안 인기는 전체 인기와 같은 구간·가중치로 집계하고, 사유는 popular다.
점수는 목록 순서를 지키도록 순위 기반 값(1위 1.0 → 마지막 1/len)으로 매긴다.
"""

import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, NamedTuple

import pandas as pd

from src.contracts.features import OnlineUserFeatures
from src.contracts.popularity import ItemScore, PopularityParams
from src.contracts.recommendation import Reason
from src.contracts.schemas import Product
from src.recommendation.reranking.popularity import popular_scores, top_items, trending_items

logger = logging.getLogger(__name__)

Cell = tuple[str, str]  # (category_l1, category_l3). 소분류 이름은 대분류마다 겹친다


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
        trending_every: int = 1,
        cell_popular: Mapping[Cell, Sequence[str]] | None = None,
        cell_of: Mapping[str, Cell] | None = None,
    ) -> None:
        """cell_popular·cell_of를 주면 조회 이력이 있는 사용자에게 본 셀 안 인기를 먼저 준다."""
        if trending_every < 1:
            raise ValueError("trending_every는 1 이상이어야 한다")
        self._min_events = min_events
        self._limit = limit
        self._base = _mix(popular, trending, trending_every)
        self._items = _ranked(self._base, limit)
        self._cell_popular = cell_popular or {}
        self._cell_of = cell_of or {}

    @classmethod
    def from_events(
        cls,
        events: pd.DataFrame,
        as_of: datetime,
        config: dict[str, Any],
        products: Iterable[Product] = (),
    ) -> "ColdStartFallback":
        """as_of 이전 이벤트로 인기·트렌딩(과 products가 있으면 셀별 인기)을 집계한다."""
        params = PopularityParams.from_config(config)
        rec = config["recommendation"]
        limit = int(rec["candidate_n"])
        scores = popular_scores(events, as_of, params)  # 전체 인기와 셀별 인기가 같은 집계를 쓴다
        popular = top_items(scores, limit)
        trending = trending_items(events, as_of, limit, params)
        if not popular:
            logger.warning("cold start 폴백: %s 기준 인기 상품이 없다 (이벤트 구간 확인)", as_of)
        cell_of = {p.product_id: (p.category_l1, p.category_l3) for p in products}
        cell_popular = _cell_popular(scores, cell_of, limit) if cell_of else {}
        logger.info("cold start 폴백: 인기 %d개, 트렌딩 %d개, 인기 셀 %d개 (as_of=%s)",
                    len(popular), len(trending), len(cell_popular), as_of)  # fmt: skip
        return cls(
            popular,
            trending,
            int(rec["reranking"]["cold_start_min_events"]),
            limit,
            trending_every=int(rec["reranking"]["cold_start_trending_every"]),
            cell_popular=cell_popular,
            cell_of=cell_of,
        )

    def is_cold(self, features: OnlineUserFeatures) -> bool:
        return features.n_events_total < self._min_events

    def items(self, features: OnlineUserFeatures | None = None) -> list[FallbackItem]:
        """폴백 목록. features에 조회 이력이 있으면 본 셀 안 인기 상품을 앞에 둔다."""
        head = self._viewed_cells_popular(features) if features is not None else []
        if not head:
            return list(self._items)
        return _ranked([(pid, Reason.POPULAR) for pid in head] + self._base, self._limit)

    def _viewed_cells_popular(self, features: OnlineUserFeatures) -> list[str]:
        counts = Counter(self._cell_of[p] for p in features.recent_views if p in self._cell_of)
        keyed = [
            ((r + 1) / n, pid)
            for cell, n in counts.items()
            for r, pid in enumerate(self._cell_popular.get(cell, ())[: self._limit])
        ]
        keyed.sort(key=lambda k: k[0])  # 안정 정렬: 같은 키는 많이 본 셀 먼저
        return [pid for _, pid in keyed]


def _cell_popular(
    scores: pd.Series, cell_of: Mapping[str, Cell], limit: int
) -> dict[Cell, list[str]]:
    """셀별 인기 상위 limit개 (전체 인기 점수를 셀로 나눈 것, 동점은 product_id 순)."""
    df = scores.rename("score").rename_axis("product_id").reset_index()
    df["cell"] = df["product_id"].map(cell_of)
    df = df.dropna(subset=["cell"]).sort_values(["score", "product_id"], ascending=[False, True])
    return {cell: list(g["product_id"].head(limit)) for cell, g in df.groupby("cell", sort=False)}


def _mix(
    popular: Sequence[ItemScore], trending: Sequence[ItemScore], every: int
) -> list[tuple[str, Reason]]:
    """인기 every개마다 트렌딩 1개 (인기가 떨어지면 남은 트렌딩을 붙인다)."""
    out: list[tuple[str, Reason]] = []
    t = iter(trending)
    for i, item in enumerate(popular):
        out.append((item.product_id, Reason.POPULAR))
        if (i + 1) % every == 0:
            nxt = next(t, None)
            if nxt is not None:
                out.append((nxt.product_id, Reason.TRENDING))
    out += [(item.product_id, Reason.TRENDING) for item in t]
    return out


def _ranked(entries: Iterable[tuple[str, Reason]], limit: int) -> list[FallbackItem]:
    """중복은 앞의 것만 남기고 limit개까지 자른 뒤 순위 점수를 매긴다."""
    reasons: dict[str, Reason] = {}
    for pid, reason in entries:
        if pid not in reasons:
            reasons[pid] = reason
            if len(reasons) == limit:
                break
    total = len(reasons)
    return [
        FallbackItem(product_id=pid, score=(total - i) / total, reason=reason)
        for i, (pid, reason) in enumerate(reasons.items())
    ]

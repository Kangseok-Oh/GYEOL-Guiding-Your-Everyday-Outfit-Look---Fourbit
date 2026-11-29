"""3-Stage 추천 전략 (Recommender 계약 구현, 전략 이름 full_pipeline).

FeatureStore → CandidateGenerator → Ranker → ReRanker 순서로 호출하고 Stage별 시간을 잰다.
구성 요소는 계약 타입으로만 받으므로 stub과 실제 모델을 바꿔 끼울 수 있다.

신규 사용자(이력 cold_start_min_events개 미만)는 후보 생성·랭킹을 건너뛰고 인기·트렌딩 폴백을
ReRanker에 넘긴다 (src/recommendation/reranking/cold_start.py). 이 시간은 reranking_ms에 들어간다.

이력이 있어도 후보 생성기가 후보를 하나도 돌려주지 않으면(예: 조회 이력이 없어 User Tower 입력이
빈 사용자) 같은 폴백을 쓴다. 후보가 있지만 랭킹 결과가 n개보다 적으면 폴백 상품을 랭킹 결과
뒤에 채운다. 두 경우 모두 폴백 상품의 사유는 popular·trending·new_item이다.
폴백 목록은 사용자 피처를 받아, 조회 이력이 있으면 본 카테고리 셀 안 인기 상품을 앞에 둔다.

new_items를 주면 후보(또는 폴백 목록)에 신규 상품을 더한다 (reranking/new_items.py).
Two-Tower가 뽑지 않은 신규 상품도 ReRanker의 신규 상품 노출 보장 대상이 되게 한다.
"""

import time
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Protocol

from src.contracts.features import FeatureStore, OnlineUserFeatures
from src.contracts.pipeline import (
    STRATEGY_FULL_PIPELINE,
    RecommendationResult,
    StageLatency,
    StageTrace,
)
from src.contracts.recommendation import (
    Candidate,
    CandidateGenerator,
    Ranker,
    RankingContext,
    Reason,
    RecommendedItem,
    ReRanker,
    ScoredItem,
    SessionEncoder,
)
from src.recommendation.reranking.cold_start import FallbackItem
from src.recommendation.reranking.new_items import NewItemInjector
from src.serving.catalog import Catalog


class ColdStartSource(Protocol):
    """cold start 판별과 폴백 목록. ColdStartFallback(고정)이나 EventLogView(주기 갱신)."""

    def is_cold(self, features: OnlineUserFeatures) -> bool: ...

    def items(self, features: OnlineUserFeatures | None = None) -> list[FallbackItem]: ...


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _scores_below(lowest: float, m: int) -> list[float]:
    """lowest보다 낮고 내림차순인 점수 m개. 뒤에 붙이는 폴백·신규 상품의 정렬용 점수다.

    API score로 그대로 나가므로, lowest가 양수(DeepFM 확률, 폴백 순위 점수)면 (0, lowest) 안의
    양수로 준다. lowest가 0 이하인 점수 체계(로짓 등)에서만 lowest - 1, lowest - 2, ...를 쓴다.
    """
    if lowest > 0:
        return [lowest * (m - j) / (m + 1) for j in range(m)]
    return [lowest - 1.0 - j for j in range(m)]


class StagedRecommender:
    name = STRATEGY_FULL_PIPELINE

    def __init__(
        self,
        catalog: Catalog,
        feature_store: FeatureStore,
        generator: CandidateGenerator,
        ranker: Ranker,
        reranker: ReRanker,
        session_encoder: SessionEncoder,
        cold_start: ColdStartSource,
        candidate_n: int,
        clock: Callable[[], datetime],
        new_items: NewItemInjector | None = None,
        fallback_reranker: ReRanker | None = None,
    ) -> None:
        """fallback_reranker: cold start·빈 후보 폴백 목록용 ReRanker (없으면 reranker).

        서빙은 노출 벌점을 끈 ReRanker를 넘긴다. 폴백 목록은 사용자마다 거의 같아서, 벌점을
        걸면 그 인기 상품의 노출 수가 쌓여 이력 있는 사용자의 추천까지 밀어낸다
        (decisions.md "노출 벌점 재랭킹").
        """
        self._catalog = catalog
        self._store = feature_store
        self._generator = generator
        self._ranker = ranker
        self._reranker = reranker
        self._fallback_reranker = fallback_reranker or reranker
        self._encoder = session_encoder
        self._cold_start = cold_start
        self._candidate_n = candidate_n
        self._clock = clock
        self._new_items = new_items

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        # as_of는 랭킹 요청 시각(RankingContext.request_time)으로만 쓴다.
        # FeatureStore에는 as_of 이전 이벤트만 있어야 하며, 오프라인·A/B 러너
        # (OfflineRunner.from_events)가 as_of 이전 로그로 저장소를 만들어 지킨다.
        # 그래서 여기서 시점 조회를 따로 하지 않는다
        total_start = time.perf_counter()
        features = self._store.get(user_id)
        session = features.session_state()

        candidates: list[Candidate] = []
        candidate_ms = ranking_ms = 0.0
        cold = self._cold_start.is_cold(features)
        if not cold:
            start = time.perf_counter()
            candidates = self._generator.generate(user_id, self._candidate_n, session)
            candidate_ms = _ms(start)

        if cold or not candidates:
            start = time.perf_counter()
            ranked, reasons = self._fallback(user_id, features)
            items = _retag(self._fallback_reranker.rerank(user_id, ranked, n), reasons)
            reranking_ms = _ms(start)
        else:
            start = time.perf_counter()
            ids = [c.product_id for c in candidates]
            ids += self._inject(user_id, ids)
            context = RankingContext(request_time=as_of or self._clock(), session=session)
            scores = self._ranker.score(user_id, ids, context)
            ranked = [self._scored(pid, s) for pid, s in zip(ids, scores, strict=True)]
            ranking_ms = _ms(start)

            start = time.perf_counter()
            reasons = {}
            if len(ranked) < n:
                # 후보가 모자라면 폴백 상품을 랭킹 결과 뒤에 채운다 (랭킹 순서는 바꾸지 않는다)
                lowest = min(s.score for s in ranked)
                taken = set(ids)
                extra = [
                    f for f in self._cold_start.items(features)
                    if f.product_id in self._catalog and f.product_id not in taken
                ]  # fmt: skip
                below = _scores_below(lowest, len(extra))
                ranked += [self._scored(f.product_id, s) for f, s in zip(extra, below,
                           strict=True)]  # fmt: skip
                reasons = {f.product_id: f.reason for f in extra}
            items = _retag(self._reranker.rerank(user_id, ranked, n), reasons)
            reranking_ms = _ms(start)

        return RecommendationResult(
            user_id=user_id,
            strategy=self.name,
            items=items,
            session=session,
            session_interest=self._encoder.interest(session.recent_clicks),
            latency=StageLatency(
                candidate_ms=candidate_ms,
                ranking_ms=ranking_ms,
                reranking_ms=reranking_ms,
                total_ms=_ms(total_start),
            ),
            trace=StageTrace(candidates=candidates, ranked=ranked) if with_trace else None,
        )

    def _fallback(
        self, user_id: str, features: OnlineUserFeatures
    ) -> tuple[list[ScoredItem], dict[str, Reason]]:
        """인기·트렌딩 폴백 목록과 상품별 사유. 신규 상품은 폴백 목록 뒤에 붙인다."""
        fallback = [f for f in self._cold_start.items(features) if f.product_id in self._catalog]
        ranked = [self._scored(f.product_id, f.score) for f in fallback]
        reasons = {f.product_id: f.reason for f in fallback}
        # 신규 상품은 폴백 목록 뒤에 둔다 (인기 순위를 바꾸지 않고 보장·탐색 대상만 넓힌다)
        lowest = min((f.score for f in fallback), default=1.0)
        fresh = self._inject(user_id, reasons.keys())
        for pid, score in zip(fresh, _scores_below(lowest, len(fresh)), strict=True):
            ranked.append(self._scored(pid, score))
            reasons[pid] = Reason.NEW_ITEM
        return ranked, reasons

    def _inject(self, user_id: str, existing: Iterable[str]) -> list[str]:
        if self._new_items is None:
            return []
        return [pid for pid in self._new_items.pick(user_id, set(existing)) if pid in self._catalog]

    def _scored(self, product_id: str, score: float) -> ScoredItem:
        product = self._catalog.get(product_id)
        return ScoredItem(
            product_id=product_id,
            score=score,
            category_l2=product.category_l2,
            registered_at=product.registered_at,
        )


def _retag(items: list[RecommendedItem], reasons: dict[str, Reason]) -> list[RecommendedItem]:
    """ReRanker가 personalized로 단 자리를 폴백 사유(popular·trending·new_item)로 바꾼다."""
    return [
        i.model_copy(update={"reason": reasons[i.product_id]})
        if i.reason is Reason.PERSONALIZED and i.product_id in reasons
        else i
        for i in items
    ]

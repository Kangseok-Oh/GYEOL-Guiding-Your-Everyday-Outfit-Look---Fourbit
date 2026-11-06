"""3-Stage 추천 전략 (Recommender 계약 구현, 전략 이름 full_pipeline).

FeatureStore → CandidateGenerator → Ranker → ReRanker 순서로 호출하고 Stage별 시간을 잰다.
구성 요소는 계약 타입으로만 받으므로 stub과 실제 모델을 바꿔 끼울 수 있다.

신규 사용자(이력 cold_start_min_events개 미만)는 후보 생성·랭킹을 건너뛰고 인기·트렌딩 폴백을
ReRanker에 넘긴다 (src/recommendation/reranking/cold_start.py). 이 시간은 reranking_ms에 들어간다.
"""

import time
from collections.abc import Callable
from datetime import datetime

from src.contracts.features import FeatureStore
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
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.serving.catalog import Catalog


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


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
        cold_start: ColdStartFallback,
        candidate_n: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._catalog = catalog
        self._store = feature_store
        self._generator = generator
        self._ranker = ranker
        self._reranker = reranker
        self._encoder = session_encoder
        self._cold_start = cold_start
        self._candidate_n = candidate_n
        self._clock = clock

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        # TODO(D): as_of 지정 시 그 시각 이전 피처만 쓰도록 FeatureStore 시점 조회 추가
        total_start = time.perf_counter()
        features = self._store.get(user_id)
        session = features.session_state()

        candidates: list[Candidate] = []
        candidate_ms = ranking_ms = 0.0
        if self._cold_start.is_cold(features):
            start = time.perf_counter()
            fallback = [f for f in self._cold_start.items() if f.product_id in self._catalog]
            ranked = [self._scored(f.product_id, f.score) for f in fallback]
            items = _retag(self._reranker.rerank(user_id, ranked, n),
                           {f.product_id: f.reason for f in fallback})  # fmt: skip
            reranking_ms = _ms(start)
        else:
            start = time.perf_counter()
            candidates = self._generator.generate(user_id, self._candidate_n, session)
            candidate_ms = _ms(start)

            start = time.perf_counter()
            ids = [c.product_id for c in candidates]
            context = RankingContext(request_time=as_of or self._clock(), session=session)
            scores = self._ranker.score(user_id, ids, context)
            ranked = [self._scored(pid, s) for pid, s in zip(ids, scores, strict=True)]
            ranking_ms = _ms(start)

            start = time.perf_counter()
            items = self._reranker.rerank(user_id, ranked, n)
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

    def _scored(self, product_id: str, score: float) -> ScoredItem:
        product = self._catalog.get(product_id)
        return ScoredItem(
            product_id=product_id,
            score=score,
            category_l2=product.category_l2,
            registered_at=product.registered_at,
        )


def _retag(items: list[RecommendedItem], reasons: dict[str, Reason]) -> list[RecommendedItem]:
    """ReRanker가 personalized로 단 자리를 폴백 사유(popular·trending)로 바꾼다."""
    return [
        i.model_copy(update={"reason": reasons[i.product_id]})
        if i.reason is Reason.PERSONALIZED and i.product_id in reasons
        else i
        for i in items
    ]

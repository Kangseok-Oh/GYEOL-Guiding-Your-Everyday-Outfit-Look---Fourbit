"""3-Stage 추천 전략 (Recommender 계약 구현, 전략 이름 full_pipeline).

FeatureStore → CandidateGenerator → Ranker → ReRanker 순서로 호출하고 Stage별 시간을 잰다.
구성 요소는 계약 타입으로만 받으므로 stub과 실제 모델을 바꿔 끼울 수 있다.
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
    CandidateGenerator,
    Ranker,
    RankingContext,
    ReRanker,
    ScoredItem,
    SessionEncoder,
)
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
        candidate_n: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._catalog = catalog
        self._store = feature_store
        self._generator = generator
        self._ranker = ranker
        self._reranker = reranker
        self._encoder = session_encoder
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
        session = self._store.get(user_id).session_state()

        start = time.perf_counter()
        candidates = self._generator.generate(user_id, self._candidate_n, session)
        candidate_ms = _ms(start)

        start = time.perf_counter()
        ids = [c.product_id for c in candidates]
        context = RankingContext(request_time=as_of or self._clock(), session=session)
        scores = self._ranker.score(user_id, ids, context)
        ranked = []
        for pid, score in zip(ids, scores, strict=True):
            product = self._catalog.get(pid)
            ranked.append(
                ScoredItem(
                    product_id=pid,
                    score=score,
                    category_l2=product.category_l2,
                    registered_at=product.registered_at,
                )
            )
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

"""Popularity baseline strategy (contracts.pipeline STRATEGY_POPULAR; 명세 8장 베이스라인).

Replaces Part D's StubPopularRecommender. Popularity itself is NOT re-implemented: the
ranking is Part D's popular_items (src/recommendation/reranking/popularity.py, contract
src/contracts/popularity.py) over [as_of - popular_window_days, as_of) with
recommendation.popularity params - the same definition as Part D's cold-start fallback.

Rules:
- as_of = request as_of (offline runner / A-B) or the injected clock (online).
- Only events strictly before as_of are used (popular_items enforces the window end).
- Products absent from the catalog or registered after as_of are skipped.
- Every user (including cold users) gets the same deterministic list (score desc,
  product_id asc - popular_items' order); reason=popular, is_exploration=False.
- Fewer than n eligible popular items -> fewer results (no other algorithm mixed in).
- No event log at all (missing or empty): ``empty_log_fallback`` is used, mirroring Part D's
  cold-start rule (src/serving/event_view.build_cold_start uses stub_popular_items then).
  Without a fallback the list is empty. Real events always take precedence.
"""

import logging
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime

import pandas as pd

from src.contracts.features import FeatureStore
from src.contracts.pipeline import (
    STRATEGY_POPULAR,
    RecommendationResult,
    StageLatency,
    StageTrace,
)
from src.contracts.popularity import ItemScore, PopularityParams
from src.contracts.recommendation import Candidate, Reason, RecommendedItem
from src.contracts.schemas import Product
from src.recommendation.reranking.popularity import popular_items

logger = logging.getLogger(__name__)


class PopularRecommender:
    name = STRATEGY_POPULAR

    def __init__(
        self,
        events: Callable[[], pd.DataFrame | None],
        now: Callable[[], datetime],
        products: Iterable[Product],
        feature_store: FeatureStore,
        params: PopularityParams,
        empty_log_fallback: Sequence[ItemScore] | None = None,
    ) -> None:
        self._events = events
        self._now = now
        self._registered = {p.product_id: p.registered_at for p in products}
        self._store = feature_store
        self._params = params
        self._empty_log_fallback = list(empty_log_fallback or [])
        self._cache: tuple[tuple[datetime, int], list[tuple[str, float]]] | None = None

    def ranked(self, as_of: datetime) -> list[tuple[str, float]]:
        """All eligible popular items at as_of (cached per as_of and event-log size)."""
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware.")
        events = self._events()
        empty = events is None or events.empty
        key = (as_of, 0 if events is None else len(events))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        if empty:
            if self._empty_log_fallback:
                logger.warning("No event log: popular strategy uses the empty-log fallback order")
            scores = self._empty_log_fallback
        else:
            assert events is not None
            scores = popular_items(events, as_of, len(self._registered), self._params)
        ranked = [
            (s.product_id, s.score)
            for s in scores
            if s.product_id in self._registered and self._registered[s.product_id] <= as_of
        ]
        self._cache = (key, ranked)
        return ranked

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        start = time.perf_counter()
        when = as_of if as_of is not None else self._now()
        top = self.ranked(when)[: max(n, 0)]
        items = [
            RecommendedItem(
                product_id=pid, score=score, reason=Reason.POPULAR, is_exploration=False
            )
            for pid, score in top
        ]
        elapsed = (time.perf_counter() - start) * 1000.0
        trace = (
            StageTrace(candidates=[Candidate(product_id=pid, score=s) for pid, s in top])
            if with_trace
            else None
        )
        return RecommendationResult(
            user_id=user_id,
            strategy=self.name,
            items=items,
            session=self._store.get(user_id).session_state(),
            latency=StageLatency(candidate_ms=elapsed, total_ms=elapsed),
            trace=trace,
        )

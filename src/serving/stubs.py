"""B·C 모델이 준비되기 전 API를 띄우기 위한 가짜 구현 (계약은 src/contracts/ 그대로 따른다).

점수는 입력에서 결정적으로 만든 값이라 같은 요청에는 같은 응답이 나온다. 의미 있는 품질은 없다.
실제 구현이 생기면 src/serving/container.py에서 교체한다.
"""

import hashlib
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.contracts.features import FeatureStore, OnlineUserFeatures
from src.contracts.pipeline import (
    STRATEGY_POPULAR,
    STRATEGY_TWO_TOWER_ONLY,
    RecommendationResult,
    StageLatency,
)
from src.contracts.popularity import ItemScore
from src.contracts.recommendation import (
    Candidate,
    CandidateGenerator,
    RankingContext,
    Reason,
    RecommendedItem,
    SessionState,
)
from src.contracts.schemas import Event, EventType
from src.contracts.search import SearchHit
from src.serving.catalog import Catalog

RECENT_VIEWS_LIMIT = 20


def _unit(*parts: object) -> float:
    """입력에서 결정적으로 만든 [0, 1) 값."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def stub_popular_items(catalog: Catalog) -> list[ItemScore]:
    """이벤트 로그가 없을 때 쓰는 가짜 인기 순위 (모든 상품, 결정적 순서)."""
    ranked = [ItemScore(product_id=p.product_id, score=_unit("popular", p.product_id))
              for p in catalog.all()]  # fmt: skip
    return sorted(ranked, key=lambda s: s.score, reverse=True)


class StubSearchEngine:
    """SearchEngine 가짜 구현. 텍스트는 상품명에 단어가 겹치면 점수를 올린다."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        if text is None and image is None:
            raise ValueError("text와 image 중 하나 이상이 필요하다.")
        image_key = hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None
        tokens = text.split() if text else []
        hits = []
        for p in self._catalog.all():
            scores = []
            if text is not None:
                overlap = sum(t in p.name_ko for t in tokens) / max(len(tokens), 1)
                scores.append(0.5 * overlap + 0.5 * _unit("text", text, p.product_id))
            if image_key is not None:
                scores.append(_unit("image", image_key, p.product_id))
            hits.append(SearchHit(product_id=p.product_id, score=sum(scores) / len(scores)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


class StubCandidateGenerator:
    """CandidateGenerator 가짜 구현. 세션에서 클릭한 중분류와 같은 상품의 점수를 올린다."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        clicked = {self._catalog.get(pid).category_l2 for pid in session.recent_clicks
                   if pid in self._catalog}  # fmt: skip
        out = []
        for p in self._catalog.all():
            score = _unit("cand", user_id, p.product_id) + (
                0.5 if p.category_l2 in clicked else 0.0
            )
            out.append(Candidate(product_id=p.product_id, score=score))
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:n]


class StubRanker:
    """Ranker 가짜 구현. 0~1 사이 CTR처럼 보이는 점수."""

    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        return [_unit("rank", user_id, pid) for pid in product_ids]


class StubSessionEncoder:
    """SessionEncoder 가짜 구현. 관심사는 세션 클릭에서 가장 많이 본 중분류."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog

    def encode(self, clicks: Sequence[str]) -> NDArray[np.float32]:
        return np.array([len(clicks)], dtype=np.float32)

    def interest(self, clicks: Sequence[str]) -> str | None:
        cats = [self._catalog.get(pid).category_l2 for pid in clicks if pid in self._catalog]
        return Counter(cats).most_common(1)[0][0] if cats else None


class StubFeatureUpdater:
    """FeatureUpdater 가짜 구현 (C의 src/features/ 구현이 생기면 교체)."""

    def apply(self, state: OnlineUserFeatures, event: Event) -> OnlineUserFeatures:
        new_session = event.session_id != state.session_id
        is_impression = event.event_type is EventType.IMPRESSION  # 행동 이력에 세지 않는다
        session_clicks = [] if new_session else list(state.session_clicks)
        recent_views = list(state.recent_views)
        if event.event_type is EventType.VIEW and event.product_id is not None:
            session_clicks.append(event.product_id)
            recent_views = (recent_views + [event.product_id])[-RECENT_VIEWS_LIMIT:]
        return state.model_copy(
            update={
                "session_id": event.session_id,
                "session_clicks": session_clicks,
                "session_click_count": len(session_clicks),
                "recent_views": recent_views,
                "n_events_total": state.n_events_total + int(not is_impression),
                "updated_at": event.timestamp,
            }
        )


class _BaselineStub:
    """베이스라인 전략 자리표시 (C가 실제 구현으로 교체). 세션 정보는 응답에만 싣는다."""

    name: str

    def __init__(self, feature_store: FeatureStore) -> None:
        self._store = feature_store

    def _ranked(self, user_id: str) -> list[tuple[str, float]]:
        raise NotImplementedError

    def _reason(self) -> Reason:
        raise NotImplementedError

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        start = time.perf_counter()
        session = self._store.get(user_id).session_state()
        top = self._ranked(user_id)[:n]
        items = [
            RecommendedItem(product_id=pid, score=s, reason=self._reason(), is_exploration=False)
            for pid, s in top
        ]
        elapsed = (time.perf_counter() - start) * 1000.0
        return RecommendationResult(
            user_id=user_id,
            strategy=self.name,
            items=items,
            session=session,
            latency=StageLatency(candidate_ms=elapsed, total_ms=elapsed),
        )


class StubPopularRecommender(_BaselineStub):
    """인기도 베이스라인 자리표시. 모든 사용자에게 같은 순서."""

    name = STRATEGY_POPULAR

    def __init__(self, catalog: Catalog, feature_store: FeatureStore) -> None:
        super().__init__(feature_store)
        self._popular = [(s.product_id, s.score) for s in stub_popular_items(catalog)]

    def _ranked(self, user_id: str) -> list[tuple[str, float]]:
        return self._popular

    def _reason(self) -> Reason:
        return Reason.POPULAR


class StubTwoTowerOnlyRecommender(_BaselineStub):
    """Two-Tower 단독 베이스라인 자리표시. 후보 생성 결과를 랭킹·재랭킹 없이 그대로 쓴다."""

    name = STRATEGY_TWO_TOWER_ONLY

    def __init__(
        self, generator: CandidateGenerator, feature_store: FeatureStore, candidate_n: int
    ) -> None:
        super().__init__(feature_store)
        self._generator = generator
        self._candidate_n = candidate_n

    def _ranked(self, user_id: str) -> list[tuple[str, float]]:
        session = self._store.get(user_id).session_state()
        return [
            (c.product_id, c.score)
            for c in self._generator.generate(user_id, self._candidate_n, session)
        ]

    def _reason(self) -> Reason:
        return Reason.PERSONALIZED

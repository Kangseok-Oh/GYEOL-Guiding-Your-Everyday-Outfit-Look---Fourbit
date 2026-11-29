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
from src.serving.recommender import ColdStartSource, _scores_below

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

    def _ranked(self, features: OnlineUserFeatures) -> list[tuple[str, float, Reason]]:
        raise NotImplementedError

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        start = time.perf_counter()
        features = self._store.get(user_id)
        top = self._ranked(features)[:n]
        items = [
            RecommendedItem(product_id=pid, score=s, reason=reason, is_exploration=False)
            for pid, s, reason in top
        ]
        elapsed = (time.perf_counter() - start) * 1000.0
        return RecommendationResult(
            user_id=user_id,
            strategy=self.name,
            items=items,
            session=features.session_state(),
            latency=StageLatency(candidate_ms=elapsed, total_ms=elapsed),
        )


class StubTwoTowerOnlyRecommender(_BaselineStub):
    """Two-Tower 단독 베이스라인 자리표시. 후보 생성 결과를 랭킹·재랭킹 없이 그대로 쓴다.

    full_pipeline과 같은 기준(cold_start.is_cold)으로 신규 사용자는 후보 생성을 건너뛰고, 같은
    인기·트렌딩 폴백 목록(cold_start.items)을 재랭킹 없이 준다. 후보가 없거나 모자란 사용자도
    폴백을 뒤에 채운다. 빈 목록을 주면 A/B가 모델 차이가 아니라 목록 유무를 재게 된다
    (decisions.md "two_tower_only 폴백").
    """

    name = STRATEGY_TWO_TOWER_ONLY

    def __init__(
        self,
        generator: CandidateGenerator,
        feature_store: FeatureStore,
        candidate_n: int,
        cold_start: ColdStartSource,
        catalog: Catalog,
    ) -> None:
        super().__init__(feature_store)
        self._generator = generator
        self._candidate_n = candidate_n
        self._cold_start = cold_start
        self._catalog = catalog

    def _ranked(self, features: OnlineUserFeatures) -> list[tuple[str, float, Reason]]:
        ranked: list[tuple[str, float, Reason]] = []
        if not self._cold_start.is_cold(features):
            ranked = [
                (c.product_id, c.score, Reason.PERSONALIZED)
                for c in self._generator.generate(
                    features.user_id, self._candidate_n, features.session_state()
                )
            ]
        if len(ranked) >= self._candidate_n:
            return ranked
        taken = {pid for pid, _, _ in ranked}
        extra = [
            f for f in self._cold_start.items(features)
            if f.product_id in self._catalog and f.product_id not in taken
        ]  # fmt: skip
        if ranked:
            # 후보 뒤에 붙이므로 점수가 후보보다 낮아야 정렬이 유지된다
            scores = _scores_below(min(s for _, s, _ in ranked), len(extra))
        else:
            scores = [f.score for f in extra]
        return ranked + [(f.product_id, s, f.reason) for f, s in zip(extra, scores, strict=True)]

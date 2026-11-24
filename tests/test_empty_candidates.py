"""이력은 있지만 후보가 없거나 모자란 사용자의 폴백 (src/serving/recommender.py)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.common.config import get_config
from src.contracts.popularity import ItemScore
from src.contracts.recommendation import Candidate, Reason, SessionState
from src.contracts.schemas import Event
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.recommendation.reranking.mab import MabExplorer
from src.recommendation.reranking.simple import SimpleReRanker
from src.serving.catalog import Catalog, sample_products
from src.serving.recommender import StagedRecommender, _scores_below
from src.serving.stubs import StubFeatureUpdater, StubRanker, StubSessionEncoder

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 20, 12, tzinfo=KST)
FALLBACK_REASONS = {Reason.POPULAR, Reason.TRENDING, Reason.NEW_ITEM, Reason.MAB_EXPLORATION}


class _FixedGenerator:
    """정해진 상품만 후보로 돌려준다 (빈 목록이면 조회 이력이 없는 사용자의 Two-Tower)."""

    def __init__(self, ids: list[str]) -> None:
        self._ids = ids

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return [Candidate(product_id=pid, score=1.0 - i / 100) for i, pid in
                enumerate(self._ids[:n])]  # fmt: skip


def _recommender(
    candidate_ids_from: int, candidate_count: int
) -> tuple[StagedRecommender, list[str]]:
    config = get_config()
    catalog = Catalog(sample_products(60))
    ids = [p.product_id for p in catalog.all()]
    clock = lambda: NOW  # noqa: E731
    rec = StagedRecommender(
        catalog=catalog,
        feature_store=InMemoryFeatureStore(StubFeatureUpdater()),
        generator=_FixedGenerator(ids[candidate_ids_from : candidate_ids_from + candidate_count]),
        ranker=StubRanker(),
        reranker=SimpleReRanker.from_config(config, MabExplorer.from_config(config), clock),
        session_encoder=StubSessionEncoder(catalog),
        cold_start=ColdStartFallback(
            popular=[ItemScore(product_id=pid, score=100.0 - i) for i, pid in enumerate(ids[:30])],
            trending=[],
            min_events=5,
            limit=300,
        ),
        candidate_n=300,
        clock=clock,
    )
    rec._store.ingest([  # 이력 5개로 cold start 기준을 넘긴다
        Event(event_id=f"E{i}", user_id="U1", session_id="S1", event_type="search",
              query="니트", timestamp=NOW - timedelta(minutes=10 - i))
        for i in range(5)
    ])  # fmt: skip
    return rec, ids


def test_warm_user_without_candidates_gets_fallback() -> None:
    rec, _ = _recommender(candidate_ids_from=0, candidate_count=0)
    result = rec.recommend("U1", 10, with_trace=True)

    assert len(result.items) == 10
    assert {i.reason for i in result.items} <= FALLBACK_REASONS
    assert any(i.reason is Reason.POPULAR for i in result.items)
    assert result.latency.ranking_ms == 0.0
    assert result.trace is not None and result.trace.candidates == []


def test_short_candidate_list_is_filled_with_fallback() -> None:
    rec, ids = _recommender(candidate_ids_from=40, candidate_count=3)
    result = rec.recommend("U1", 10)

    returned = [i.product_id for i in result.items]
    assert len(returned) == 10 and len(set(returned)) == 10
    assert set(ids[40:43]) <= set(returned)  # 후보는 모두 남는다
    filled = [i for i in result.items if i.product_id not in ids[40:43]]
    assert {i.reason for i in filled} <= FALLBACK_REASONS
    assert result.latency.ranking_ms > 0.0


def test_filled_fallback_scores_stay_positive_and_below_ranked() -> None:
    rec, ids = _recommender(candidate_ids_from=40, candidate_count=3)
    result = rec.recommend("U1", 10, with_trace=True)

    assert result.trace is not None
    ranked = {s.product_id: s.score for s in result.trace.ranked}
    lowest = min(ranked[pid] for pid in ids[40:43])
    filled = [s for s in result.trace.ranked if s.product_id not in ids[40:43]]
    assert filled and all(0.0 < s.score < lowest for s in filled)
    assert [s.score for s in filled] == sorted((s.score for s in filled), reverse=True)
    assert all(i.score > 0.0 for i in result.items)  # API score에 음수가 나가지 않는다


def test_scores_below() -> None:
    assert _scores_below(0.5, 0) == []
    below = _scores_below(0.5, 3)
    assert below == sorted(below, reverse=True) and all(0.0 < s < 0.5 for s in below)
    # 0 이하 점수 체계에서는 lowest보다 1씩 낮게 (순서만 보장)
    assert _scores_below(-0.2, 2) == [-1.2, -2.2]

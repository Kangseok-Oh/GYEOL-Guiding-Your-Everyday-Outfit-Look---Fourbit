"""two_tower_only 베이스라인의 cold start·빈 후보 폴백 (src/serving/stubs.py)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.contracts.popularity import ItemScore
from src.contracts.recommendation import Candidate, Reason, SessionState
from src.contracts.schemas import Event
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.serving.catalog import Catalog, sample_products
from src.serving.stubs import StubFeatureUpdater, StubTwoTowerOnlyRecommender

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 20, 12, tzinfo=KST)
FALLBACK_REASONS = {Reason.POPULAR, Reason.TRENDING}


class _FixedGenerator:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids
        self.calls = 0

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        self.calls += 1
        return [Candidate(product_id=pid, score=1.0 - i / 100) for i, pid in
                enumerate(self._ids[:n])]  # fmt: skip


def _recommender(
    candidates: slice, candidate_n: int = 300
) -> tuple[StubTwoTowerOnlyRecommender, _FixedGenerator, list[str]]:
    catalog = Catalog(sample_products(60))
    ids = [p.product_id for p in catalog.all()]
    generator = _FixedGenerator(ids[candidates])
    rec = StubTwoTowerOnlyRecommender(
        generator=generator,
        feature_store=InMemoryFeatureStore(StubFeatureUpdater()),
        candidate_n=candidate_n,
        cold_start=ColdStartFallback(
            popular=[ItemScore(product_id=pid, score=100.0 - i) for i, pid in enumerate(ids[:30])],
            trending=[],
            min_events=5,
            limit=300,
        ),
        catalog=catalog,
    )
    return rec, generator, ids


def _make_warm(rec: StubTwoTowerOnlyRecommender, user_id: str) -> None:
    rec._store.ingest([  # 이력 5개로 cold start 기준을 넘긴다
        Event(event_id=f"E{i}", user_id=user_id, session_id="S1", event_type="search",
              query="니트", timestamp=NOW - timedelta(minutes=10 - i))
        for i in range(5)
    ])  # fmt: skip


def test_cold_user_gets_fallback_without_two_tower() -> None:
    rec, generator, ids = _recommender(slice(40, 60))
    result = rec.recommend("U_NEW", 10)

    assert [i.product_id for i in result.items] == ids[:10]
    assert {i.reason for i in result.items} <= FALLBACK_REASONS
    assert generator.calls == 0


def test_warm_user_without_candidates_gets_fallback() -> None:
    rec, _, ids = _recommender(slice(0, 0))
    _make_warm(rec, "U1")
    result = rec.recommend("U1", 10)

    assert [i.product_id for i in result.items] == ids[:10]
    assert {i.reason for i in result.items} <= FALLBACK_REASONS


def test_short_candidate_list_keeps_candidates_first() -> None:
    rec, _, ids = _recommender(slice(40, 43))
    _make_warm(rec, "U1")
    result = rec.recommend("U1", 10)

    returned = [i.product_id for i in result.items]
    assert returned[:3] == ids[40:43]
    assert all(i.reason is Reason.PERSONALIZED for i in result.items[:3])
    assert returned[3:] == ids[:7]
    assert {i.reason for i in result.items[3:]} <= FALLBACK_REASONS
    scores = [i.score for i in result.items]
    assert scores == sorted(scores, reverse=True)
    assert len(set(returned)) == len(returned)


def test_full_candidate_list_is_unchanged() -> None:
    rec, _, ids = _recommender(slice(0, 20), candidate_n=20)
    _make_warm(rec, "U1")
    result = rec.recommend("U1", 10)

    assert [i.product_id for i in result.items] == ids[:10]
    assert all(i.reason is Reason.PERSONALIZED for i in result.items)

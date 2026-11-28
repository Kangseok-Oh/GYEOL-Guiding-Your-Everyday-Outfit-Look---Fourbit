"""노출 벌점 재랭킹 (src/recommendation/reranking/exposure.py, simple.py, serving 연결)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.common.config import get_config
from src.common.seed import make_rng
from src.contracts.popularity import ItemScore
from src.contracts.recommendation import Candidate, ScoredItem, SessionState
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.recommendation.reranking.exposure import ExposureCounter, ExposurePenalty
from src.recommendation.reranking.mab import EpsilonGreedy, MabExplorer
from src.recommendation.reranking.simple import SimpleReRanker
from src.serving.catalog import Catalog, sample_products
from src.serving.recommender import StagedRecommender
from src.serving.stubs import StubFeatureUpdater, StubRanker, StubSessionEncoder

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 1, tzinfo=KST)
OLD = NOW - timedelta(days=30)


def test_counter_decays_by_requests() -> None:
    counter = ExposureCounter(half_life_requests=2)
    counter.record(["P1"])
    assert counter.counts(["P1", "P2"]) == [1.0, 0.0]
    counter.record(["P2"])
    counter.record(["P2"])  # 요청 2번 지남 → P1은 절반
    assert counter.counts(["P1"])[0] == pytest.approx(0.5)


def test_counter_without_decay_and_duplicates_count_once() -> None:
    counter = ExposureCounter(half_life_requests=0)
    counter.record(["P1", "P1", "P2"])
    for _ in range(10):
        counter.record(["P3"])
    assert counter.counts(["P1", "P2", "P3"]) == [1.0, 1.0, 10.0]


def test_negative_settings_raise() -> None:
    with pytest.raises(ValueError):
        ExposureCounter(-1)
    with pytest.raises(ValueError):
        ExposurePenalty(-0.1, ExposureCounter(0))


def test_zero_weight_keeps_order_and_records_nothing() -> None:
    counter = ExposureCounter(0)
    penalty = ExposurePenalty(0.0, counter)
    penalty.record(["P1"])
    assert counter.counts(["P1"]) == [0.0]
    assert penalty.order(["P1", "P2", "P3"]) == [0, 1, 2]


def test_often_shown_item_moves_down() -> None:
    counter = ExposureCounter(0)
    penalty = ExposurePenalty(1.0, counter)
    for _ in range(20):
        counter.record(["P1"])
    # 키: P1 log1(1)+log(21)≈3.04, P2 log(2)≈0.69, P3 log(3)≈1.10 → P2, P3, P1
    assert penalty.order(["P1", "P2", "P3"]) == [1, 2, 0]


def test_config_values_are_read() -> None:
    config = get_config()
    rr = config["recommendation"]["reranking"]
    penalty = ExposurePenalty.from_config(config)
    assert penalty.weight == float(rr["exposure_weight"])


def _reranker(weight: float) -> SimpleReRanker:
    return SimpleReRanker(
        max_same_category_streak=2,
        exploration_slots=1,
        new_item_days=7,
        explorer=MabExplorer(EpsilonGreedy(0.0), make_rng("mab")),
        clock=lambda: NOW,
        exposure=ExposurePenalty(weight, ExposureCounter(0)),
    )


def _items(n: int = 40) -> list[ScoredItem]:
    return [
        ScoredItem(product_id=f"P{i}", score=1.0 - i / 100, category_l2=f"c{i % 5}",
                   registered_at=OLD)
        for i in range(n)
    ]  # fmt: skip


def test_repeated_requests_spread_recommendations() -> None:
    """같은 후보를 여러 번 넣으면 벌점이 있을 때 더 많은 상품이 나간다."""
    shown: dict[float, set[str]] = {}
    for weight in (0.0, 1.2):
        reranker = _reranker(weight)
        seen: set[str] = set()
        for u in range(20):
            seen |= {r.product_id for r in reranker.rerank(f"U{u}", _items(), 10)}
        shown[weight] = seen
    assert len(shown[1.2]) > len(shown[0.0])


def test_response_score_is_ranking_score() -> None:
    reranker = _reranker(1.2)
    for u in range(5):
        recs = reranker.rerank(f"U{u}", _items(), 10)
    scores = {s.product_id: s.score for s in _items()}
    assert all(r.score == scores[r.product_id] for r in recs)


def test_without_exposure_ignores_counts() -> None:
    reranker = _reranker(1.2)
    plain = reranker.without_exposure()
    first = [r.product_id for r in plain.rerank("U0", _items(), 10)]
    for u in range(10):
        reranker.rerank(f"U{u}", _items(), 10)  # 벌점 쪽 노출만 쌓인다
    again = [r.product_id for r in plain.rerank("U0", _items(), 10)]
    # 마지막 칸은 MAB 탐색이라 공유한 MAB 난수에 따라 달라질 수 있어 빼고 비교한다
    assert first[:-1] == again[:-1]


class _EmptyGenerator:
    """후보가 없는 Two-Tower (cold 사용자)."""

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return []


def test_cold_fallback_uses_reranker_without_penalty() -> None:
    """cold 사용자의 폴백 목록은 벌점 없는 ReRanker로 가고 노출 수도 쌓지 않는다."""
    config = get_config()
    catalog = Catalog(sample_products(60))
    ids = [p.product_id for p in catalog.all()]
    counter = ExposureCounter(0)
    explorer = MabExplorer.from_config(config)
    reranker = SimpleReRanker(
        max_same_category_streak=2, exploration_slots=1, new_item_days=7, explorer=explorer,
        clock=lambda: NOW, exposure=ExposurePenalty(1.2, counter),
    )  # fmt: skip
    rec = StagedRecommender(
        catalog=catalog,
        feature_store=InMemoryFeatureStore(StubFeatureUpdater()),
        generator=_EmptyGenerator(),
        ranker=StubRanker(),
        reranker=reranker,
        session_encoder=StubSessionEncoder(catalog),
        cold_start=ColdStartFallback(
            popular=[ItemScore(product_id=pid, score=100.0 - i) for i, pid in enumerate(ids[:30])],
            trending=[],
            min_events=5,
            limit=300,
        ),
        candidate_n=300,
        clock=lambda: NOW,
        fallback_reranker=reranker.without_exposure(),
    )
    result = rec.recommend("U_new", 10)  # 이력 0개 → cold
    assert result.items
    assert counter.counts([i.product_id for i in result.items]) == [0.0] * len(result.items)

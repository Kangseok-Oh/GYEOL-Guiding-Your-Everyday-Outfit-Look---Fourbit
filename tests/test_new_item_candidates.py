from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.common.config import get_config
from src.contracts.popularity import ItemScore
from src.contracts.recommendation import Candidate, Reason, SessionState
from src.contracts.schemas import Event, Product
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.recommendation.reranking.mab import MabExplorer
from src.recommendation.reranking.new_items import NewItemInjector
from src.recommendation.reranking.simple import SimpleReRanker
from src.serving.catalog import Catalog, sample_products
from src.serving.recommender import StagedRecommender
from src.serving.stubs import StubFeatureUpdater, StubRanker, StubSessionEncoder

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 20, 12, tzinfo=KST)


def _products(ages_days: list[float]) -> list[Product]:
    base = sample_products(len(ages_days))
    return [
        p.model_copy(update={"registered_at": NOW - timedelta(days=age)})
        for p, age in zip(base, ages_days, strict=True)
    ]


def test_injector_picks_items_inside_window_only() -> None:
    # 0.5일·6일 전은 신규, 8일 전은 아님, -1일(기준 시각 뒤 등록)은 아직 없는 상품
    products = _products([0.5, 6, 8, -1])
    injector = NewItemInjector(products, new_item_days=7, n=10, clock=lambda: NOW)
    ids = [p.product_id for p in products]
    assert injector.pick("U1", exclude=set()) == [ids[1], ids[0]]  # 등록 순
    assert injector.pick("U1", exclude={ids[0]}) == [ids[1]]
    assert NewItemInjector(products, 7, 0, lambda: NOW).pick("U1", set()) == []


def test_injector_samples_per_user_when_too_many_new_items() -> None:
    products = _products([i * 0.1 for i in range(50)])  # 모두 5일 이내
    injector = NewItemInjector(products, new_item_days=7, n=5, clock=lambda: NOW)
    first = injector.pick("U1", set())
    assert len(first) == 5 and len(set(first)) == 5
    assert injector.pick("U1", set()) == first  # 같은 사용자는 같은 결과 (시드 고정)
    others = {tuple(injector.pick(f"U{i}", set())) for i in range(2, 12)}
    assert len(others) > 1  # 사용자마다 다른 신규 상품이 주입된다


class _OldOnlyGenerator:
    """신규 상품을 후보로 뽑지 않는 Two-Tower를 흉내 낸다."""

    def __init__(self, ids: list[str]) -> None:
        self._ids = ids

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return [Candidate(product_id=pid, score=1.0 - i / 1000) for i, pid in
                enumerate(self._ids[:n])]  # fmt: skip


def _recommender(products: list[Product], injector_n: int) -> StagedRecommender:
    config = get_config()
    catalog = Catalog(products)
    old = [p.product_id for p in products if p.registered_at < NOW - timedelta(days=7)]
    store = InMemoryFeatureStore(StubFeatureUpdater())
    clock = lambda: NOW  # noqa: E731
    return StagedRecommender(
        catalog=catalog,
        feature_store=store,
        generator=_OldOnlyGenerator(old),
        ranker=StubRanker(),
        reranker=SimpleReRanker.from_config(config, MabExplorer.from_config(config), clock),
        session_encoder=StubSessionEncoder(catalog),
        cold_start=ColdStartFallback(
            popular=[ItemScore(product_id=pid, score=100.0 - i) for i, pid in enumerate(old)],
            trending=[],
            min_events=5,
            limit=300,
        ),  # fmt: skip
        candidate_n=300,
        clock=clock,
        new_items=NewItemInjector(products, 7, injector_n, clock),
    )


def _warm_up(rec: StagedRecommender, user_id: str, product_id: str) -> None:
    rec._store.ingest([  # 이력 5개로 cold start 기준을 넘긴다
        Event(event_id=f"E{i}", user_id=user_id, session_id="S1", event_type="view",
              product_id=product_id, timestamp=NOW - timedelta(minutes=10 - i))
        for i in range(5)
    ])  # fmt: skip


def test_new_item_reaches_results_even_if_two_tower_skips_it() -> None:
    products = _products([30 + i for i in range(40)] + [1, 2])  # 신규 상품 2개
    new_ids = {p.product_id for p in products[-2:]}

    without = _recommender(products, injector_n=0)
    _warm_up(without, "U1", products[0].product_id)
    assert not new_ids & {i.product_id for i in without.recommend("U1", 10).items}

    rec = _recommender(products, injector_n=20)
    _warm_up(rec, "U1", products[0].product_id)
    result = rec.recommend("U1", 10, with_trace=True)
    # 랭킹 점수가 높으면 personalized 자리에, 아니면 신규 상품 보장 자리(new_item)에 들어간다
    assert new_ids & {i.product_id for i in result.items}
    # Two-Tower 후보 목록(Recall@300 평가 대상)에는 주입한 상품이 없다
    assert result.trace is not None
    assert not new_ids & {c.product_id for c in result.trace.candidates}


def test_cold_user_also_gets_new_item() -> None:
    products = _products([30 + i for i in range(40)] + [1])
    rec = _recommender(products, injector_n=20)
    items = rec.recommend("U9", 10).items
    assert any(i.product_id == products[-1].product_id for i in items)
    # 신규 상품은 폴백 목록 뒤 정렬용 점수지만 API score로 나가므로 음수가 아니다
    assert all(i.score > 0.0 for i in items)
    assert {i.reason for i in items} <= {
        Reason.POPULAR,
        Reason.TRENDING,
        Reason.NEW_ITEM,
        Reason.MAB_EXPLORATION,
    }

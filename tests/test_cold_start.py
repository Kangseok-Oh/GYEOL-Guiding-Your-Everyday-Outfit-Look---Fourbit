import copy
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.common.config import get_config
from src.contracts.features import OnlineUserFeatures
from src.contracts.popularity import ItemScore
from src.contracts.recommendation import Reason
from src.contracts.schemas import Event
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.serving.catalog import load_catalog
from src.serving.container import build_services
from src.serving.event_view import EventLogView, log_clock

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 3, 12, tzinfo=KST)
FALLBACK_REASONS = {Reason.POPULAR, Reason.TRENDING, Reason.NEW_ITEM, Reason.MAB_EXPLORATION}


def _scores(*ids: str) -> list[ItemScore]:
    return [ItemScore(product_id=pid, score=10.0 - i) for i, pid in enumerate(ids)]


def test_interleaves_popular_and_trending_without_duplicates() -> None:
    fallback = ColdStartFallback(
        popular=_scores("P1", "P2", "P3"), trending=_scores("P2", "P9"), min_events=5, limit=10
    )
    items = fallback.items()
    assert [(i.product_id, i.reason) for i in items] == [
        ("P1", Reason.POPULAR),
        ("P2", Reason.TRENDING),
        ("P9", Reason.TRENDING),
        ("P3", Reason.POPULAR),
    ]
    assert [i.score for i in items] == sorted((i.score for i in items), reverse=True)
    assert items[0].score == 1.0


def test_limit_caps_fallback_size() -> None:
    fallback = ColdStartFallback(
        popular=_scores("P1", "P2", "P3"), trending=_scores("P7", "P8"), min_events=5, limit=3
    )
    assert [i.product_id for i in fallback.items()] == ["P1", "P7", "P2"]


def test_cold_threshold_is_strictly_less_than_min_events() -> None:
    fallback = ColdStartFallback(popular=[], trending=[], min_events=5, limit=10)
    assert fallback.is_cold(OnlineUserFeatures(user_id="U1", n_events_total=4))
    assert not fallback.is_cold(OnlineUserFeatures(user_id="U1", n_events_total=5))


def _view(i: int, user_id: str, product_id: str) -> Event:
    return Event(
        event_id=f"E{i}",
        user_id=user_id,
        session_id="S1",
        event_type="view",
        product_id=product_id,
        timestamp=NOW + timedelta(minutes=i),
    )


def test_new_user_gets_fallback_through_reranking_rules() -> None:
    services = build_services(get_config(), clock=lambda: NOW)
    result = services.recommender.recommend("U1", 10)

    assert len(result.items) == 10
    assert {i.reason for i in result.items} <= FALLBACK_REASONS
    assert any(i.reason is Reason.POPULAR for i in result.items)
    assert any(i.is_exploration for i in result.items)
    assert result.latency.candidate_ms == 0.0
    assert result.latency.ranking_ms == 0.0
    cats = [services.catalog.get(i.product_id).category_l2 for i in result.items]
    assert not any(a == b == c for a, b, c in zip(cats, cats[1:], cats[2:], strict=False))


def test_user_with_enough_history_uses_full_pipeline() -> None:
    services = build_services(get_config(), clock=lambda: NOW)
    pid = services.catalog.all()[0].product_id
    services.feature_store.ingest([_view(i, "U2", pid) for i in range(5)])

    result = services.recommender.recommend("U2", 10)
    assert any(i.reason is Reason.PERSONALIZED for i in result.items)
    assert not any(i.reason in {Reason.POPULAR, Reason.TRENDING} for i in result.items)
    assert result.latency.candidate_ms > 0.0


def test_event_log_view_reads_event_log_ending_in_the_past(tmp_path: Path) -> None:
    config = copy.deepcopy(get_config())
    catalog = load_catalog(config)
    hot, warm = (p.product_id for p in catalog.all()[:2])
    log_end = NOW - timedelta(days=30)  # 로그가 한참 전에 끝나도 인기 구간이 비지 않아야 한다
    events = pd.DataFrame(
        {
            "event_type": ["purchase", "view", "view"],
            "product_id": [hot, warm, warm],
            "timestamp": [log_end, log_end - timedelta(hours=1), log_end - timedelta(days=3)],
        }
    )
    path = tmp_path / "events.parquet"
    events.to_parquet(path)
    config["paths"]["events"] = str(path)

    items = EventLogView.from_config(config, catalog, clock=lambda: NOW).items()
    assert [i.product_id for i in items[:2]] == [hot, warm]
    assert items[0].reason is Reason.POPULAR


def test_log_clock_stops_at_log_end() -> None:
    events = pd.DataFrame({"timestamp": [NOW - timedelta(days=30)]})
    assert log_clock(lambda: NOW, events)() == NOW - timedelta(days=30, microseconds=-1)
    assert log_clock(lambda: NOW - timedelta(days=40), events)() == NOW - timedelta(days=40)
    assert log_clock(lambda: NOW, None)() == NOW
    assert log_clock(lambda: NOW, events.iloc[0:0])() == NOW


def test_reranker_new_item_clock_uses_log_end() -> None:
    """로그가 과거에 끝나면 재랭킹의 신규 상품 기준 시각도 로그 끝이다 (cold start와 같음)."""
    log_end = NOW - timedelta(days=30)
    events = pd.DataFrame({"event_type": ["view"], "product_id": ["P000001"],
                           "timestamp": [log_end]})  # fmt: skip
    services = build_services(get_config(), clock=lambda: NOW, events=events)
    staged = services.get_recommender("full_pipeline")
    reranker_now = staged._reranker._clock()  # type: ignore[attr-defined]
    assert reranker_now == log_end + timedelta(microseconds=1)


def test_trending_every_puts_one_trending_after_every_n_popular() -> None:
    fallback = ColdStartFallback(
        popular=_scores("P1", "P2", "P3", "P4"), trending=_scores("P91", "P92", "P93"),
        min_events=5, limit=10, trending_every=2,
    )  # fmt: skip
    assert [(i.product_id, i.reason) for i in fallback.items()] == [
        ("P1", Reason.POPULAR),
        ("P2", Reason.POPULAR),
        ("P91", Reason.TRENDING),
        ("P3", Reason.POPULAR),
        ("P4", Reason.POPULAR),
        ("P92", Reason.TRENDING),
        ("P93", Reason.TRENDING),
    ]


def _cell_fallback() -> ColdStartFallback:
    return ColdStartFallback(
        popular=_scores("P1", "P2"),
        trending=[],
        min_events=5,
        limit=6,
        cell_popular={("여성", "니트"): ["P11", "P12", "P13"], ("남성", "니트"): ["P21", "P22"]},
        cell_of={"P19": ("여성", "니트"), "P29": ("남성", "니트"), "P1": ("공용", "모자")},
    )


def test_viewed_cells_come_first_in_proportion_to_view_counts() -> None:
    views = ["P19", "P29", "P19"]
    features = OnlineUserFeatures(user_id="U1", recent_views=views, n_events_total=3)
    items = _cell_fallback().items(features)
    # 순서 키 (r + 1) / 본 횟수: P11 0.5, P12 1.0, P21 1.0, P13 1.5, P22 2.0
    # 그 뒤에 전체 인기를 붙이고 6개에서 자른다
    assert [i.product_id for i in items] == ["P11", "P12", "P21", "P13", "P22", "P1"]
    assert {i.reason for i in items} == {Reason.POPULAR}
    assert [i.score for i in items] == sorted((i.score for i in items), reverse=True)


def test_users_without_views_get_the_shared_list() -> None:
    fallback = _cell_fallback()
    no_views = OnlineUserFeatures(user_id="U1", n_events_total=2)
    assert fallback.items(no_views) == fallback.items() == fallback.items(None)
    assert [i.product_id for i in fallback.items()] == ["P1", "P2"]


def test_from_events_builds_cell_popularity_from_catalog() -> None:
    config = get_config()
    catalog = load_catalog(config)
    target = catalog.all()[0]
    cell = (target.category_l1, target.category_l3)
    same = [p for p in catalog.all() if (p.category_l1, p.category_l3) == cell]
    other = next(p for p in catalog.all() if p.category_l3 != target.category_l3)
    rows = [(same[-1].product_id, "purchase"), (other.product_id, "purchase"),
            (other.product_id, "purchase")]  # fmt: skip
    events = pd.DataFrame({"product_id": [r[0] for r in rows], "event_type": [r[1] for r in rows],
                           "timestamp": [NOW - timedelta(days=1)] * len(rows)})  # fmt: skip
    fallback = ColdStartFallback.from_events(events, NOW, config, catalog.all())

    viewer = OnlineUserFeatures(user_id="U1", recent_views=[target.product_id], n_events_total=1)
    assert fallback.items(viewer)[0].product_id == same[-1].product_id  # 본 셀 안 인기가 먼저
    assert fallback.items()[0].product_id == other.product_id  # 전체 인기 1위


def test_cold_user_with_views_gets_viewed_cell_popular_first() -> None:
    config = get_config()
    catalog = load_catalog(config)
    target = catalog.all()[0]
    cell = (target.category_l1, target.category_l3)
    same = [
        p
        for p in catalog.all()
        if (p.category_l1, p.category_l3) == cell and p.product_id != target.product_id
    ]
    hot = catalog.all()[-1].product_id  # 전체 인기 1위 (다른 셀)
    events = pd.DataFrame({"product_id": [same[0].product_id] * 2 + [hot] * 9,
                           "event_type": ["purchase"] * 11,
                           "timestamp": [NOW - timedelta(days=1)] * 11})  # fmt: skip
    services = build_services(config, clock=lambda: NOW, events=events)
    services.feature_store.ingest([_view(0, "U3", target.product_id)])

    result = services.recommender.recommend("U3", 10, with_trace=True)
    assert result.trace is not None
    assert result.trace.ranked[0].product_id == same[0].product_id

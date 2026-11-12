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

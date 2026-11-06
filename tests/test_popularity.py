from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import get_config
from src.contracts.popularity import PopularityParams
from src.contracts.schemas import EventType
from src.recommendation.reranking.popularity import popular_items, trending_items

KST = ZoneInfo("Asia/Seoul")
AS_OF = datetime(2026, 11, 10, tzinfo=KST)

PARAMS = PopularityParams(
    event_weights={EventType.VIEW: 1.0, EventType.CART: 3.0, EventType.PURCHASE: 5.0},
    popular_window_days=7,
    trending_recent_days=1,
    trending_baseline_days=7,
    trending_min_score=2.0,
)


def _events(rows: list[tuple[str, str | None, float]]) -> pd.DataFrame:
    """(event_type, product_id, as_of 기준 며칠 전) 목록으로 이벤트 DataFrame을 만든다."""
    return pd.DataFrame(
        {
            "event_type": [r[0] for r in rows],
            "product_id": [r[1] for r in rows],
            "timestamp": [AS_OF - timedelta(days=r[2]) for r in rows],
        }
    )


def test_popular_uses_weights_and_window() -> None:
    events = _events(
        [
            ("view", "P1", 1),
            ("view", "P1", 2),  # P1 = 2
            ("purchase", "P2", 3),  # P2 = 5
            ("cart", "P3", 1),  # P3 = 3
            ("purchase", "P4", 8),  # 7일 창 밖 → 제외
            ("impression", "P5", 1),  # 가중치 없음 → 제외
            ("search", None, 1),  # product_id 없음 → 제외
        ]
    )
    result = popular_items(events, AS_OF, 10, PARAMS)
    assert [(r.product_id, r.score) for r in result] == [("P2", 5.0), ("P3", 3.0), ("P1", 2.0)]


def test_events_at_or_after_as_of_are_ignored() -> None:
    events = _events([("purchase", "P1", 0), ("purchase", "P2", -1), ("view", "P3", 0.5)])
    assert [r.product_id for r in popular_items(events, AS_OF, 10, PARAMS)] == ["P3"]


def test_ties_break_by_product_id() -> None:
    events = _events([("view", "P9", 1), ("view", "P1", 1), ("view", "P5", 1)])
    assert [r.product_id for r in popular_items(events, AS_OF, 2, PARAMS)] == ["P1", "P5"]


def test_trending_prefers_growth_over_volume() -> None:
    # P1: 꾸준히 많음 (비교 구간 하루 4, 최근 4) → 증가 없음
    # P2: 평소 거의 없다가 최근 급증 (최근 3) → 트렌딩 1위
    rows: list[tuple[str, str | None, float]] = []
    rows += [("view", "P1", 1 + d + 0.5) for d in range(7) for _ in range(4)]
    rows += [("view", "P1", 0.5)] * 4
    rows += [("view", "P2", 0.5)] * 3
    rows += [("view", "P3", 0.5)]  # 최근 1 < min_score 2 → 제외
    result = trending_items(_events(rows), AS_OF, 10, PARAMS)
    assert [r.product_id for r in result] == ["P2", "P1"]
    assert result[0].score == pytest.approx(4.0)  # (3 + 1) / (0 + 1)
    assert result[1].score == pytest.approx(1.0)  # (4 + 1) / (4 + 1)


def test_empty_events() -> None:
    empty = _events([])
    assert popular_items(empty, AS_OF, 10, PARAMS) == []
    assert trending_items(empty, AS_OF, 10, PARAMS) == []


def test_params_load_from_config() -> None:
    params = PopularityParams.from_config(get_config())
    assert params.event_weights[EventType.PURCHASE] > params.event_weights[EventType.VIEW]

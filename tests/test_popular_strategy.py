"""Part C popularity strategy: contract, reuse of Part D's definition, edge cases."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import get_config
from src.contracts.pipeline import STRATEGY_POPULAR, Recommender
from src.contracts.popularity import PopularityParams
from src.contracts.recommendation import Reason
from src.contracts.schemas import Product
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate.popular_strategy import PopularRecommender
from src.recommendation.reranking.popularity import popular_items

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 20, 12, tzinfo=KST)
PARAMS = PopularityParams.from_config(get_config())


def _product(i: int, days_before: float) -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko="n",
        name_en="n",
        desc_ko="d",
        category_l1="a",
        category_l2="b",
        category_l3="c",
        color="x",
        price=1000,
        image_path="i.jpg",
        registered_at=NOW - timedelta(days=days_before),
    )


PRODUCTS = [_product(i, 30) for i in range(1, 7)] + [_product(7, -1)]  # P7 registered later


def _events() -> pd.DataFrame:
    rows = []
    plan = {"P1": 3, "P2": 5, "P3": 1, "P4": 5, "P7": 9, "P99": 9}  # P99 not in catalog
    i = 0
    for pid, views in plan.items():
        for _ in range(views):
            i += 1
            rows.append(
                {
                    "event_id": f"E{i}",
                    "user_id": "U1",
                    "session_id": "S1",
                    "event_type": "view",
                    "product_id": pid,
                    "query": None,
                    "position": None,
                    "timestamp": NOW - timedelta(hours=i),
                }
            )
    i += 1
    rows.append({"event_id": f"E{i}", "user_id": "U1", "session_id": "S1", "event_type": "view",
                 "product_id": "P6", "query": None, "position": None,
                 "timestamp": NOW + timedelta(hours=1)})  # fmt: skip  # after as_of
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _recommender(events: pd.DataFrame | None = None) -> PopularRecommender:
    frame = _events() if events is None else events
    return PopularRecommender(
        events=lambda: frame,
        now=lambda: NOW,
        products=PRODUCTS,
        feature_store=InMemoryFeatureStore(HistoryFeatureUpdater()),
        params=PARAMS,
    )


def test_is_recommender_named_popular() -> None:
    rec: Recommender = _recommender()
    assert rec.name == STRATEGY_POPULAR


def test_reuses_part_d_definition_and_filters_unavailable() -> None:
    rec = _recommender()
    official = popular_items(_events(), NOW, 100, PARAMS)
    expected = [
        (s.product_id, s.score) for s in official if s.product_id in {"P1", "P2", "P3", "P4"}
    ]
    assert rec.ranked(NOW) == expected  # P99 off-catalog, P7 registered after as_of: skipped
    assert [pid for pid, _ in expected] == ["P2", "P4", "P1", "P3"]  # ties: product_id asc


def test_cold_user_gets_same_deterministic_list() -> None:
    rec = _recommender()
    a = rec.recommend("U_NEW", 3)
    b = rec.recommend("U1", 3)
    assert [i.product_id for i in a.items] == [i.product_id for i in b.items] == ["P2", "P4", "P1"]
    assert all(i.reason is Reason.POPULAR and not i.is_exploration for i in a.items)
    assert a.user_id == "U_NEW" and a.strategy == STRATEGY_POPULAR


def test_as_of_bounds_events_and_registration() -> None:
    rec = _recommender()
    later = NOW + timedelta(days=2)
    ids = [pid for pid, _ in rec.ranked(later)]
    assert "P7" in ids and "P6" in ids  # now registered / event now in the past
    early_at = NOW - timedelta(hours=8)
    expected = [
        (x.product_id, x.score)
        for x in popular_items(_events(), early_at, 100, PARAMS)
        if x.product_id in {"P1", "P2", "P3", "P4"}
    ]
    assert rec.ranked(early_at) == expected  # only events strictly before as_of count
    assert rec.ranked(early_at) != rec.ranked(NOW)  # the later events change the ranking
    assert rec.recommend("U1", 2, as_of=later, with_trace=True).trace is not None


def test_empty_log_and_nonpositive_n() -> None:
    empty = _recommender(_events().iloc[0:0])
    assert empty.recommend("U1", 5).items == []
    assert _recommender().recommend("U1", 0).items == []
    with pytest.raises(ValueError):
        _recommender().ranked(datetime(2019, 10, 20))  # naive datetime rejected


def test_empty_log_fallback_mirrors_part_d_rule() -> None:
    from src.contracts.popularity import ItemScore

    fallback = [
        ItemScore(product_id=p, score=s) for p, s in (("P7", 3.0), ("P3", 2.0), ("P1", 1.0))
    ]
    rec = PopularRecommender(
        events=lambda: None,
        now=lambda: NOW,
        products=PRODUCTS,
        feature_store=InMemoryFeatureStore(HistoryFeatureUpdater()),
        params=PARAMS,
        empty_log_fallback=fallback,
    )
    assert rec.ranked(NOW) == [("P3", 2.0), ("P1", 1.0)]  # P7 not yet registered: skipped
    with_events = PopularRecommender(
        events=_events,
        now=lambda: NOW,
        products=PRODUCTS,
        feature_store=InMemoryFeatureStore(HistoryFeatureUpdater()),
        params=PARAMS,
        empty_log_fallback=fallback,
    )
    assert [pid for pid, _ in with_events.ranked(NOW)] == ["P2", "P4", "P1", "P3"]  # events win

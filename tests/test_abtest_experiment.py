"""B A/B 실험 실행 스크립트·임시 시뮬레이터 테스트 (실제 데이터·모델 없이)."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from src.abtest.experiment import build_simulator, make_requests, sample_users
from src.abtest.simulator import AffinitySettings, CategoryAffinitySimulator
from src.common.config import get_config
from src.contracts.schemas import Event, EventType

T0 = datetime(2019, 11, 1, tzinfo=UTC)
SETTINGS = AffinitySettings(
    base_ctr=0.3, position_decay=0.1, affinity_boost=2.0, cart_rate=0.5, purchase_rate=0.5
)
PRODUCTS = pd.DataFrame(
    {
        "product_id": [f"P{i:010d}" for i in range(1, 7)],
        "category_l2": ["니트", "니트", "니트", "바지", "바지", "바지"],
    }
)
EVENTS = pd.DataFrame(
    {
        "user_id": ["U1", "U1", "U1", "U2"],
        "event_type": ["view", "purchase", "impression", "view"],
        "product_id": ["P0000000001", "P0000000002", "P0000000004", "P0000000005"],
        "timestamp": [T0 - timedelta(days=1)] * 4,
    }
)


def _sim() -> CategoryAffinitySimulator:
    return CategoryAffinitySimulator.from_frames(EVENTS, PRODUCTS, SETTINGS)


def test_make_requests_spreads_rounds_and_users() -> None:
    reqs = make_requests(["U1", "U2"], T0, rounds=3, interval=timedelta(hours=1))
    assert len(reqs) == 6
    assert reqs[0] == ("U1", T0) and reqs[1] == ("U2", T0 + timedelta(milliseconds=1))
    assert reqs[2].now == T0 + timedelta(hours=1)
    assert len({r.now for r in reqs}) == 6  # 시각이 겹치지 않는다


def test_make_requests_validates_inputs() -> None:
    with pytest.raises(ValueError):
        make_requests(["U1"], T0, rounds=0, interval=timedelta(hours=1))
    with pytest.raises(ValueError):
        make_requests(["U1"], T0.replace(tzinfo=None), rounds=1, interval=timedelta(hours=1))
    with pytest.raises(ValueError):  # 한 라운드가 간격을 넘친다
        users = [f"U{i}" for i in range(10)]
        make_requests(users, T0, rounds=1, interval=timedelta(milliseconds=5))


def test_sample_users_is_fixed_and_bounded() -> None:
    users = pd.DataFrame({"user_id": [f"U{i}" for i in range(50)]})
    first, second = sample_users(users, 10), sample_users(users, 10)
    assert first == second and len(first) == 10 and first == sorted(first)
    assert sample_users(users, 100) == sorted(users["user_id"])


def test_simulator_follows_contract_and_is_deterministic() -> None:
    sim = _sim()
    ids = list(PRODUCTS["product_id"])
    events = sim.respond("U1", ids, T0)
    impressions = [e for e in events if e.event_type is EventType.IMPRESSION]
    assert [e.product_id for e in impressions] == ids
    assert [e.position for e in impressions] == list(range(1, 7))
    assert events[: len(ids)] == impressions  # 노출이 먼저 온다
    assert len({e.session_id for e in events}) == 1
    assert all(isinstance(e, Event) for e in events)  # 스키마 검증 통과 (ID 형식 포함)
    assert [e.timestamp for e in events] == sorted(e.timestamp for e in events)
    again = _sim().respond("U1", ids, T0)
    strip = lambda evs: [(e.event_type, e.product_id) for e in evs]  # noqa: E731
    assert strip(again) == strip(events)


def test_simulator_prefers_categories_the_user_liked() -> None:
    sim = _sim()
    knit, pants = "P0000000001", "P0000000004"
    assert sim.click_probability("U1", knit, 1) > sim.click_probability("U1", pants, 1)
    assert sim.click_probability("U1", knit, 1) > sim.click_probability("U1", knit, 5)
    assert sim.click_probability("U9", knit, 1) == pytest.approx(SETTINGS.base_ctr)  # 이력 없음


def test_simulator_purchase_follows_cart_follows_view() -> None:
    sim = _sim()
    ids = list(PRODUCTS["product_id"])
    for r in range(30):
        events = sim.respond("U1", ids, T0 + timedelta(hours=r))
        viewed = {e.product_id for e in events if e.event_type is EventType.VIEW}
        carted = {e.product_id for e in events if e.event_type is EventType.CART}
        bought = {e.product_id for e in events if e.event_type is EventType.PURCHASE}
        assert bought <= carted <= viewed


def test_affinity_settings_from_config_and_validation() -> None:
    cfg = get_config()
    s = AffinitySettings.from_config(cfg)
    assert 0.0 <= s.base_ctr <= 1.0
    cfg["abtest"]["affinity_simulator"] = dict(cfg["abtest"]["affinity_simulator"], cart_rate=1.5)
    with pytest.raises(ValueError):
        AffinitySettings.from_config(cfg)


def test_build_simulator_dispatch() -> None:
    cfg = get_config()
    users = pd.DataFrame({"user_id": ["U1"]})
    sim = build_simulator("category_affinity", cfg, EVENTS, PRODUCTS, users)
    assert isinstance(sim, CategoryAffinitySimulator)
    with pytest.raises(ValueError):
        build_simulator("unknown", cfg, EVENTS, PRODUCTS, users)
    built = build_simulator("tests.test_abtest_experiment:_factory", cfg, EVENTS, PRODUCTS, users)
    assert isinstance(built, CategoryAffinitySimulator)


def _factory(config, events, products, users) -> CategoryAffinitySimulator:  # type: ignore[no-untyped-def]
    """'모듈:함수' 형식 확인용 (A 시뮬레이터 자리)."""
    return CategoryAffinitySimulator.from_frames(events, products, SETTINGS)

"""실시간 시뮬레이터 드라이버 (src/serving/sim_driver.py)."""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from src.common.config import get_config, get_simulator_config
from src.common.seed import make_rng
from src.contracts.schemas import Event, Product
from src.serving.sim_driver import (
    RealtimeDriver,
    RealtimeSettings,
    SimulationClock,
    last_live_timestamp,
    run,
    start_time,
)
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
SIM_DATE = datetime(2019, 11, 1, tzinfo=KST)


def _products() -> list[Product]:
    return [
        Product(
            product_id=f"P{i + 1:010d}",
            name_ko="상품",
            name_en="item",
            desc_ko="설명",
            category_l1="여성복",
            category_l2="여성복",
            category_l3=["상의", "스웨터"][i % 2],
            color="검은색",
            price=10_000 + 1_000 * i,
            image_path="x.jpg",
            registered_at=SIM_DATE - timedelta(days=100 + i),
        )
        for i in range(40)
    ]


def _simulator() -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 20
    return SyntheticUserSimulator(
        config=get_config(), simulator_config=sim_config, products=_products(),
        popularity_counts={},
    )  # fmt: skip


def _settings(**overrides: object) -> RealtimeSettings:
    base = RealtimeSettings.from_config(get_config(), get_simulator_config())
    values = {**base.__dict__, "sim_date": SIM_DATE, **overrides}
    return RealtimeSettings(**values)  # type: ignore[arg-type]


class FakeApi:
    """추천은 앞에서부터 top_n개(시뮬레이터에 없는 상품 하나 포함), 이벤트는 기록만 한다."""

    def __init__(self, product_ids: list[str]) -> None:
        self._ids = ["P_NOT_IN_SIM", *product_ids]
        self.requests: list[str] = []
        self.posted: list[list[Event]] = []

    def recommend(self, user_id: str, top_n: int) -> list[str]:
        self.requests.append(user_id)
        return self._ids[:top_n]

    def post_events(self, events: Sequence[Event]) -> None:
        self.posted.append(list(events))


def test_clock_runs_at_scale() -> None:
    ticks = iter([100.0, 102.5])
    clock = SimulationClock(SIM_DATE, 60.0, monotonic=lambda: next(ticks))
    assert clock() == SIM_DATE + timedelta(seconds=150)


def test_clock_rejects_naive_start_and_bad_scale() -> None:
    with pytest.raises(ValueError):
        SimulationClock(datetime(2019, 11, 1), 60.0)
    with pytest.raises(ValueError):
        SimulationClock(SIM_DATE, 0.0)


def test_settings_read_from_config() -> None:
    settings = RealtimeSettings.from_config(get_config(), get_simulator_config())
    batch = get_simulator_config()["batch"]["calls_per_session"]
    assert settings.time_scale > 0 and settings.requests_per_second > 0
    assert (settings.calls_min, settings.calls_max) == (batch["min"], batch["max"])
    assert settings.top_n == get_config()["recommendation"]["default_top_n"]


def test_only_simulated_time_source_is_supported() -> None:
    sim_config = get_simulator_config()
    sim_config["realtime"]["time_source"] = "wall"
    with pytest.raises(ValueError, match="time_source"):
        RealtimeSettings.from_config(get_config(), sim_config)


def test_start_time_resumes_after_live_log(tmp_path: Path) -> None:
    settings = _settings()
    live = tmp_path / "events.jsonl"
    assert start_time(settings, live) == SIM_DATE  # 로그 없음
    later = SIM_DATE + timedelta(hours=3)
    live.write_text(
        json.dumps({"timestamp": (SIM_DATE + timedelta(hours=1)).isoformat()}) + "\n"
        + json.dumps({"timestamp": later.isoformat()}) + "\n\n",
        encoding="utf-8",
    )  # fmt: skip
    assert last_live_timestamp(live) == later
    assert start_time(settings, live) == later + timedelta(seconds=1)


def test_visit_sends_simulator_events_in_contract_order() -> None:
    sim = _simulator()
    api = FakeApi([p.product_id for p in _products()])
    driver = RealtimeDriver(sim, api, lambda: SIM_DATE, _settings(), make_rng("t"))
    for _ in range(5):
        driver.visit()
    assert api.posted
    for events in api.posted:
        imps = [e for e in events if e.event_type.value == "impression"]
        assert events[: len(imps)] == imps  # 노출이 먼저
        assert all(e.product_id != "P_NOT_IN_SIM" for e in events)  # 모르는 상품은 뺀다
        assert all(e.timestamp >= SIM_DATE for e in events)
    assert driver.stats.skipped_items == driver.stats.requests  # 요청마다 1개씩 빠짐
    assert driver.stats.summary()["impressions"] == sum(
        1 for evs in api.posted for e in evs if e.event_type.value == "impression"
    )


def test_calls_in_one_visit_follow_previous_reactions() -> None:
    sim = _simulator()
    api = FakeApi([p.product_id for p in _products()])
    driver = RealtimeDriver(sim, api, lambda: SIM_DATE, _settings(calls_min=3, calls_max=3),
                            make_rng("t"))  # fmt: skip
    driver.visit()
    assert len(api.posted) == 3 and len(set(api.requests)) == 1  # 한 사용자, 호출 3번
    starts = [evs[0].timestamp for evs in api.posted]
    ends = [max(e.timestamp for e in evs) for evs in api.posted]
    assert all(starts[i + 1] > ends[i] for i in range(2))
    assert len({e.session_id for evs in api.posted for e in evs}) == 1  # 세션이 이어진다


def test_users_not_signed_up_yet_are_not_picked() -> None:
    sim = _simulator()
    first_signup = min(u.signup_at for u in sim.users)
    api = FakeApi([p.product_id for p in _products()])
    driver = RealtimeDriver(sim, api, lambda: first_signup - timedelta(days=1), _settings(),
                            make_rng("t"))  # fmt: skip
    assert driver.visit() == [] and api.requests == []


def test_run_keeps_going_after_api_error() -> None:
    sim = _simulator()

    class FlakyApi(FakeApi):
        def recommend(self, user_id: str, top_n: int) -> list[str]:
            if len(self.requests) == 0:
                self.requests.append("fail")
                raise OSError("connection refused")
            return super().recommend(user_id, top_n)

    api = FlakyApi([p.product_id for p in _products()])
    driver = RealtimeDriver(sim, api, lambda: SIM_DATE, _settings(), make_rng("t"))
    stats = run(driver, _settings(), lambda: False, max_visits=3, sleep=lambda s: None)
    assert stats.errors == 1 and stats.requests >= 2 and api.posted

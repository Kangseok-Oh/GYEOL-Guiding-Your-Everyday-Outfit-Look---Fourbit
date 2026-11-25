"""시뮬레이터 반응은 호출 이력과 무관해야 한다 (contracts/simulator.py)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)
N_USERS = 30
N_ITEMS = 50


@pytest.fixture(autouse=True)
def _no_popularity_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """인기도 파일 없이 만든다 (모든 상품 인기도 0 → 기존 반응과 같다)."""
    monkeypatch.setattr(SyntheticUserSimulator, "_load_popularity", lambda self, path: {})


def _products() -> list[Product]:
    l1_to_l3 = {
        "여성복": ["상의", "스웨터"],
        "남성복": ["상의", "바지"],
        "스포츠웨어": ["운동화", "가방"],
    }
    products = []
    for i in range(120):
        l1 = list(l1_to_l3)[i % 3]
        l3 = l1_to_l3[l1][i % 2]
        products.append(
            Product(
                product_id=f"P{i + 1:010d}",
                name_ko="상품",
                name_en="item",
                desc_ko="설명",
                category_l1=l1,
                category_l2=f"{l1}-{l3}",
                category_l3=l3,
                color="검정",
                price=10_000 + 1_000 * i,
                image_path="x.jpg",
                registered_at=NOW - timedelta(days=100 + i),
            )
        )
    return products


def _simulator() -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = N_USERS
    return SyntheticUserSimulator(
        config=get_config(), simulator_config=sim_config, products=_products(), id_namespace="batch"
    )


def _reactions(events: list) -> list[tuple[str, str | None, datetime]]:
    """event_id·session_id(호출 순번으로 매김)를 뺀 반응 내용."""
    return [(e.event_type.value, e.product_id, e.timestamp) for e in events]


def _ids() -> list[str]:
    return [p.product_id for p in _products()][:N_ITEMS]


def test_same_input_twice_on_one_instance_gives_same_reactions() -> None:
    sim = _simulator()
    ids = _ids()
    total = 0
    for user in sim.users:
        first = _reactions(sim.respond(user.user_id, ids, NOW))
        second = _reactions(sim.respond(user.user_id, ids, NOW))
        assert first == second
        total += len(first) - N_ITEMS
    assert total > 0  # 반응이 하나도 없으면 비교가 의미 없다


def test_reactions_do_not_depend_on_other_calls() -> None:
    ids = _ids()
    alone = _simulator()
    expected = {u.user_id: _reactions(alone.respond(u.user_id, ids, NOW)) for u in alone.users}

    busy = _simulator()
    for user in reversed(busy.users):  # 다른 순서, 다른 사용자 호출이 앞서도 같아야 한다
        assert _reactions(busy.respond(user.user_id, ids, NOW)) == expected[user.user_id]


def test_fresh_instance_reproduces() -> None:
    ids = _ids()
    a, b = _simulator(), _simulator()
    for user in a.users:
        assert _reactions(a.respond(user.user_id, ids, NOW)) == _reactions(
            b.respond(user.user_id, ids, NOW)
        )


def test_different_input_gives_different_reactions() -> None:
    sim = _simulator()
    ids = _ids()
    later = NOW + timedelta(hours=3)
    same = 0
    for user in sim.users:
        now_events = [(t, p) for t, p, _ in _reactions(sim.respond(user.user_id, ids, NOW))]
        later_events = [(t, p) for t, p, _ in _reactions(sim.respond(user.user_id, ids, later))]
        same += now_events == later_events
    assert same < N_USERS  # 시각이 다르면 난수도 달라져 일부 사용자는 반응이 달라진다


def test_search_reactions_do_not_depend_on_call_history() -> None:
    ids = _ids()
    alone, busy = _simulator(), _simulator()
    busy.respond(busy.users[1].user_id, ids, NOW)
    for user in alone.users:
        expected = _reactions(alone.respond_to_search(user.user_id, "상의", ids, NOW))
        busy.respond(user.user_id, ids, NOW + timedelta(days=1))  # 무관한 호출
        assert _reactions(busy.respond_to_search(user.user_id, "상의", ids, NOW)) == expected

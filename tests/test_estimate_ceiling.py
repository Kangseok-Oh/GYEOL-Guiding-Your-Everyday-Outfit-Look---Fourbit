"""상한선 계산: purchase_probabilities가 실제 시뮬레이션과 같은 확률인지, 판정 함수."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from scripts.estimate_ceiling import (
    history_counts,
    history_rankings,
    random_expectation,
    select_users,
    verdict,
)
from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)


def _products() -> list[Product]:
    l1_to_l3 = {"여성복": ["상의", "스웨터"], "남성복": ["상의", "바지"]}
    out = []
    for i in range(12):
        l1 = list(l1_to_l3)[i % 2]
        out.append(
            Product(
                product_id=f"P{i + 1:010d}",
                name_ko="상품",
                name_en="item",
                desc_ko="설명",
                category_l1=l1,
                category_l2=l1,
                category_l3=l1_to_l3[l1][(i // 2) % 2],
                color="검정",
                price=5_000 + 10_000 * i,
                image_path="x.jpg",
                registered_at=NOW - timedelta(days=3 if i % 3 == 0 else 100),
            )
        )
    return out


def _simulator() -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 6
    products = _products()
    return SyntheticUserSimulator(
        config=get_config(),
        simulator_config=sim_config,
        products=products,
        id_namespace="batch",
        popularity_counts={p.product_id: 10**i for i, p in enumerate(products[:6])},
    )


def test_purchase_probabilities_match_simulated_purchase_rate() -> None:
    """한 상품을 1위로 여러 번 보여 준 구매 빈도 ≈ purchase_probabilities (같은 식)."""
    sim = _simulator()
    n_trials = 4_000
    for user in sim.users[:3]:
        for product in sim.products[:4]:
            expected = float(sim.purchase_probabilities(user.user_id, [product.product_id], NOW)[0])
            bought = 0
            for t in range(n_trials):
                # 요청 시각이 다르면 난수가 달라진다 (신상품 여부는 바뀌지 않는 범위)
                now = NOW + timedelta(seconds=t)
                events = sim.respond(user.user_id, [product.product_id], now)
                bought += any(e.event_type.value == "purchase" for e in events)
            observed = bought / n_trials
            se = np.sqrt(max(expected * (1 - expected), 1e-6) / n_trials)
            assert abs(observed - expected) < 4 * se + 1e-3, (user.persona, product.product_id)


def test_full_catalog_probabilities_follow_catalog_order() -> None:
    sim = _simulator()
    user = sim.users[0].user_id
    ids = [p.product_id for p in sim.products]
    full = sim.purchase_probabilities(user, None, NOW)
    picked = sim.purchase_probabilities(user, list(reversed(ids)), NOW)
    assert np.allclose(full, picked[::-1])
    assert ((full > 0) & (full < 1)).all()


def test_lower_position_means_lower_probability() -> None:
    sim = _simulator()
    user = sim.users[0].user_id
    first = sim.purchase_probabilities(user, None, NOW, position=1)
    tenth = sim.purchase_probabilities(user, None, NOW, position=10)
    assert (tenth < first).all()
    with pytest.raises(ValueError):
        sim.purchase_probabilities(user, None, NOW, position=0)


def test_random_expectation() -> None:
    out = random_expectation([{"a", "b"}], [2], n_items=10, k=5)
    assert out["recall"] == pytest.approx(0.5)
    assert out["hitrate"] == pytest.approx(1 - (5 / 10) * (4 / 9))
    # 도달할 수 없는 정답은 recall을 낮춘다
    assert random_expectation([{"a", "b"}], [1], 10, 5)["recall"] == pytest.approx(0.25)


def test_verdict() -> None:
    assert verdict(0.3, oracle=0.2, popular=0.1, model=None).startswith("데이터 한계")
    assert "인기순보다 낮음" in verdict(0.3, oracle=0.5, popular=0.1, model=0.05)
    assert "모델(C)" in verdict(0.3, oracle=0.5, popular=0.1, model=0.2)
    assert verdict(0.3, oracle=0.5, popular=0.1, model=0.35) == "목표 달성"
    assert verdict(None, 0.5, 0.1, None) == "목표값 없음"


def test_verdict_with_log_baseline() -> None:
    assert "로그 기준선도 목표 달성" in verdict(
        0.3, oracle=0.5, popular=0.1, model=None, history=0.35
    )
    assert "0.200(로그 기준선)" in verdict(0.3, oracle=0.5, popular=0.1, model=None, history=0.2)
    assert "단순 규칙" in verdict(0.3, oracle=0.5, popular=0.1, model=0.15, history=0.2)
    assert "모델(C)" in verdict(0.3, oracle=0.5, popular=0.1, model=0.25, history=0.2)


def test_history_baseline_follows_user_history_and_ignores_future() -> None:
    """이력이 있는 소분류·색상 상품을 먼저 추천하고, as_of 이후 이벤트는 쓰지 않는다."""
    sim = _simulator()
    products = sim.products
    user = sim.users[0].user_id
    target = products[3]  # 이 상품과 같은 소분류·색상을 산 이력
    future = products[4]
    events = pd.DataFrame(
        {
            "user_id": [user, user],
            "event_type": ["purchase", "purchase"],
            "product_id": [target.product_id, future.product_id],
            "timestamp": [NOW - timedelta(days=1), NOW + timedelta(days=1)],
        }
    )
    available = np.ones(len(products), dtype=bool)
    weights = {"view": 1.0, "cart": 3.0, "purchase": 5.0}
    top = history_rankings(
        events,
        sim,
        [user],
        NOW,
        available,
        3,
        event_weights=weights,
        smoothing=1.0,
        popularity_weight=0.0,
    )[0]
    same = [
        p.product_id
        for p in products
        if p.category_l3 == target.category_l3 and p.color == target.color
    ]
    assert top[0] in same
    # 이력이 없는 사용자는 로그 인기순 (as_of 이전 구매 1건뿐이라 그 상품이 1위)
    cold = history_rankings(
        events,
        sim,
        [sim.users[1].user_id],
        NOW,
        available,
        1,
        event_weights=weights,
        smoothing=1.0,
        popularity_weight=1.0,
    )[0]
    assert cold == [target.product_id]


def test_warm_cold_selection_matches_serving_definition() -> None:
    """impression은 세지 않고, as_of 이후 이벤트도 세지 않는다 (서빙 n_events_total과 같음)."""
    rows = (
        [("a", "view", -1)] * 4
        + [("a", "search", -1)]  # a: search 포함 5건 → warm, search 빼면 4건 → cold
        + [("b", "impression", -1)] * 10  # b: 노출만 → cold
        + [("c", "purchase", -1)] * 5  # c: 5건 → warm
        + [("d", "view", +1)] * 9  # d: as_of 이후만 → cold
    )
    events = pd.DataFrame(
        {
            "user_id": [u for u, _, _ in rows],
            "event_type": [t for _, t, _ in rows],
            "timestamp": [NOW + timedelta(days=d) for _, _, d in rows],
        }
    )
    users = ["a", "b", "c", "d"]
    with_search = history_counts(events, NOW)
    assert select_users(users, with_search, 5, "warm") == ["a", "c"]
    assert select_users(users, with_search, 5, "cold") == ["b", "d"]
    assert select_users(users, with_search, 5, "all") == users
    without_search = history_counts(events, NOW, include_search=False)
    assert select_users(users, without_search, 5, "warm") == ["c"]
    with pytest.raises(ValueError):
        select_users(users, with_search, 5, "lukewarm")

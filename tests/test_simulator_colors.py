"""사용자 선호 색상 (generator._make_color_preferences, 반응 점수의 색상 항)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)
COLORS = ["검은색", "흰색", "빨간색", "파란색", "노란색", "녹색"]


def _products() -> list[Product]:
    """분류·가격·등록일이 같고 색상만 다른 상품."""
    return [
        Product(
            product_id=f"P{i + 1:010d}",
            name_ko="상품",
            name_en="item",
            desc_ko="설명",
            category_l1="여성복",
            category_l2="여성복",
            category_l3="상의",
            color=COLORS[i % len(COLORS)],
            price=30_000,
            image_path="x.jpg",
            registered_at=NOW - timedelta(days=100),
        )
        for i in range(60)
    ]


def _simulator(n_users: int = 300, **customer: object) -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = n_users
    sim_config["customer"].update(customer)
    sim_config["item_appeal"]["sigma"] = 0.0  # 인기도(popularity_counts={})처럼 상품별 차이를 끈다
    return SyntheticUserSimulator(
        config=get_config(),
        simulator_config=sim_config,
        products=_products(),
        id_namespace="batch",
        popularity_counts={},
    )


def test_each_user_gets_configured_number_of_catalog_colors() -> None:
    sim = _simulator(preferred_color_count={"min": 2, "max": 3})
    for user in sim.users:
        colors = sim.preferences(user.user_id)["colors"]
        assert 2 <= len(colors) <= 3
        assert colors <= set(COLORS)


def test_color_preferences_do_not_change_category_preferences() -> None:
    """색상은 따로 만든 난수로 뽑아, 색상 설정을 바꿔도 분류 선호·사용자는 그대로다."""
    a = _simulator(n_users=50, preferred_color_count={"min": 1, "max": 1})
    b = _simulator(n_users=50, preferred_color_count={"min": 3, "max": 3})
    for ua, ub in zip(a.users, b.users, strict=True):
        assert ua == ub
        pa, pb = a.preferences(ua.user_id), b.preferences(ub.user_id)
        assert pa["category_l1"] == pb["category_l1"]
        assert pa["category_l3"] == pb["category_l3"]


def test_preferred_colors_get_higher_purchase_probability() -> None:
    sim = _simulator()
    colors = np.array([p.color for p in sim.products])
    for user in sim.users[:20]:
        prob = sim.purchase_probabilities(user.user_id, None, NOW)
        liked = np.isin(colors, list(sim.preferences(user.user_id)["colors"]))
        assert prob[liked].min() > prob[~liked].max()


def test_color_weight_power_zero_spreads_choices() -> None:
    """power 0이면 색상 빈도와 무관하게 고르므로 여러 색이 고루 뽑힌다."""
    sim = _simulator(preferred_color_count={"min": 1, "max": 1}, color_weight_power=0.0)
    picked = [next(iter(sim.preferences(u.user_id)["colors"])) for u in sim.users]
    assert len(set(picked)) == len(COLORS)


def test_bad_color_count_raises() -> None:
    with pytest.raises(Exception, match="preferred_color_count"):
        _simulator(preferred_color_count={"min": 3, "max": 1})

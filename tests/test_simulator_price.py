"""사용자 선호 가격대 (generator._setup_price_bands, _make_price_preference)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)


def _products() -> list[Product]:
    """분류·색상이 같고 가격만 5,000원 ~ 104,000원으로 다른 상품 100개."""
    return [
        Product(
            product_id=f"P{i + 1:010d}",
            name_ko="상품",
            name_en="item",
            desc_ko="설명",
            category_l1="여성복",
            category_l2="여성복",
            category_l3="상의",
            color="검은색",
            price=5_000 + 1_000 * i,
            image_path="x.jpg",
            registered_at=NOW - timedelta(days=100),
        )
        for i in range(100)
    ]


def _simulator(n_users: int = 400, **customer: object) -> SyntheticUserSimulator:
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


def test_bands_split_catalog_into_quantiles() -> None:
    sim = _simulator(price_band_count=5)
    bands = [sim._price_band_of(p.price) for p in sim.products]
    counts = np.bincount(bands)
    assert len(counts) == 5
    assert counts.min() >= 19 and counts.max() <= 21  # 100개를 5칸에 거의 고르게
    assert sim.price_band_range(0)[0] == 5_000
    assert sim.price_band_range(4)[1] == 104_000


def test_price_sensitive_personas_only_get_matching_bands() -> None:
    """페르소나 가격 점수가 가장 높은 가격대에서만 고른다 (싼 것 선호 → 싼 가격대)."""
    sim = _simulator()
    for user in sim.users:
        persona = user.persona.value
        band = sim.preferences(user.user_id)["price_band"]
        allowed = sim._persona_price_bands[persona]
        assert band in allowed
        behavior = sim.behaviors[persona]
        cheap_max = behavior["price_cheap_max"]
        if cheap_max > 0:
            # 고를 수 있는 가격대의 중앙 가격은 싼 상품 기준 이하
            low, high = sim.price_band_range(band)
            assert low <= cheap_max
    # 가격 점수가 없는 페르소나는 모든 가격대를 고를 수 있다
    for persona, behavior in sim.behaviors.items():
        if behavior["price_cheap_max"] == 0 and behavior["price_expensive_min"] == 0:
            assert sim._persona_price_bands[persona] == list(range(5))


def test_price_preference_does_not_change_other_preferences() -> None:
    a = _simulator(n_users=50, price_band_count=3)
    b = _simulator(n_users=50, price_band_count=6)
    for ua, ub in zip(a.users, b.users, strict=True):
        assert ua == ub
        pa, pb = a.preferences(ua.user_id), b.preferences(ub.user_id)
        assert pa["category_l1"] == pb["category_l1"]
        assert pa["category_l3"] == pb["category_l3"]
        assert pa["colors"] == pb["colors"]


def test_preferred_band_has_higher_purchase_probability_for_neutral_personas() -> None:
    sim = _simulator()
    checked = 0
    for user in sim.users:
        behavior = sim.behaviors[user.persona.value]
        if behavior["price_cheap_max"] or behavior["price_expensive_min"]:
            continue  # 페르소나 가격 점수가 섞이지 않는 사용자만
        prob = sim.purchase_probabilities(user.user_id, None, NOW)
        band = sim.preferences(user.user_id)["price_band"]
        in_band = np.array([sim._price_band_of(p.price) == band for p in sim.products])
        assert prob[in_band].min() > prob[~in_band].max()
        checked += 1
    assert checked > 0

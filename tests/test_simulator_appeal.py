"""상품 고유 매력도 (generator.item_appeal, 조회 점수의 q 항, factory 일치 확인)."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.factory import SimulatorUserMismatchError, check_appeal_match
from src.simulator.generator import SimulatorConfigError, SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)


def _products(n: int = 400) -> list[Product]:
    """분류·색상·가격·등록일이 모두 같은 상품. 상품 사이 차이는 매력도뿐이다."""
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
            price=30_000,
            image_path="x.jpg",
            registered_at=NOW - timedelta(days=100),
        )
        for i in range(n)
    ]


def _simulator(sigma: float, products: list[Product] | None = None) -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 20
    sim_config["item_appeal"]["sigma"] = sigma
    return SyntheticUserSimulator(
        config=get_config(),
        simulator_config=sim_config,
        products=products if products is not None else _products(),
        id_namespace="batch",
        popularity_counts={},
    )


def test_appeal_is_normal_with_configured_sigma() -> None:
    values = np.array(list(_simulator(1.3).item_appeal().values()))
    assert len(values) == 400
    assert abs(values.mean()) < 0.2
    assert values.std() == pytest.approx(1.3, rel=0.1)


def test_appeal_does_not_depend_on_catalog_order() -> None:
    """product_id 정렬 순서로 뽑아, 카탈로그 순서가 달라도 같은 상품은 같은 값이다."""
    products = _products()
    a = _simulator(1.3, products).item_appeal()
    b = _simulator(1.3, list(reversed(products))).item_appeal()
    assert a == b


def test_zero_sigma_turns_appeal_off() -> None:
    sim = _simulator(0.0)
    assert set(sim.item_appeal().values()) == {0.0}
    prob = sim.purchase_probabilities(sim.users[0].user_id, None, NOW)
    assert np.allclose(prob, prob[0])  # 상품 사이 차이가 없다


def test_appeal_orders_view_probability() -> None:
    """다른 조건이 같으면 매력도가 높은 상품일수록 구매까지 갈 확률이 높다 (조회 점수에만 더함)."""
    sim = _simulator(1.3)
    appeal = sim.item_appeal()
    q = np.array([appeal[p.product_id] for p in sim.products])
    prob = sim.purchase_probabilities(sim.users[0].user_id, None, NOW)
    order = np.argsort(q)
    assert np.all(np.diff(prob[order]) >= 0)
    assert prob[order[-1]] > prob[order[0]]


def test_negative_sigma_raises() -> None:
    with pytest.raises(SimulatorConfigError, match="item_appeal.sigma"):
        _simulator(-0.1)


def _meta(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "generation_meta.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_factory_detects_appeal_change(tmp_path: Path) -> None:
    meta = _meta(tmp_path, {"item_appeal": {"sigma": 1.3}})
    check_appeal_match(_simulator(1.3), meta)
    with pytest.raises(SimulatorUserMismatchError, match="item_appeal"):
        check_appeal_match(_simulator(0.0), meta)


def test_factory_treats_old_batch_as_no_appeal(tmp_path: Path) -> None:
    """매력도가 생기기 전 배치(메타에 item_appeal 없음)는 sigma 0으로 본다."""
    meta = _meta(tmp_path, {"n_users": 20})
    check_appeal_match(_simulator(0.0), meta)
    with pytest.raises(SimulatorUserMismatchError, match="item_appeal"):
        check_appeal_match(_simulator(1.3), meta)

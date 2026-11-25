"""상품 인기도 (src/simulator/catalog.py popularity_*, generator 반응 점수, factory 지문 확인)."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from scripts.build_item_popularity import article_id_of, build_popularity
from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.catalog import load_popularity, popularity_scores
from src.simulator.factory import SimulatorUserMismatchError, check_popularity_match
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)


def _products(n: int = 40) -> list[Product]:
    """분류·가격·등록일이 모두 같은 상품 (인기도 말고는 차이가 없다)."""
    return [
        Product(
            product_id=f"P{i + 1:010d}",
            name_ko="상품",
            name_en="item",
            desc_ko="설명",
            category_l1="여성복",
            category_l2="여성복-상의",
            category_l3="상의",
            color="검정",
            price=30_000,
            image_path=f"raw/images/010/{108775000 + i:010d}.jpg",
            registered_at=NOW - timedelta(days=100),
        )
        for i in range(n)
    ]


def _simulator(counts: dict[str, int], n_users: int = 200) -> SyntheticUserSimulator:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = n_users
    # 설정 조정과 무관하게 인기도 효과만 시험한다
    sim_config["response_model"].update(
        popularity_view=0.5,
        popularity_cart=0.2,
        popularity_purchase=0.2,
        user_pref_price_view=0.0,
        user_pref_price_cart=0.0,
        user_pref_price_purchase=0.0,
    )
    return SyntheticUserSimulator(
        config=get_config(),
        simulator_config=sim_config,
        products=_products(),
        id_namespace="batch",
        popularity_counts=counts,
    )


def test_scores_have_zero_mean_and_are_clipped() -> None:
    products = _products()
    counts = {p.product_id: int(10**i) for i, p in enumerate(products[:5])}
    scores = popularity_scores(products, counts, alpha=1.0, clip=2.0)
    values = np.array(list(scores.values()))
    assert values.max() <= 2.0 and values.min() >= -2.0
    assert scores[products[4].product_id] > scores[products[0].product_id]
    # 거래가 없는(파일에 없는) 상품은 모두 같은 점수
    assert len({scores[p.product_id] for p in products[5:]}) == 1
    unclipped = popularity_scores(products, counts, alpha=1.0, clip=100.0)
    assert abs(float(np.mean(list(unclipped.values())))) < 1e-9


def test_constant_counts_give_zero_scores() -> None:
    products = _products()
    assert set(popularity_scores(products, {}, alpha=1.0, clip=3.0).values()) == {0.0}


def test_popular_items_get_more_views_and_purchases() -> None:
    products = _products()
    popular = {p.product_id for p in products[:20]}
    counts = {pid: 5_000 for pid in popular}  # 나머지 20개는 0건
    sim = _simulator(counts)
    ids = [p.product_id for p in products]
    views = {"popular": 0, "other": 0}
    purchases = {"popular": 0, "other": 0}
    rng = np.random.default_rng(0)
    for user in sim.users:
        order = list(rng.permutation(ids))  # 순위 효과가 한쪽에 몰리지 않게 섞는다
        for event in sim.respond(user.user_id, order, NOW):
            group = "popular" if event.product_id in popular else "other"
            if event.event_type.value == "view":
                views[group] += 1
            elif event.event_type.value == "purchase":
                purchases[group] += 1
    assert views["popular"] > views["other"] * 1.3
    assert purchases["popular"] > purchases["other"]


def test_missing_popularity_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_item_popularity"):
        load_popularity(tmp_path / "missing.parquet")


def test_load_popularity_rejects_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "pop.parquet"
    pd.DataFrame({"product_id": ["P1", "P1"], "n_transactions": [1, 2]}).to_parquet(path)
    with pytest.raises(ValueError, match="중복"):
        load_popularity(path)


def test_factory_detects_popularity_change(tmp_path: Path) -> None:
    products = _products()
    batch = _simulator({products[0].product_id: 100}, n_users=5)
    meta = tmp_path / "generation_meta.json"
    meta.write_text(json.dumps({"popularity_fingerprint": batch.popularity_fingerprint()}))
    check_popularity_match(_simulator({products[0].product_id: 100}, n_users=5), meta)
    with pytest.raises(SimulatorUserMismatchError, match="인기도"):
        check_popularity_match(_simulator({products[1].product_id: 100}, n_users=5), meta)


def test_article_id_mapping() -> None:
    assert article_id_of("P0000000001", "raw/images/010/0108775015.jpg") == 108775015
    assert article_id_of("P0108775015", "") == 108775015
    assert article_id_of("Pabc", ".\\images\\010\\0108775015.jpg") == 108775015
    assert article_id_of("Pabc", "x.jpg") is None
    # 파일 이름이 숫자여도 거래 파일에 없고 product_id 쪽이 있으면 product_id를 쓴다
    assert article_id_of("P0108775015", "raw/images/0.jpg", pd.Index([108775015])) == 108775015


def test_build_popularity_counts_and_fills_zero() -> None:
    products = pd.DataFrame(
        {
            "product_id": ["P1", "P2", "P3"],
            "image_path": [
                "raw/images/010/0108775015.jpg",
                "raw/images/010/0108775016.jpg",
                "x.jpg",
            ],
        }
    )
    counts = pd.Series({108775015: 7})
    out = build_popularity(products, counts).set_index("product_id")
    assert out.loc["P1", "n_transactions"] == 7
    assert out.loc["P2", "n_transactions"] == 0
    assert out.loc["P3", "n_transactions"] == 0

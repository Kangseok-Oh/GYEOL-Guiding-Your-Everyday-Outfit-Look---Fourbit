"""상품 카탈로그. 검색 결과에 상품명·가격을, 재랭킹 입력에 카테고리·등록일을 붙일 때 쓴다.

paths.products 파일이 있으면 읽고, 없으면(A의 데이터 고정 전) 스키마에 맞는 샘플 상품을 만든다.
"""

import logging
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.common.config import get_path
from src.common.seed import make_rng
from src.contracts.schemas import Product

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")
SAMPLE_SIZE = 200
SAMPLE_REFERENCE_TIME = datetime(2026, 11, 1, tzinfo=KST)  # 샘플 등록일의 기준 시각

_SAMPLE_CATEGORIES = {
    "상의": {
        "니트": ["라운드넥", "브이넥"],
        "티셔츠": ["반팔", "긴팔"],
        "셔츠": ["옥스포드", "린넨"],
    },
    "하의": {"청바지": ["슬림", "와이드"], "슬랙스": ["스트레이트", "테이퍼드"]},
    "아우터": {"코트": ["롱", "하프"], "패딩": ["숏", "롱"], "자켓": ["데님", "블레이저"]},
}
_SAMPLE_COLORS = ["검정", "흰색", "회색", "네이비", "베이지", "카키"]


class Catalog:
    def __init__(self, products: Iterable[Product]) -> None:
        self._by_id = {p.product_id: p for p in products}
        if not self._by_id:
            raise ValueError("카탈로그가 비어 있다.")

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, product_id: object) -> bool:
        return product_id in self._by_id

    def get(self, product_id: str) -> Product:
        return self._by_id[product_id]

    def all(self) -> list[Product]:
        return list(self._by_id.values())


def load_catalog(config: dict[str, Any]) -> Catalog:
    path = get_path("products", config)
    if path.exists():
        df = pd.read_parquet(path)
        logger.info("상품 카탈로그 로딩: %s (%d건)", path, len(df))
        return Catalog(Product.model_validate(row) for row in df.to_dict("records"))
    logger.warning("%s 가 없어 샘플 상품 %d건으로 대체한다.", path, SAMPLE_SIZE)
    return Catalog(sample_products(SAMPLE_SIZE))


def sample_products(n: int) -> list[Product]:
    """스키마에 맞는 결정적 샘플 상품. 일부는 등록 7일 이내 신규 상품이다."""
    rng = make_rng("serving.sample_catalog")
    tree = [(l1, l2, l3) for l1, l2s in _SAMPLE_CATEGORIES.items() for l2, l3s in l2s.items()
            for l3 in l3s]  # fmt: skip
    products = []
    for i in range(n):
        l1, l2, l3 = tree[int(rng.integers(len(tree)))]
        color = _SAMPLE_COLORS[int(rng.integers(len(_SAMPLE_COLORS)))]
        products.append(
            Product(
                product_id=f"P{i + 1:06d}",
                name_ko=f"{color} {l3} {l2}",
                name_en=f"sample {i + 1}",
                desc_ko=f"{l1} > {l2} > {l3} 샘플 상품",
                category_l1=l1,
                category_l2=l2,
                category_l3=l3,
                color=color,
                price=int(rng.integers(100, 1500)) * 100,
                image_path=f"raw/images/sample/{i + 1:06d}.jpg",
                registered_at=SAMPLE_REFERENCE_TIME - timedelta(days=int(rng.integers(0, 90))),
            )
        )
    return products

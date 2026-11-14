"""B 검색 테스트셋 생성 테스트."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from src.common.config import get_config
from src.contracts.schemas import Product
from src.search.queries import NATURAL_QUERIES, NaturalQuery
from src.search.testset import (
    SearchTestsetSettings,
    assign_split,
    attribute_groups,
    augment_query_image,
    build_testset,
    load_testset,
    natural_relevant,
    paraphrase_text,
    save_testset,
)
from src.serving.catalog import sample_products

SETTINGS = SearchTestsetSettings(
    valid_ratio=0.5,
    min_relevant=1,
    max_relevant_ratio=0.5,
    n_attribute=50,
    n_paraphrase=50,
    n_image=20,
    n_hybrid=20,
)


def _p(i: int, color: str, l2: str, l3: str, l1: str = "여성복") -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko=f"item {i}",
        name_en=f"item {i}",
        desc_ko="",
        category_l1=l1,
        category_l2=l2,
        category_l3=l3,
        color=color,
        price=10000,
        image_path=f"images/P{i}.jpg",
        registered_at=datetime(2026, 11, 1, tzinfo=ZoneInfo("Asia/Seoul")),
    )


PRODUCTS = [
    _p(1, "검은색", "상의", "스웨터"),
    _p(2, "검은색", "상의", "스웨터"),
    _p(3, "흰색", "상의", "스웨터"),
    _p(4, "검은색", "원피스류", "드레스"),
    _p(5, "흰색", "원피스류", "드레스", l1="남성복"),
    _p(6, "알 수 없음", "상의", "스웨터"),
    _p(7, "흰색", "상의", "그 외 상의"),
]


def _all_images(_: Product) -> bool:
    return True


def test_attribute_groups_are_exhaustive_and_skip_vague_values() -> None:
    groups = attribute_groups(PRODUCTS)
    assert groups[(None, "검은색", "스웨터")] == ["P1", "P2"]
    assert groups[(None, "검은색", "상의")] == ["P1", "P2"]
    assert ("여성복", "흰색", "드레스") not in groups
    assert ("남성복", "흰색", "드레스") in groups
    assert all("알 수 없음" not in key and "그 외 상의" not in key for key in groups)


def test_natural_relevant_needs_every_category_and_color() -> None:
    q = NaturalQuery("검은 니트", (frozenset({"스웨터"}),), frozenset({"검은색"}))
    assert natural_relevant(q, PRODUCTS) == ["P1", "P2"]
    q2 = NaturalQuery("남자 원피스", (frozenset({"드레스"}), frozenset({"남성복"})))
    assert natural_relevant(q2, PRODUCTS) == ["P5"]


def test_paraphrase_changes_words_but_not_meaning() -> None:
    rng = np.random.default_rng(0)
    text = paraphrase_text((None, "검은색", "스웨터"), rng)
    assert text is not None
    assert "검은색" not in text and "스웨터" not in text
    assert paraphrase_text((None, "투명", "물병"), rng) is None


def test_equivalent_categories_count_as_relevant() -> None:
    # H&M 매핑의 '원피스'(슬립 드레스)는 드레스를 찾는 검색어의 정답에도 들어간다
    products = [*PRODUCTS, _p(8, "검은색", "란제리/타이츠", "원피스")]
    groups = attribute_groups(products)
    assert groups[(None, "검은색", "드레스")] == ["P4", "P8"]
    assert groups[(None, "검은색", "원피스")] == ["P8"]
    q = NaturalQuery("검은 원피스", (frozenset({"드레스"}),), frozenset({"검은색"}))
    assert natural_relevant(q, products) == ["P4", "P8"]


def test_paraphrase_skips_synonym_that_names_another_category() -> None:
    rng = np.random.default_rng(0)
    key = (None, "투명", "구두")
    assert paraphrase_text(key, rng) is not None
    # 동의어가 모두 카탈로그의 다른 카테고리 이름이면 바꿀 수 없다
    assert paraphrase_text(key, rng, frozenset({"구두", "펌프스", "하이힐"})) is None
    # 같은 상품군(CATEGORY_EQUIVALENTS)이면 카테고리 이름이어도 동의어로 쓴다
    text = paraphrase_text((None, "투명", "드레스"), rng, frozenset({"드레스", "원피스"}))
    assert text == "투명 원피스"


def test_natural_queries_have_no_attribute_only_conditions() -> None:
    # 카테고리가 아닌 속성("롱", "반팔")으로는 정답을 정할 수 없어 자연어 검색어에 쓰지 않는다
    words = {c for q in NATURAL_QUERIES for s in q.categories for c in s}
    assert not words & {"롱", "숏", "데님", "와이드", "린넨", "브이넥", "반팔"}


def test_build_testset_relevance_matches_rules() -> None:
    queries = build_testset(PRODUCTS, SETTINGS, _all_images, seed=42)
    by_id = {p.product_id: p for p in PRODUCTS}
    kinds = {q.kind for q in queries}
    assert {"attribute", "paraphrase", "image", "hybrid"} <= kinds
    for q in queries:
        assert q.relevant_ids
        if q.kind == "image":
            assert q.relevant_ids == (q.image_product_id,) and q.text is None
        if q.kind == "hybrid":
            assert q.image_product_id is not None and q.text is not None
            source = by_id[q.image_product_id]
            assert source.color != q.text
            assert all(by_id[r].color == q.text for r in q.relevant_ids)
            assert all(by_id[r].category_l3 == source.category_l3 for r in q.relevant_ids)


def test_build_testset_is_deterministic_and_ids_unique() -> None:
    a = build_testset(PRODUCTS, SETTINGS, _all_images, seed=42)
    b = build_testset(PRODUCTS, SETTINGS, _all_images, seed=42)
    assert a == b
    assert len({q.query_id for q in a}) == len(a)


def test_same_condition_lands_in_same_split() -> None:
    queries = build_testset(PRODUCTS, SETTINGS, _all_images, seed=42)
    by_text = {q.text: q.split for q in queries if q.kind == "attribute"}
    assert by_text["여성복 검은색 스웨터"] == by_text["검은색 스웨터"]
    sample = build_testset(sample_products(200), SETTINGS, _all_images, seed=42)
    assert {q.split for q in sample} == {"valid", "test"}


def test_assign_split_ratio() -> None:
    splits = [assign_split(f"k{i}", 42, 0.5) for i in range(2000)]
    assert 0.45 < splits.count("valid") / len(splits) < 0.55


def test_too_broad_queries_are_dropped() -> None:
    narrow = SearchTestsetSettings(**{**SETTINGS.__dict__, "max_relevant_ratio": 0.0})
    queries = build_testset(PRODUCTS, narrow, _all_images, seed=42)
    assert all(len(q.relevant_ids) <= 1 for q in queries)


def test_no_images_means_no_image_queries() -> None:
    queries = build_testset(PRODUCTS, SETTINGS, lambda p: False, seed=42)
    assert not any(q.kind in ("image", "hybrid") for q in queries)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    queries = build_testset(PRODUCTS, SETTINGS, _all_images, seed=42)
    path = tmp_path / "testset.parquet"
    save_testset(queries, path)
    assert load_testset(path) == queries


def test_augment_query_image_keeps_size() -> None:
    image = Image.new("RGB", (64, 48), (200, 10, 10))
    out = augment_query_image(image, np.random.default_rng(0))
    assert out.size == (64, 48) and out.mode == "RGB"


def test_settings_from_config() -> None:
    settings = SearchTestsetSettings.from_config(get_config())
    assert 0 < settings.valid_ratio < 1
    assert settings.n_attribute > 0

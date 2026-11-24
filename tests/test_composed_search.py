import numpy as np
import pandas as pd
import pytest

from src.search.composed import Vocabulary, parse_modification, resolve_target
from src.search.composed_testset import (
    ComposedQuery,
    ComposedSettings,
    build_composed_testset,
    gain_map,
    gains,
    hue_and_tone,
    product_attributes,
    with_josa,
)

SETTINGS = ComposedSettings(
    valid_ratio=0.5,
    per_type=5,
    partial_min_matches=2,
    price_ratio=0.7,
    category_swaps=(("바지", "반바지"),),
    sleeve_categories=frozenset({"티셔츠"}),
    hood_categories=frozenset({"스웨터"}),
)


def _products(rows: list[tuple]) -> pd.DataFrame:
    cols = [
        "product_id",
        "image_path",
        "color",
        "category_l3",
        "category_l1",
        "name_ko",
        "desc_ko",
        "price",
    ]
    return pd.DataFrame(rows, columns=cols)


CATALOG = _products(
    [
        # 참조: 검은색 여성 긴팔 티셔츠 (디자인 0100001)
        (
            "P1",
            "images/010/0100001001.jpg",
            "검은색",
            "티셔츠",
            "여성복",
            "티",
            "긴 소매 티셔츠",
            20000,
        ),
        # 같은 디자인의 빨간색 → 3점
        (
            "P2",
            "images/010/0100001002.jpg",
            "빨간색",
            "티셔츠",
            "여성복",
            "티",
            "긴 소매 티셔츠",
            20000,
        ),
        # 다른 디자인, 나머지 속성 모두 같음 → 2점
        ("P3", "images/010/0100002001.jpg", "빨간색", "티셔츠", "여성복", "티", "긴 소매", 15000),
        # 빨간색이지만 반팔 (종류·대상은 같음) → 1점
        ("P4", "images/010/0100003001.jpg", "빨간색", "티셔츠", "여성복", "티", "짧은 소매", 9000),
        # 빨간색이지만 종류·대상·소매가 다름 (후드 없음끼리는 같다고 세지 않음) → 0점
        ("P5", "images/010/0100004001.jpg", "빨간색", "바지", "남성복", "바지", "바지", 30000),
        # 색이 다름 → 0점
        ("P6", "images/010/0100005001.jpg", "흰색", "티셔츠", "여성복", "티", "긴 소매", 20000),
        # 후드 스웨터, 어두운 파란색
        (
            "P7",
            "images/010/0100006001.jpg",
            "어두운 파란색",
            "스웨터",
            "남성복",
            "후드 스웨터",
            "후드",
            25000,
        ),
        (
            "P8",
            "images/010/0100006002.jpg",
            "연한 파란색",
            "스웨터",
            "남성복",
            "스웨터",
            "후드",
            25000,
        ),
    ]
)


def test_hue_and_tone() -> None:
    assert hue_and_tone("어두운 파란색") == ("파란색", "어두운")
    assert hue_and_tone("연한 분홍색") == ("분홍색", "연한")
    assert hue_and_tone("빨간색") == ("빨간색", "기본")
    assert hue_and_tone("그 외 노란색") == ("노란색", "기본")


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("빨간색", "빨간색으로"),
        ("반바지", "반바지로"),
        ("셔츠", "셔츠로"),
        ("가디건", "가디건으로"),
        ("레드", "레드로"),
    ],
)
def test_with_josa(word: str, expected: str) -> None:
    assert with_josa(word) == expected


def test_product_attributes() -> None:
    attrs = product_attributes(CATALOG)
    assert attrs.loc["P1", "design"] == "0100001"
    assert attrs.loc["P1", "sleeve"] == "긴"
    assert attrs.loc["P4", "sleeve"] == "짧은"
    assert pd.isna(attrs.loc["P5", "sleeve"])
    assert attrs.loc["P7", "hood"] and not attrs.loc["P1", "hood"]
    assert attrs.loc["P1", "audience"] == "여성"
    assert (attrs.loc["P7", "hue"], attrs.loc["P7", "tone"]) == ("파란색", "어두운")


def test_gains_follow_agreed_grades() -> None:
    attrs = product_attributes(CATALOG)
    q = ComposedQuery("q", "valid", "color", "P1", "빨간색으로", {"color": "빨간색"})
    g = dict(zip(attrs.index, gains(q, attrs, SETTINGS), strict=True))
    assert g == {"P1": 0, "P2": 3, "P3": 2, "P4": 1, "P5": 0, "P6": 0, "P7": 0, "P8": 0}


def test_gains_tone_and_price() -> None:
    attrs = product_attributes(CATALOG)
    tone = ComposedQuery(
        "t", "valid", "tone", "P7", "더 밝은 색으로", {"hue": "파란색", "tone_above": "어두운"}
    )
    g = dict(zip(attrs.index, gains(tone, attrs, SETTINGS), strict=True))
    assert g["P8"] == 3 and g["P7"] == 0
    price = ComposedQuery("p", "valid", "price", "P1", "더 저렴한 걸로", {"max_price": 14000})
    g = dict(zip(attrs.index, gains(price, attrs, SETTINGS), strict=True))
    assert g["P4"] == 1  # 9,000원, 반팔이라 소매만 다름
    assert g["P3"] == 0  # 15,000원은 기준보다 비쌈


def test_gain_map_keeps_ranked_and_ideal_items() -> None:
    ids = np.array(["a", "b", "c", "d"])
    g = np.array([0.0, 3.0, 1.0, 2.0], dtype=np.float32)
    m = gain_map(["c", "a"], g, ids, 2)
    assert m == {"b": 3.0, "d": 2.0, "c": 1.0}


def test_build_testset_splits_by_design_and_caps() -> None:
    attrs = product_attributes(CATALOG)
    queries = build_composed_testset(attrs, SETTINGS)
    assert queries, "질의가 하나 이상 만들어져야 한다"
    for kind in {q.kind for q in queries}:
        for split in ("valid", "test"):
            assert sum(q.kind == kind and q.split == split for q in queries) <= SETTINGS.per_type
    design_split: dict[str, str] = {}
    for q in queries:
        d = attrs.loc[q.ref_id, "design"]
        assert design_split.setdefault(d, q.split) == q.split
        assert (gains(q, attrs, SETTINGS) >= 2).any()


VOCAB = Vocabulary.from_catalog(
    ["검은색", "빨간색", "연한 분홍색", "분홍색", "흰색"],
    ["바지", "반바지", "드레스", "치마", "후드", "티셔츠"],
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("빨간색, 반팔로", {"color": "빨간색", "sleeve": "짧은"}),
        ("레드로", {"color": "빨간색"}),
        ("연한 분홍색으로", {"color": "연한 분홍색"}),
        ("반바지로", {"category": "반바지"}),
        ("원피스 말고 치마로", {"category": "치마"}),
        ("후드 달린 걸로", {"hood": True}),
        ("남성용으로", {"audience": "남성"}),
        ("더 밝은 색으로", {"tone": "밝게"}),
        ("더 저렴한 걸로", {"cheaper": True}),
        ("민소매로", {"sleeve": "없음"}),
    ],
)
def test_parse_modification(text: str, expected: dict) -> None:
    assert parse_modification(text, VOCAB) == expected


def test_resolve_target_uses_anchor() -> None:
    anchor = {"color": "어두운 파란색", "price": 20000}
    assert resolve_target({"tone": "밝게"}, anchor, 0.7) == {
        "hue": "파란색",
        "tone_above": "어두운",
    }
    assert resolve_target({"cheaper": True, "sleeve": "긴"}, anchor, 0.7) == {
        "sleeve": "긴",
        "max_price": 14000,
    }

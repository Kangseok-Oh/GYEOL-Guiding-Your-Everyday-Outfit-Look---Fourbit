"""DeepFM MVP attribute encoder: vocabularies, hierarchy, OOV, price, state, TRAIN-only fit."""

import json
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from src.contracts.schemas import Persona, Product, User
from src.recommendation.ranking.features import (
    CATEGORICAL_FIELDS,
    MISSING_INDEX,
    AttributeEncoder,
)

NOW = datetime(2026, 11, 1, tzinfo=UTC)
COL = {field: i for i, field in enumerate(CATEGORICAL_FIELDS)}


def _product_fields(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "product_id": "P1",
        "name_ko": "이름",
        "name_en": "name",
        "desc_ko": "설명",
        "category_l1": "상의",
        "category_l2": "티셔츠",
        "category_l3": "반팔",
        "color": "검정",
        "price": 10000,
        "image_path": "raw/images/1.jpg",
        "registered_at": NOW,
    }
    fields.update(overrides)
    return fields


def product(**overrides: Any) -> Product:
    return Product(**_product_fields(**overrides))


def raw_product(**overrides: Any) -> Product:
    """Bypasses schema validation to simulate corrupt upstream data."""
    return Product.model_construct(**_product_fields(**overrides))


def user(age: str = "20s", gender: str = "F", persona: Persona = Persona.PRAGMATIST) -> User:
    return User(user_id="U1", age_group=age, gender=gender, signup_at=NOW, persona=persona)  # type: ignore[arg-type]


TRAIN = [
    (user("20s", "F"), product(color="검정", price=10000)),
    (
        user("30s", "M"),
        product(
            category_l1="하의", category_l2="바지", category_l3="청바지", color="파랑", price=40000
        ),
    ),
    (user("20s", "M"), product(category_l2="셔츠", category_l3="긴팔", color="흰색", price=25000)),
]


def test_field_order_is_fixed() -> None:
    assert CATEGORICAL_FIELDS == (
        "category_l1", "category_l2", "category_l3", "color", "age_group", "gender",
    )  # fmt: skip
    encoder = AttributeEncoder.fit(TRAIN)
    assert list(encoder.field_sizes) == list(CATEGORICAL_FIELDS)
    assert encoder.to_state()["fields"] == list(CATEGORICAL_FIELDS)
    assert encoder.encode(TRAIN).indices.shape == (3, len(CATEGORICAL_FIELDS))


def test_vocabularies_are_sorted_and_independent_of_row_order() -> None:
    a = AttributeEncoder.fit(TRAIN)
    b = AttributeEncoder.fit(list(reversed(TRAIN)) + TRAIN)  # order and repeats differ
    assert a.to_state()["vocabularies"] == b.to_state()["vocabularies"]
    vocab = a.to_state()["vocabularies"]
    assert vocab["color"] == [["검정"], ["파랑"], ["흰색"]]
    assert vocab["age_group"] == [["20s"], ["30s"]]
    assert vocab["gender"] == [["F"], ["M"]]
    assert a.field_sizes["color"] == 4  # 3 values + missing index 0
    encoded = a.encode([TRAIN[0]]).indices[0]
    assert encoded[COL["color"]] == 1 and encoded[COL["gender"]] == 1
    assert (a.encode(TRAIN).indices >= 1).all()  # every TRAIN value is known


def test_hierarchical_categories_use_parent_path() -> None:
    rows = [
        (user(), product(category_l1="여성", category_l2="상의", category_l3="기본")),
        (user(), product(category_l1="남성", category_l2="상의", category_l3="기본")),
    ]
    encoder = AttributeEncoder.fit(rows)
    vocab = encoder.to_state()["vocabularies"]
    assert vocab["category_l2"] == [["남성", "상의"], ["여성", "상의"]]
    assert vocab["category_l3"] == [["남성", "상의", "기본"], ["여성", "상의", "기본"]]
    indices = encoder.encode(rows).indices
    for field in ("category_l1", "category_l2", "category_l3"):
        assert indices[0, COL[field]] != indices[1, COL[field]]

    # A known child name under an unseen parent is out of vocabulary.
    unseen_parent = product(category_l1="아동", category_l2="상의", category_l3="기본")
    row = encoder.encode([(user(), unseen_parent)]).indices[0]
    assert row[COL["category_l1"]] == row[COL["category_l2"]] == row[COL["category_l3"]] == 0

    # A missing ancestor makes descendants missing too.
    no_l1 = product(category_l1="", category_l2="상의", category_l3="기본")
    row = encoder.encode([(user(), no_l1)]).indices[0]
    assert row[COL["category_l2"]] == row[COL["category_l3"]] == MISSING_INDEX
    assert encoder.fit([(user(), no_l1)]).field_sizes["category_l3"] == 1


def test_oov_and_missing_values_map_to_zero_per_field() -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    known = encoder.encode([TRAIN[0]]).indices[0]

    unseen_color = encoder.encode([(TRAIN[0][0], product(color="보라"))]).indices[0]
    assert unseen_color[COL["color"]] == MISSING_INDEX
    others = [i for f, i in COL.items() if f != "color"]
    assert (unseen_color[others] == known[others]).all()

    for blank in ("", "   "):
        row = encoder.encode([(TRAIN[0][0], product(color=blank))]).indices[0]
        assert row[COL["color"]] == MISSING_INDEX

    # Surrounding whitespace is not a new value.
    padded = encoder.encode([(TRAIN[0][0], product(color=" 검정 "))]).indices[0]
    assert padded[COL["color"]] == known[COL["color"]]

    unknown_user = encoder.encode([(None, TRAIN[0][1])]).indices[0]
    assert unknown_user[COL["age_group"]] == unknown_user[COL["gender"]] == MISSING_INDEX
    assert unknown_user[COL["color"]] == known[COL["color"]]

    unseen_age = encoder.encode([(user("50s+", "F"), TRAIN[0][1])]).indices[0]
    assert unseen_age[COL["age_group"]] == MISSING_INDEX
    assert unseen_age[COL["gender"]] == known[COL["gender"]]


def test_persona_and_ids_do_not_affect_encoding() -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    a = encoder.encode([(user(persona=Persona.PRAGMATIST), product(product_id="P1"))])
    b = encoder.encode([(user(persona=Persona.TRENDSETTER), product(product_id="P999"))])
    assert np.array_equal(a.indices, b.indices) and np.array_equal(a.price, b.price)


def test_price_is_log1p_standardized_with_train_statistics() -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    logs = np.log1p(np.array([10000, 40000, 25000], dtype=np.float64))
    state = encoder.to_state()
    assert state["price_mean"] == pytest.approx(logs.mean())
    assert state["price_scale"] == pytest.approx(logs.std())
    price = encoder.encode([(None, product(price=12345))]).price
    assert price.dtype == np.float32
    assert price[0] == pytest.approx((math.log1p(12345) - logs.mean()) / logs.std(), rel=1e-6)
    assert encoder.encode(TRAIN).price.mean() == pytest.approx(0.0, abs=1e-6)


def test_constant_or_single_price_uses_unit_scale() -> None:
    encoder = AttributeEncoder.fit([(None, product(price=5000)), (None, product(price=5000))])
    assert encoder.to_state()["price_scale"] == 1.0
    assert encoder.encode([(None, product(price=5000))]).price[0] == 0.0
    assert AttributeEncoder.fit([(None, product(price=0))]).to_state()["price_scale"] == 1.0


@pytest.mark.parametrize("bad", [-1, -0.5, float("nan"), float("inf"), float("-inf"), True, "100"])
def test_invalid_price_is_rejected_at_fit_and_encode(bad: object) -> None:
    with pytest.raises(ValueError):
        AttributeEncoder.fit([(None, raw_product(price=bad))])
    encoder = AttributeEncoder.fit(TRAIN)
    with pytest.raises(ValueError):
        encoder.encode([(None, raw_product(price=bad))])


@pytest.mark.parametrize("extreme", [0, 10**18, 10**400, 1.7e308, np.int64(2**62), 1e-300])
def test_extreme_prices_give_finite_float32(extreme: object) -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    price = encoder.encode([(None, raw_product(price=extreme))]).price
    assert price.dtype == np.float32 and np.isfinite(price).all()
    fitted = AttributeEncoder.fit([(None, raw_product(price=extreme)), *TRAIN])
    assert np.isfinite(fitted.encode(TRAIN).price).all()


def test_tiny_restored_scale_is_clipped_to_finite_float32() -> None:
    state = AttributeEncoder.fit(TRAIN).to_state()
    state["price_scale"] = 1e-320  # valid (positive, finite) but would overflow float32
    encoder = AttributeEncoder.from_state(state)
    price = encoder.encode([(None, product(price=10**9))]).price
    assert np.isfinite(price).all() and price[0] == np.finfo(np.float32).max


def test_train_only_fitting_and_encoding_does_not_mutate_state() -> None:
    shoe = product(
        category_l1="신발", category_l2="운동화", category_l3="러닝화", color="빨강", price=990000
    )
    valid = [(user("40s", "F"), shoe)]
    encoder = AttributeEncoder.fit(TRAIN)
    before = encoder.to_state()
    encoded = encoder.encode(valid).indices[0]
    assert encoder.to_state() == before
    for field in ("category_l1", "category_l2", "category_l3", "color", "age_group"):
        assert encoded[COL[field]] == MISSING_INDEX  # VALID-only values are unknown
    assert before == AttributeEncoder.fit(TRAIN).to_state()
    assert before != AttributeEncoder.fit(TRAIN + valid).to_state()


def test_order_duplicates_and_empty_batches() -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    rows = [TRAIN[2], TRAIN[0], TRAIN[2]]
    batch = encoder.encode(rows)
    assert batch.indices.dtype == np.int64 and batch.price.dtype == np.float32
    assert np.array_equal(batch.indices[0], batch.indices[2])
    assert batch.price[0] == batch.price[2]
    singles = [encoder.encode([r]) for r in rows]
    assert np.array_equal(batch.indices, np.vstack([s.indices for s in singles]))

    empty = encoder.encode([])
    assert empty.indices.shape == (0, len(CATEGORICAL_FIELDS)) and empty.price.shape == (0,)
    assert empty.indices.dtype == np.int64 and empty.price.dtype == np.float32


def test_empty_fit_is_rejected() -> None:
    with pytest.raises(ValueError):
        AttributeEncoder.fit([])


def test_state_round_trips_through_json() -> None:
    encoder = AttributeEncoder.fit(TRAIN)
    restored = AttributeEncoder.from_state(json.loads(json.dumps(encoder.to_state())))
    assert restored.to_state() == encoder.to_state()
    probe = [*TRAIN, (None, product(color="보라", price=777))]
    a, b = encoder.encode(probe), restored.encode(probe)
    assert np.array_equal(a.indices, b.indices) and np.array_equal(a.price, b.price)

    # Mutating a returned state must not affect the encoder.
    state = encoder.to_state()
    state["vocabularies"]["color"].clear()
    assert encoder.field_sizes["color"] == 4


def _corrupt(change: str) -> dict[str, Any]:
    state = AttributeEncoder.fit(TRAIN).to_state()
    match change:
        case "field_order":
            state["fields"] = list(reversed(state["fields"]))
        case "duplicate":
            state["vocabularies"]["color"].append(["검정"])
        case "depth":
            state["vocabularies"]["category_l2"].append(["바지"])
        case "blank":
            state["vocabularies"]["color"].append([" "])
        case "zero_scale":
            state["price_scale"] = 0.0
        case "nan_mean":
            state["price_mean"] = float("nan")
        case "extra_key":
            state["persona"] = []
        case "missing_field":
            del state["vocabularies"]["gender"]
        case "version":
            state["format_version"] = 2
    return state


@pytest.mark.parametrize(
    "change",
    ["field_order", "duplicate", "depth", "blank", "zero_scale", "nan_mean", "extra_key",
     "missing_field", "version"],
)  # fmt: skip
def test_corrupt_state_is_rejected(change: str) -> None:
    with pytest.raises(ValueError):
        AttributeEncoder.from_state(_corrupt(change))

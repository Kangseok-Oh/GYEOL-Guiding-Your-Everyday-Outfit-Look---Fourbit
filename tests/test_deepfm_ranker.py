"""AttributeDeepFMRanker: Ranker contract, order, duplicates, fallbacks, persona, isolation."""

import builtins
import inspect
import io
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from src.common.seed import set_seed
from src.contracts.recommendation import Ranker, RankingContext, SessionState
from src.contracts.schemas import Persona, Product, User
from src.recommendation.ranking.features import CATEGORICAL_FIELDS, MISSING_INDEX, AttributeEncoder
from src.recommendation.ranking.model import DeepFM
from src.recommendation.ranking.ranker import NEUTRAL_PRICE, AttributeDeepFMRanker

NOW = datetime(2026, 11, 1, tzinfo=UTC)
COL = {field: i for i, field in enumerate(CATEGORICAL_FIELDS)}
CONTEXT = RankingContext(request_time=NOW, session=SessionState())
MISSING_ID = "P999"


def product(pid: str, l1: str, l2: str, l3: str, color: str, price: int) -> Product:
    return Product(
        product_id=pid, name_ko="이름", name_en="name", desc_ko="설명",
        category_l1=l1, category_l2=l2, category_l3=l3, color=color, price=price,
        image_path=f"raw/images/{pid}.jpg", registered_at=NOW,
    )  # fmt: skip


def user(uid: str, age: str, gender: str, persona: Persona = Persona.PRAGMATIST) -> User:
    return User(user_id=uid, age_group=age, gender=gender, signup_at=NOW, persona=persona)  # type: ignore[arg-type]


P1 = product("P1", "상의", "티셔츠", "반팔", "검정", 10000)
P2 = product("P2", "하의", "바지", "청바지", "파랑", 40000)
P3 = product("P3", "상의", "셔츠", "긴팔", "흰색", 25000)
P4 = product("P4", "상의", "티셔츠", "반팔", "검정", 10000)  # not in TRAIN, same attributes as P1
P5 = product("P5", "하의", "바지", "청바지", "보라", 30000)  # not in TRAIN, color unseen in TRAIN
CATALOG = [P1, P2, P3, P4, P5]
BY_ID = {p.product_id: p for p in CATALOG}

U1 = user("U1", "20s", "F", Persona.TRENDSETTER)
U2 = user("U2", "30s", "M")
U3 = user("U3", "40s", "F")  # age_group unseen in TRAIN
USERS = [U1, U2, U3]
TRAIN = [
    (user("U101", "20s", "F"), P1),
    (user("U102", "30s", "M"), P2),
    (user("U103", "20s", "M"), P3),
]


def build_model(encoder: AttributeEncoder) -> DeepFM:
    """Seeded DeepFM with hand-set first-order weights so every catalog product differs."""
    set_seed(42)
    model = DeepFM(encoder.field_sizes)
    with torch.no_grad():
        for field, step in [("color", 0.4), ("category_l1", -0.7), ("age_group", 0.5),
                            ("gender", -0.3), ("category_l3", 0.2)]:  # fmt: skip
            table = cast(torch.nn.Embedding, model.linear_tables[COL[field]])
            table.weight[:, 0] = torch.arange(table.num_embeddings, dtype=torch.float32) * step
        model.price_weight.fill_(0.25)
    return model


@pytest.fixture
def encoder() -> AttributeEncoder:
    return AttributeEncoder.fit(TRAIN)


@pytest.fixture
def model(encoder: AttributeEncoder) -> DeepFM:
    return build_model(encoder)


@pytest.fixture
def ranker(encoder: AttributeEncoder, model: DeepFM) -> AttributeDeepFMRanker:
    return AttributeDeepFMRanker(encoder, model, CATALOG, USERS)


def _sigmoid(logits: torch.Tensor) -> list[float]:
    return [float(v) for v in torch.sigmoid(logits.double()).tolist()]


def reference(
    encoder: AttributeEncoder, model: DeepFM, u: User | None, ids: Sequence[str]
) -> list[float]:
    """Direct encoder + model computation, one row at a time (no ranker code involved)."""
    out = []
    for pid in ids:
        if pid in BY_ID:
            batch = encoder.encode([(u, BY_ID[pid])])
            indices, price = batch.indices, batch.price
        else:
            user_part = encoder.encode([(u, P1)]).indices[0]
            indices = np.full((1, len(CATEGORICAL_FIELDS)), MISSING_INDEX, dtype=np.int64)
            for field in ("age_group", "gender"):
                indices[0, COL[field]] = user_part[COL[field]]
            price = np.array([NEUTRAL_PRICE], dtype=np.float32)
        with torch.no_grad():
            out += _sigmoid(model(torch.from_numpy(indices), torch.from_numpy(price)))
    return out


def test_satisfies_ranker_protocol_signature(ranker: AttributeDeepFMRanker) -> None:
    contract: Ranker = ranker  # mypy checks structural compatibility
    assert list(inspect.signature(contract.score).parameters) == [
        "user_id",
        "product_ids",
        "context",
    ]


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_input_returns_empty_list(
    ranker: AttributeDeepFMRanker, empty: Sequence[str]
) -> None:
    assert ranker.score("U1", empty, CONTEXT) == []


def test_scores_follow_input_order(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    ids = ["P3", "P1", "P5", "P2"]
    scores = ranker.score("U1", ids, CONTEXT)
    assert scores == pytest.approx(reference(encoder, model, U1, ids), rel=1e-6, abs=1e-9)
    assert len(set(scores)) == len(ids)  # distinguishable, so order is really checked
    assert sorted(scores) != scores and sorted(scores, reverse=True) != scores
    assert ranker.score("U1", ids[::-1], CONTEXT) == pytest.approx(scores[::-1], rel=1e-6)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 and math.isfinite(s) for s in scores)


def test_duplicates_are_preserved(ranker: AttributeDeepFMRanker) -> None:
    ids = ["P2", "P1", "P2", MISSING_ID, "P1", MISSING_ID]
    s = ranker.score("U2", ids, CONTEXT)
    assert len(s) == len(ids)
    assert s[0] == s[2] and s[1] == s[4] and s[3] == s[5]
    assert len({s[0], s[1], s[3]}) == 3


def test_unknown_user_uses_missing_user_indices(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    ids = ["P1", "P2", MISSING_ID]
    unknown = ranker.score("U77777", ids, CONTEXT)  # not in deps.users
    assert unknown == pytest.approx(reference(encoder, model, None, ids), rel=1e-6, abs=1e-9)
    assert unknown != pytest.approx(ranker.score("U1", ids, CONTEXT), rel=1e-6)
    # Known user with an age_group unseen in TRAIN: age is missing, gender still used.
    assert ranker.score("U3", ids, CONTEXT) == pytest.approx(
        reference(encoder, model, U3, ids), rel=1e-6, abs=1e-9
    )


def test_missing_catalog_id_uses_neutral_fallback(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    [missing] = ranker.score("U1", [MISSING_ID], CONTEXT)
    assert missing == pytest.approx(reference(encoder, model, U1, [MISSING_ID])[0], rel=1e-6)
    catalog = ranker.score("U1", [p.product_id for p in CATALOG], CONTEXT)
    assert all(missing != pytest.approx(s, rel=1e-6) for s in catalog)


def test_products_unseen_in_train_use_catalog_attributes(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    p1, p4, p5, missing = ranker.score("U2", ["P1", "P4", "P5", MISSING_ID], CONTEXT)
    assert p4 == p1  # identical attributes, ID never matters
    assert p5 == pytest.approx(reference(encoder, model, U2, ["P5"])[0], rel=1e-6)
    assert p5 != pytest.approx(missing, rel=1e-6)  # OOV color only; categories still used


def test_320_candidates_in_one_batched_inference(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    pool = [p.product_id for p in CATALOG] + [MISSING_ID, "P998"]
    ids = [pool[(i * 3) % len(pool)] for i in range(320)]
    calls: list[int] = []
    handle = model.register_forward_hook(lambda _m, args, _out: calls.append(args[0].shape[0]))
    try:
        start = time.perf_counter()
        scores = ranker.score("U1", ids, CONTEXT)
        elapsed_ms = (time.perf_counter() - start) * 1000  # informational only, not asserted
    finally:
        handle.remove()
    assert calls == [320]
    assert elapsed_ms >= 0.0
    expected = dict(zip(pool, reference(encoder, model, U1, pool), strict=True))
    assert scores == pytest.approx([expected[pid] for pid in ids], rel=1e-6, abs=1e-9)
    assert all(0.0 <= s <= 1.0 and math.isfinite(s) for s in scores)


class _PersonaTrap:
    """User-like profile whose persona access fails the test."""

    def __init__(self, base: User) -> None:
        self.user_id, self.age_group, self.gender = base.user_id, base.age_group, base.gender

    @property
    def persona(self) -> Persona:
        raise AssertionError("persona must never be read")


def test_persona_is_never_read_and_does_not_change_scores(
    encoder: AttributeEncoder, model: DeepFM
) -> None:
    ids = ["P1", "P2", "P3", MISSING_ID]
    trap = AttributeDeepFMRanker(encoder, model, CATALOG, cast(list[User], [_PersonaTrap(U1)]))
    scores = trap.score("U1", ids, CONTEXT)
    for persona in Persona:
        profile = U1.model_copy(update={"persona": persona})
        swapped = AttributeDeepFMRanker(encoder, model, CATALOG, [profile])
        assert swapped.score("U1", ids, CONTEXT) == scores


def test_repeated_calls_are_consistent_and_do_not_train(
    ranker: AttributeDeepFMRanker, encoder: AttributeEncoder, model: DeepFM
) -> None:
    state_before = encoder.to_state()
    params_before = {k: v.clone() for k, v in model.state_dict().items()}
    ids = ["P5", MISSING_ID, "P1", "P2", "P1"]
    first = ranker.score("U1", ids, CONTEXT)
    ranker.score("U2", ids, CONTEXT)  # a different user must not leak into cached rows
    assert ranker.score("U1", ids, CONTEXT) == first
    assert encoder.to_state() == state_before
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, params_before[name])
    assert all(p.grad is None for p in model.parameters())
    assert not model.training


def test_eval_mode_is_enforced(ranker: AttributeDeepFMRanker, model: DeepFM) -> None:
    expected = ranker.score("U1", ["P1", "P3"], CONTEXT)
    model.train()
    assert ranker.score("U1", ["P1", "P3"], CONTEXT) == expected
    assert not model.training


class _ForbiddenContext:
    def __getattribute__(self, name: str) -> Any:
        raise AssertionError(f"context.{name} must not be accessed in the MVP")


def test_no_context_feature_store_or_file_access(
    ranker: AttributeDeepFMRanker, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No FeatureStore (or any other data source) is a constructor dependency.
    params = list(inspect.signature(AttributeDeepFMRanker).parameters)
    assert params == ["encoder", "model", "products", "users"]

    def forbidden(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("score() must not open files")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    scores = ranker.score("U1", ["P1", MISSING_ID], cast(RankingContext, _ForbiddenContext()))
    assert len(scores) == 2


def test_invalid_construction_is_rejected(encoder: AttributeEncoder, model: DeepFM) -> None:
    other = AttributeEncoder.fit([*TRAIN, (U3, P5)])  # larger vocabularies
    with pytest.raises(ValueError, match="field sizes"):
        AttributeDeepFMRanker(other, model, CATALOG, USERS)
    with pytest.raises(ValueError, match="Product IDs must be unique"):
        AttributeDeepFMRanker(encoder, model, [P1, P1], USERS)
    with pytest.raises(ValueError, match="Duplicate user ID"):
        AttributeDeepFMRanker(encoder, model, CATALOG, [U1, U1])

"""Exact retrieval checks with hand-set vectors, independent of dataset access."""

from datetime import UTC, datetime

import pytest
import torch

from src.contracts.recommendation import Candidate, CandidateGenerator, SessionState
from src.contracts.schemas import Product
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.retrieval import InMemoryCandidateGenerator


def product(product_id: str) -> Product:
    return Product(
        product_id=product_id,
        name_ko="테스트",
        name_en="test",
        desc_ko="테스트 상품",
        category_l1="상의",
        category_l2="셔츠",
        category_l3="긴팔",
        color="흰색",
        price=1000,
        image_path="unused.jpg",
        registered_at=datetime(2026, 11, 1, tzinfo=UTC),
    )


@pytest.fixture
def model() -> TwoTowerModel:
    model = TwoTowerModel(num_users=2, num_items=4, embedding_dim=2).cpu()
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[1.0, 2.0], [-1.0, 0.0]]))
        model.item_embedding.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, 2.0]])
        )
    return model


def build(model: TwoTowerModel, ids: tuple[str, ...]) -> InMemoryCandidateGenerator:
    return InMemoryCandidateGenerator(
        model,
        {"U42": 0, "U7": 1},
        {"P30": 0, "P20": 1, "P99": 2, "P10": 3},
        [product(pid) for pid in ids],
    )


def test_ranking_uses_explicit_indices_and_model_dot_products(model: TwoTowerModel) -> None:
    # String suffixes, insertion order and catalog order all differ from table rows.
    generator: CandidateGenerator = build(model, ("P99", "P30", "P20", "P10"))
    results = generator.generate("U42", 4, SessionState())

    assert results == [
        Candidate(product_id="P10", score=4.0),
        Candidate(product_id="P20", score=4.0),
        Candidate(product_id="P30", score=1.0),
        Candidate(product_id="P99", score=-2.0),
    ]
    expected = model(torch.tensor([0, 0, 0, 0]), torch.tensor([3, 1, 0, 2]))
    assert [candidate.score for candidate in results] == expected.tolist()
    assert generator.generate("U7", 1, SessionState()) == [Candidate(product_id="P99", score=2)]


@pytest.mark.parametrize("n, expected", [(0, []), (-1, []), (1, ["P20"]), (9, ["P20", "P30"])])
def test_top_n(model: TwoTowerModel, n: int, expected: list[str]) -> None:
    results = build(model, ("P30", "P20")).generate("U42", n, SessionState())
    assert [candidate.product_id for candidate in results] == expected


def test_unknown_users_return_empty_even_with_clicks(model: TwoTowerModel) -> None:
    assert build(model, ("P20",)).generate("U999", 2, SessionState(recent_clicks=["P20"])) == []


def test_duplicate_catalog_ids_are_unique_before_top_n(model: TwoTowerModel) -> None:
    results = build(model, ("P20", "P20", "P30")).generate("U42", 2, SessionState())
    assert [candidate.product_id for candidate in results] == ["P20", "P30"]


def test_ties_are_repeatable_across_catalog_and_mapping_orders(model: TwoTowerModel) -> None:
    first = build(model, ("P20", "P10"))
    second = InMemoryCandidateGenerator(
        model, {"U42": 0}, {"P10": 3, "P20": 1}, [product("P10"), product("P20")]
    )
    expected = [Candidate(product_id="P10", score=4), Candidate(product_id="P20", score=4)]
    for _ in range(3):
        assert first.generate("U42", 2, SessionState()) == expected
        assert second.generate("U42", 2, SessionState()) == expected
        assert first.generate("U42", 1, SessionState()) == expected[:1]


def test_catalog_membership_requires_both_catalog_and_mapping(model: TwoTowerModel) -> None:
    # P10 has a high score but is absent from catalog; P88 has no model mapping.
    results = build(model, ("P30", "P88", "P99")).generate("U42", 10, SessionState())
    assert [candidate.product_id for candidate in results] == ["P30", "P99"]


@pytest.mark.parametrize("ids", [(), ("P88",)])
def test_empty_or_unmapped_catalog(model: TwoTowerModel, ids: tuple[str, ...]) -> None:
    assert build(model, ids).generate("U42", 10, SessionState()) == []


def test_invalid_catalog_id_is_rejected_at_construction(model: TwoTowerModel) -> None:
    invalid = product("P10").model_copy(update={"product_id": "invalid"})
    with pytest.raises(ValueError, match="pattern"):
        InMemoryCandidateGenerator(model, {"U42": 0}, {"P10": 3}, [invalid])


@pytest.mark.parametrize("index", [-1, 4, True, 0.5])
def test_invalid_item_indices_are_rejected(model: TwoTowerModel, index: int) -> None:
    with pytest.raises(ValueError, match="indices"):
        InMemoryCandidateGenerator(model, {"U42": 0}, {"P10": index}, [product("P10")])


def test_invalid_user_index_is_rejected(model: TwoTowerModel) -> None:
    with pytest.raises(ValueError, match="indices"):
        InMemoryCandidateGenerator(model, {"U42": 2}, {"P10": 3}, [product("P10")])


@pytest.mark.parametrize("tower", ["user", "item"])
def test_nonfinite_embeddings_are_rejected(model: TwoTowerModel, tower: str) -> None:
    with torch.no_grad():
        if tower == "user":
            model.user_embedding.weight[0, 0] = float("nan")
        else:
            model.item_embedding.weight[1, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build(model, ("P20",))


def test_cpu_snapshot_survives_model_and_input_mutation(model: TwoTowerModel) -> None:
    users = {"U42": 0}
    items = {"P20": 1}
    catalog = [product("P20")]
    generator = InMemoryCandidateGenerator(model, users, items, catalog)
    with torch.no_grad():
        model.user_embedding.weight.zero_()
        model.item_embedding.weight.zero_()
    users.clear()
    items.clear()
    catalog.clear()

    assert generator.generate("U42", 1, SessionState(recent_clicks=["P99"])) == [
        Candidate(product_id="P20", score=4)
    ]
    assert model.training  # Construction and retrieval do not change the caller's model mode.
    assert all(parameter.grad is None for parameter in model.parameters())


def test_nonfinite_dot_product_is_rejected(model: TwoTowerModel) -> None:
    with torch.no_grad():
        model.user_embedding.weight.fill_(1e30)
        model.item_embedding.weight.fill_(1e30)
    generator = build(model, ("P20",))
    with pytest.raises(ValueError, match="scores must be finite"):
        generator.generate("U42", 1, SessionState())

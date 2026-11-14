"""DeepFM architecture on synthetic tensors only: shapes, FM math, branches, validation."""

import itertools
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from src.contracts.schemas import Persona, Product, User
from src.recommendation.ranking.features import CATEGORICAL_FIELDS, AttributeEncoder
from src.recommendation.ranking.model import NUM_FIELDS, DeepFM, fm_interaction

SIZES = {
    "category_l1": 3,
    "category_l2": 4,
    "category_l3": 5,
    "color": 3,
    "age_group": 3,
    "gender": 2,
}
INDICES = torch.tensor([[1, 2, 3, 1, 2, 1], [2, 3, 4, 2, 1, 1], [0, 0, 0, 0, 0, 0]])
PRICE = torch.tensor([0.5, -1.25, 2.0])


def make(seed: int = 42, **kwargs: Any) -> DeepFM:
    torch.manual_seed(seed)
    return DeepFM(SIZES, **kwargs)


def _tables(model: DeepFM, name: str) -> list[nn.Embedding]:
    tables = [t for t in getattr(model, name) if isinstance(t, nn.Embedding)]
    assert len(tables) == len(CATEGORICAL_FIELDS)
    return tables


def test_defaults_and_output_shape() -> None:
    model = make()
    assert model.embedding_dim == 8 and model.hidden_layers == (32, 16)
    first = model.mlp[0]
    assert isinstance(first, nn.Linear) and first.in_features == NUM_FIELDS * 8
    assert [t.num_embeddings for t in _tables(model, "vector_tables")] == list(SIZES.values())
    out = model(INDICES, PRICE)
    assert out.shape == (3,) and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    empty = model(torch.zeros((0, 6), dtype=torch.long), torch.zeros(0))
    assert empty.shape == (0,)


def test_fm_matches_explicit_pairwise_sum() -> None:
    model = make(embedding_dim=2)
    with torch.no_grad():  # integer-valued weights make float32 results exact
        for f, table in enumerate(_tables(model, "vector_tables")):
            for row in range(1, table.num_embeddings):
                table.weight[row] = torch.tensor([float(f + row), float(row - f)])
        model.price_vector.copy_(torch.tensor([1.0, -2.0]))

    indices = INDICES[:2]
    price = torch.tensor([2.0, -1.0])
    tables = _tables(model, "vector_tables")
    for b in range(2):
        fields = [tables[f].weight[int(indices[b, f])].detach() for f in range(len(tables))]
        fields.append(price[b] * model.price_vector.detach())  # numeric field e = x * v_price
        expected = sum(
            float(torch.dot(fields[i], fields[j]))
            for i, j in itertools.combinations(range(NUM_FIELDS), 2)
        )
        assert float(model.parts(indices, price).fm[b].detach()) == expected

    vectors = model.field_vectors(indices, price)
    assert vectors.shape == (2, NUM_FIELDS, 2)
    explicit = torch.stack(
        [
            sum((v[i] * v[j]).sum() for i, j in itertools.combinations(range(NUM_FIELDS), 2))
            for v in vectors
        ]
    )
    assert torch.equal(fm_interaction(vectors), explicit)


def test_price_is_a_scaled_field_vector_and_linear_term() -> None:
    model = make()
    vectors = model.field_vectors(INDICES, PRICE)
    assert torch.equal(vectors[:, -1], PRICE.unsqueeze(1) * model.price_vector)

    # With every categorical field missing, only price remains: linear = w * x, FM = 0.
    missing = torch.zeros((2, 6), dtype=torch.long)
    parts = model.parts(missing, torch.tensor([0.0, 3.0]))
    assert torch.allclose(parts.linear, torch.tensor([0.0, 3.0]) * model.price_weight)
    assert torch.equal(parts.fm, torch.zeros(2))

    # With categorical values present, changing price changes every branch.
    low = model.parts(INDICES[:1], torch.tensor([0.0]))
    high = model.parts(INDICES[:1], torch.tensor([1.0]))
    for name in ("linear", "fm", "deep"):
        assert not torch.equal(getattr(low, name), getattr(high, name)), name


def test_missing_index_is_a_zero_padding_row() -> None:
    model = make()
    for table in [*_tables(model, "linear_tables"), *_tables(model, "vector_tables")]:
        assert torch.count_nonzero(table.weight[0]) == 0
    model(torch.zeros((2, 6), dtype=torch.long), torch.ones(2)).sum().backward()
    for table in _tables(model, "vector_tables"):
        assert table.weight.grad is not None and torch.count_nonzero(table.weight.grad) == 0


def test_branches_contribute_and_sum_to_logit() -> None:
    model = make()
    parts = model.parts(INDICES, PRICE)
    for name in ("linear", "fm", "deep"):
        assert torch.count_nonzero(getattr(parts, name)[:2]) == 2, name
    total = parts.bias + parts.linear + parts.fm + parts.deep
    assert torch.equal(model(INDICES, PRICE), total)


def _grads(model: DeepFM) -> dict[str, Tensor | None]:
    return {name: p.grad for name, p in model.named_parameters()}


@pytest.mark.parametrize("branch", ["linear", "fm", "deep"])
def test_each_branch_sends_gradients_to_its_parameters(branch: str) -> None:
    model = make()
    getattr(model.parts(INDICES, PRICE), branch).sum().backward()
    grads = _grads(model)

    def has_grad(prefix: str) -> bool:
        return any(
            g is not None and torch.count_nonzero(g) > 0
            for n, g in grads.items()
            if n.startswith(prefix)
        )

    expected = {
        "linear": {"linear_tables", "price_weight"},
        "fm": {"vector_tables", "price_vector"},
        "deep": {"vector_tables", "price_vector", "mlp"},  # shared vectors feed the MLP
    }[branch]
    for prefix in ("linear_tables", "price_weight", "vector_tables", "price_vector", "mlp"):
        assert has_grad(prefix) == (prefix in expected), (branch, prefix)


def test_full_logit_gives_gradients_to_every_parameter() -> None:
    model = make()
    model(INDICES, PRICE).sum().backward()
    for name, grad in _grads(model).items():
        assert grad is not None and torch.count_nonzero(grad) > 0, name


def test_eval_is_deterministic_and_seed_controls_initialization() -> None:
    a, b, c = make(42), make(42), make(7)
    assert all(
        torch.equal(x, y)
        for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )
    a.eval()
    b.eval()
    with torch.no_grad():
        first = a(INDICES, PRICE)
        assert torch.equal(first, a(INDICES, PRICE))
        assert torch.equal(first, b(INDICES, PRICE))
        assert not torch.equal(first, c.eval()(INDICES, PRICE))


def test_duplicates_and_float64_price() -> None:
    model = make().eval()
    rows = INDICES[[0, 1, 0]]
    out = model(rows, PRICE[[0, 1, 0]])
    assert out[0] == out[2]
    assert torch.allclose(model(INDICES, PRICE.double()), model(INDICES, PRICE))


@pytest.mark.parametrize(
    ("indices", "price", "message"),
    [
        (INDICES[0], PRICE, "shape"),
        (INDICES[:, :5], PRICE, "shape"),
        (INDICES.float(), PRICE, "int64"),
        (INDICES.int(), PRICE, "int64"),
        (INDICES, PRICE[:2], "price must have shape"),
        (INDICES, PRICE.unsqueeze(1), "price must have shape"),
        (INDICES, torch.tensor([1, 2, 3]), "floating"),
        (torch.tensor([[-1, 0, 0, 0, 0, 0]]), torch.zeros(1), "outside"),
        (torch.tensor([[0, 0, 0, 3, 0, 0]]), torch.zeros(1), "outside"),  # color size 3
        (torch.tensor([[0, 0, 0, 0, 0, 2]]), torch.zeros(1), "outside"),  # gender size 2
        (INDICES, torch.tensor([0.0, float("nan"), 1.0]), "finite"),
        (INDICES, torch.tensor([0.0, float("inf"), 1.0]), "finite"),
    ],
)
def test_invalid_inputs_raise_clear_errors(indices: Tensor, price: Tensor, message: str) -> None:
    model = make()
    with pytest.raises(ValueError, match=message):
        model(indices, price)


def test_nonfinite_logits_are_rejected() -> None:
    model = make()
    huge = torch.tensor([float(np.finfo(np.float32).max)] * 3)  # encoder's clip limit
    with pytest.raises(ValueError, match="nonfinite logits"):
        model(INDICES, huge)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"field_sizes": dict(reversed(list(SIZES.items())))},
        {"field_sizes": {**SIZES, "persona": 7}},
        {"field_sizes": {**SIZES, "color": 0}},
        {"embedding_dim": 0},
        {"hidden_layers": ()},
        {"hidden_layers": (32, 0)},
        {"init_std": 0.0},
        {"init_std": float("nan")},
    ],
)
def test_invalid_construction_is_rejected(kwargs: dict[str, Any]) -> None:
    sizes = kwargs.pop("field_sizes", SIZES)
    with pytest.raises(ValueError):
        DeepFM(sizes, **kwargs)


def test_one_optimizer_step_on_synthetic_data() -> None:
    model = make()
    generator = torch.Generator().manual_seed(0)
    n = 64
    indices = torch.stack(
        [torch.randint(0, s, (n,), generator=generator) for s in SIZES.values()], dim=1
    )
    price = torch.randn(n, generator=generator)
    labels = torch.randint(0, 2, (n,), generator=generator).float()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    loss = nn.functional.binary_cross_entropy_with_logits(model(indices, price), labels)
    torch.autograd.backward(loss)  # typed equivalent of loss.backward() for mypy --strict
    optimizer.step()

    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), name
        assert not torch.equal(param, before[name]), name


def test_accepts_attribute_encoder_output() -> None:
    now = datetime(2026, 11, 1, tzinfo=UTC)

    def product(color: str, price: int) -> Product:
        return Product(
            product_id="P1",
            name_ko="n",
            name_en="n",
            desc_ko="d",
            category_l1="상의",
            category_l2="티셔츠",
            category_l3="반팔",
            color=color,
            price=price,
            image_path="x.jpg",
            registered_at=now,
        )

    user = User(
        user_id="U1", age_group="20s", gender="F", signup_at=now, persona=Persona.PRAGMATIST
    )
    encoder = AttributeEncoder.fit([(user, product("검정", 10000)), (None, product("흰색", 30000))])
    batch = encoder.encode([(user, product("보라", 20000)), (None, product("검정", 10000))])

    torch.manual_seed(42)
    model = DeepFM(encoder.field_sizes).eval()
    out = model(torch.from_numpy(batch.indices), torch.from_numpy(batch.price))
    assert out.shape == (2,) and torch.isfinite(out).all()

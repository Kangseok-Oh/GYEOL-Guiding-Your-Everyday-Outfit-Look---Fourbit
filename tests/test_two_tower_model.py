"""Architecture checks using integer indices only; no training-data policy."""

import pytest
import torch

from src.common.seed import set_seed
from src.recommendation.candidate.model import TwoTowerModel


@pytest.fixture
def model() -> TwoTowerModel:
    set_seed()
    return TwoTowerModel(num_users=3, num_items=5, embedding_dim=4)


@pytest.mark.parametrize("batch_size", [0, 1, 3])
def test_forward_shapes_and_finite_cpu_scores(model: TwoTowerModel, batch_size: int) -> None:
    user_ids = torch.arange(batch_size, dtype=torch.long)
    item_ids = torch.arange(batch_size, dtype=torch.long)

    scores = model(user_ids, item_ids)

    assert model.user_embedding.weight.shape == (3, 4)
    assert model.item_embedding.weight.shape == (5, 4)
    assert model.user_embedding(user_ids).shape == (batch_size, 4)
    assert model.item_embedding(item_ids).shape == (batch_size, 4)
    assert scores.shape == (batch_size,)
    assert torch.isfinite(scores).all()
    assert scores.device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())


def test_forward_uses_dot_product_of_separate_towers(model: TwoTowerModel) -> None:
    with torch.no_grad():
        model.user_embedding.weight[0].copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        model.item_embedding.weight[0].copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
        model.item_embedding.weight[1].copy_(torch.tensor([-1.0, -2.0, -3.0, -4.0]))

    scores = model(torch.tensor([0, 0]), torch.tensor([0, 1]))

    torch.testing.assert_close(scores, torch.tensor([20.0, -30.0]))
    assert model.user_embedding.weight is not model.item_embedding.weight


def test_backward_reaches_both_embedding_tables(model: TwoTowerModel) -> None:
    # Fixed nonzero vectors make the expected gradients easy to check.
    with torch.no_grad():
        model.user_embedding.weight.fill_(1.0)
        model.item_embedding.weight.fill_(2.0)

    model(torch.tensor([0, 2]), torch.tensor([1, 4])).sum().backward()

    user_grad = model.user_embedding.weight.grad
    item_grad = model.item_embedding.weight.grad
    assert user_grad is not None
    assert item_grad is not None
    assert torch.isfinite(user_grad).all()
    assert torch.isfinite(item_grad).all()
    torch.testing.assert_close(user_grad[[0, 2]], torch.full((2, 4), 2.0))
    torch.testing.assert_close(item_grad[[1, 4]], torch.ones((2, 4)))
    torch.testing.assert_close(user_grad[1], torch.zeros(4))
    torch.testing.assert_close(item_grad[[0, 2, 3]], torch.zeros((3, 4)))


def test_shared_seed_reproduces_initialization() -> None:
    set_seed()
    first = TwoTowerModel(num_users=3, num_items=5, embedding_dim=4)
    set_seed()
    second = TwoTowerModel(num_users=3, num_items=5, embedding_dim=4)

    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True
    ):
        torch.testing.assert_close(first_parameter, second_parameter, rtol=0, atol=0)


@pytest.mark.parametrize("sizes", [(0, 5, 4), (3, -1, 4), (3, 5, 0)])
def test_rejects_nonpositive_sizes(sizes: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        TwoTowerModel(*sizes)


@pytest.mark.parametrize(
    ("user_ids", "item_ids"),
    [
        (torch.tensor([[0]]), torch.tensor([0])),
        (torch.tensor([0]), torch.tensor([[0]])),
        (torch.tensor(0), torch.tensor(0)),
        (torch.tensor([0, 1]), torch.tensor([0])),
    ],
)
def test_rejects_invalid_batch_shapes(
    model: TwoTowerModel, user_ids: torch.Tensor, item_ids: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match="batch"):
        model(user_ids, item_ids)

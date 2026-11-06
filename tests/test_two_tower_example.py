"""Learning checks for the fixed educational example, not real-data evaluation."""

import pytest
import torch

from src.common.seed import set_seed
from src.recommendation.candidate.example_train import EXAMPLE_PAIRS, ExampleResult, run_example
from src.recommendation.candidate.model import TwoTowerModel


@pytest.fixture(scope="module")
def trained() -> ExampleResult:
    return run_example(embedding_dim=4, learning_rate=0.05, steps=100)


def test_one_optimizer_step_updates_both_towers() -> None:
    set_seed()
    initial = TwoTowerModel(num_users=2, num_items=4, embedding_dim=4)
    result = run_example(embedding_dim=4, learning_rate=0.05, steps=1)

    assert not torch.equal(initial.user_embedding.weight, result.model.user_embedding.weight)
    assert not torch.equal(initial.item_embedding.weight, result.model.item_embedding.weight)


def test_training_reduces_loss_and_learns_each_users_preferences(trained: ExampleResult) -> None:
    assert 0 <= trained.final_loss < trained.initial_loss
    assert torch.isfinite(trained.scores).all()
    assert trained.scores.device.type == "cpu"
    assert not trained.scores.requires_grad
    assert all(parameter.device.type == "cpu" for parameter in trained.model.parameters())
    for user in (0, 1):
        positive = [j for j, (u, _, label) in enumerate(EXAMPLE_PAIRS) if u == user and label == 1]
        negative = [j for j, (u, _, label) in enumerate(EXAMPLE_PAIRS) if u == user and label == 0]
        assert trained.scores[positive].min() > trained.scores[negative].max()


def test_training_is_reproducible_with_project_seed(trained: ExampleResult) -> None:
    repeated = run_example(embedding_dim=4, learning_rate=0.05, steps=100)

    assert repeated.initial_loss == trained.initial_loss
    assert repeated.final_loss == trained.final_loss
    torch.testing.assert_close(repeated.scores, trained.scores, rtol=0, atol=0)
    for first, second in zip(trained.model.parameters(), repeated.model.parameters(), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("learning_rate", [0.0, -0.05, float("nan"), float("inf")])
def test_rejects_invalid_learning_rate(learning_rate: float) -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        run_example(embedding_dim=4, learning_rate=learning_rate, steps=1)


def test_requires_at_least_one_training_step() -> None:
    with pytest.raises(ValueError, match="steps"):
        run_example(embedding_dim=4, learning_rate=0.05, steps=0)

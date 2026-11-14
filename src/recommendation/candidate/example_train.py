"""Educational CPU smoke test; these eight pairs are not a production data format.

Run from the repository root, for example:
    PYTHONHASHSEED=42 python -m src.recommendation.candidate.example_train \
        --embedding-dim 4 --learning-rate 0.05 --steps 100

All pairs are used for both learning and inspection. This demonstrates fitting
known preferences, not generalization to new users/items or recommendation quality.
Experiment settings are explicit arguments, not production configuration defaults.
"""

import argparse
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.common.log import get_logger, setup_logging
from src.common.seed import get_seed, set_seed
from src.recommendation.candidate.model import TwoTowerModel

logger = get_logger(__name__)

# (user index, item index, likes=1/dislikes=0). Both users rate all four items.
EXAMPLE_PAIRS = (
    (0, 0, 1),
    (0, 1, 1),
    (0, 2, 0),
    (0, 3, 0),
    (1, 0, 0),
    (1, 1, 0),
    (1, 2, 1),
    (1, 3, 1),
)


@dataclass(frozen=True)
class ExampleResult:
    """In-memory results for inspecting this example; nothing is saved to disk."""

    model: TwoTowerModel
    initial_loss: float
    final_loss: float
    scores: Tensor  # Detached CPU logits, in EXAMPLE_PAIRS order.


def run_example(*, embedding_dim: int, learning_rate: float, steps: int) -> ExampleResult:
    """Fit the fixed toy preferences using the configured project seed and CPU."""
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")

    set_seed()
    model = TwoTowerModel(num_users=2, num_items=4, embedding_dim=embedding_dim).cpu()
    user_ids = torch.tensor([u for u, _, _ in EXAMPLE_PAIRS], dtype=torch.long, device="cpu")
    item_ids = torch.tensor([i for _, i, _ in EXAMPLE_PAIRS], dtype=torch.long, device="cpu")
    labels = torch.tensor(
        [label for _, _, label in EXAMPLE_PAIRS], dtype=torch.float32, device="cpu"
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    with torch.no_grad():
        initial_loss = float(criterion(model(user_ids, item_ids), labels).item())

    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(user_ids, item_ids), labels)
        loss.backward()
        optimizer.step()

    # Recompute after the final update rather than report the previous step's loss.
    model.eval()
    with torch.no_grad():
        scores: Tensor = model(user_ids, item_ids).detach().clone()
        final_loss = float(criterion(scores, labels).item())

    return ExampleResult(model, initial_loss, final_loss, scores)


def main() -> None:
    """Log the experiment settings, losses, and each user's labeled item scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dim", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    setup_logging()
    result = run_example(
        embedding_dim=args.embedding_dim, learning_rate=args.learning_rate, steps=args.steps
    )
    logger.info(
        "CPU toy experiment: seed=%d, embedding_dim=%d, learning_rate=%g, steps=%d",
        get_seed(),
        args.embedding_dim,
        args.learning_rate,
        args.steps,
    )
    logger.info("Initial loss=%.6f; final loss=%.6f", result.initial_loss, result.final_loss)
    for user in sorted({u for u, _, _ in EXAMPLE_PAIRS}):
        positives: list[tuple[int, float]] = []
        negatives: list[tuple[int, float]] = []
        for (u, item, label), score in zip(EXAMPLE_PAIRS, result.scores.tolist(), strict=True):
            if u == user:
                (positives if label else negatives).append((item, score))
        logger.info(
            "User %d: liked (item, score)=%s; disliked=%s; all liked scores higher=%s",
            user,
            positives,
            negatives,
            min(score for _, score in positives) > max(score for _, score in negatives),
        )


if __name__ == "__main__":
    main()

"""Minimal ID-based Two-Tower architecture, independent of data loading and serving."""

import torch
from torch import Tensor, nn


class TwoTowerModel(nn.Module):
    """Learn separate user and item vectors and score each pair by dot product.

    Inputs are matching one-dimensional batches of integer indices, not the
    project's string IDs. User indices must be in [0, num_users), and item
    indices in [0, num_items). Mapping string IDs to indices belongs to a future
    data-loading step.

    Each embedding table has shape [number_of_ids, embedding_dim]. Scores have
    shape [batch_size] and are raw similarities, not probabilities. Sizes are
    explicit constructor arguments so this architecture needs no config defaults.
    Call the shared seed utility before construction for repeatable initialization.
    """

    def __init__(self, num_users: int, num_items: int, embedding_dim: int) -> None:
        super().__init__()
        if num_users <= 0 or num_items <= 0 or embedding_dim <= 0:
            raise ValueError("num_users, num_items, and embedding_dim must be positive.")

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

    def forward(self, user_ids: Tensor, item_ids: Tensor) -> Tensor:
        """Score aligned user/item pairs on the device holding the model and inputs.

        Both inputs must have shape [batch_size] and an integer dtype supported
        by PyTorch embeddings (normally torch.long). Empty batches are supported.
        """
        if user_ids.ndim != 1 or item_ids.ndim != 1:
            raise ValueError("user_ids and item_ids must be one-dimensional batches.")
        if user_ids.shape != item_ids.shape:
            raise ValueError("user_ids and item_ids must have matching batch sizes.")

        user_vectors: Tensor = self.user_embedding(user_ids)
        item_vectors: Tensor = self.item_embedding(item_ids)
        # Multiply matching coordinates, then add them to get one score per pair.
        scores: Tensor = torch.sum(user_vectors * item_vectors, dim=-1)
        return scores

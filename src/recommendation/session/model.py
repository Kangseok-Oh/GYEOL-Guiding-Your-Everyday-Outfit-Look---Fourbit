"""Session GRU (Part C): per-click attribute embeddings -> nn.GRU -> next-cell logits.

Input:  clicks int64 [B, T, 4] (l1, cell, color, price_bucket; 0 = padding), right-
        padded; lengths int64 [B] (number of real clicks, >= 1 for forward()).
Output: final hidden state h [B, hidden_dim] (the session embedding) and logits over
        target cells [B, n_targets].

Click vector = concat of the 4 attribute embeddings (padding rows fixed at zero), then
a single-layer GRU. pack_padded_sequence makes the final state exactly the state after
the last real click, so padding never influences the output. Empty sessions are handled
by the SessionEncoder (zero vector / no interest), not by this module.
"""

from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.recommendation.session.features import INPUT_TABLES, PAD


class GRUOutput(NamedTuple):
    hidden: Tensor  # [B, hidden_dim]
    logits: Tensor  # [B, n_targets]


class SessionGRU(nn.Module):
    _limits: Tensor

    def __init__(
        self,
        table_sizes: Mapping[str, int],
        n_targets: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if tuple(table_sizes) != INPUT_TABLES:
            raise ValueError(f"table_sizes keys must be exactly {list(INPUT_TABLES)} in order.")
        if any(type(s) is not int or s < 1 for s in table_sizes.values()):
            raise ValueError("table sizes must be ints >= 1.")
        if n_targets < 1 or embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("n_targets, embedding_dim and hidden_dim must be >= 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.table_sizes = dict(table_sizes)
        self.n_targets = n_targets
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout = float(dropout)
        self.register_buffer("_limits", torch.tensor([table_sizes[t] for t in INPUT_TABLES]))
        self.embeddings = nn.ModuleList(
            nn.Embedding(table_sizes[t], embedding_dim, padding_idx=PAD) for t in INPUT_TABLES
        )
        self.gru = nn.GRU(len(INPUT_TABLES) * embedding_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_targets)

    def forward(self, clicks: Tensor, lengths: Tensor) -> GRUOutput:
        if clicks.ndim != 3 or clicks.shape[2] != len(INPUT_TABLES) or clicks.dtype != torch.long:
            raise ValueError(f"clicks must be int64 [B, T, {len(INPUT_TABLES)}].")
        if lengths.shape != (clicks.shape[0],) or (lengths < 1).any():
            raise ValueError("lengths must be [B] with every session length >= 1.")
        if (lengths > clicks.shape[1]).any():
            raise ValueError("lengths must not exceed the padded length T.")
        if (clicks < 0).any() or (clicks >= self._limits).any():
            raise ValueError("click indices are outside their table.")
        x = torch.cat([emb(clicks[..., i]) for i, emb in enumerate(self.embeddings)], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        hidden = h_n[-1]
        return GRUOutput(hidden=hidden, logits=self.head(self.drop(hidden)))

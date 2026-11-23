"""DeepFM v2 (Part C): linear + FM + DNN over single, multi-valued and dense fields.

Inputs (from features_v2):
    single:  int64 [B, S]     one index per single field (0 = missing / unknown)
    history: int64 [B, M, L]  multi-valued fields, 0 = padding; mean-pooled
    dense:   float [B, D]     standardized real-valued fields
    position: optional int64 [B] (1..max_position), TRAINING ONLY

logit = bias + linear + fm + deep (+ position bias while training)

- Embedding tables are per table name (features_v2.TABLES). Each single field uses
  its own table; each multi field uses the table of the candidate attribute it
  mirrors, so <hist_l3, category_l3> is a similarity in one space. Row 0 is a padding
  row fixed at zero with no gradient.
- Field vectors e_f [B, F, k] (F = S + M + D): single lookups, masked means of the
  multi-valued lookups (an empty history gives a zero vector), and x_d * v_d for dense.
- First order: per-field scalar weights (single: own Embedding(.,1); multi: own
  Embedding(.,1) mean-pooled; dense: w_d * x_d).
- FM second order: 0.5 * sum_k[(sum_f e_fk)^2 - sum_f e_fk^2] = sum_{f<g} <e_f, e_g>.
- Deep: MLP over the concatenated field vectors (F*k), ReLU + dropout, one output.
- Position bias: a separate scalar per logged position, added only when position is
  passed (training on biased impressions). Ranker.score never passes it, so scores
  are position-free (the same for every slot), as the slot is unknown at that time.
"""

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from src.recommendation.ranking.features_v2 import (
    DENSE_FIELDS,
    MISSING_INDEX,
    MULTI_FIELDS,
    SINGLE_FIELDS,
    TABLES,
)

NUM_FIELDS = len(SINGLE_FIELDS) + len(MULTI_FIELDS) + len(DENSE_FIELDS)


class DeepFMParts(NamedTuple):
    """Per-example contributions [B]; logit = bias + linear + fm + deep (+ position)."""

    bias: Tensor
    linear: Tensor
    fm: Tensor
    deep: Tensor
    position: Tensor


def fm_interaction(vectors: Tensor) -> Tensor:
    """Sum of pairwise dot products over fields: [B, F, k] -> [B]."""
    if vectors.ndim != 3:
        raise ValueError("FM input must have shape [batch, fields, embedding_dim].")
    square_of_sum = vectors.sum(dim=1).pow(2)
    sum_of_squares = vectors.pow(2).sum(dim=1)
    result: Tensor = 0.5 * (square_of_sum - sum_of_squares).sum(dim=1)
    return result


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over dim 2 of values [B, M, L, k] where mask [B, M, L] is true; empty -> 0."""
    weights = mask.to(values.dtype).unsqueeze(-1)
    total = (values * weights).sum(dim=2)
    count = weights.sum(dim=2).clamp_min(1.0)
    return total / count


class DeepFMV2(nn.Module):
    """Returns raw, uncalibrated logits [B]."""

    _single_limits: Tensor
    _multi_limits: Tensor

    def __init__(
        self,
        table_sizes: Mapping[str, int],
        embedding_dim: int,
        hidden_layers: Sequence[int],
        dropout: float = 0.0,
        max_position: int = 0,
        init_std: float = 0.01,
    ) -> None:
        super().__init__()
        if tuple(table_sizes) != TABLES:
            raise ValueError(f"table_sizes keys must be exactly {list(TABLES)} in order.")
        if any(type(s) is not int or s < 1 for s in table_sizes.values()):
            raise ValueError("Each table size must be an int >= 1 (including the missing row).")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive int.")
        hidden = tuple(hidden_layers)
        if not hidden or any(type(h) is not int or h <= 0 for h in hidden):
            raise ValueError("hidden_layers must be a nonempty sequence of positive ints.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if type(max_position) is not int or max_position < 0:
            raise ValueError("max_position must be an int >= 0 (0 = no position bias).")
        if not (math.isfinite(init_std) and init_std > 0):
            raise ValueError("init_std must be finite and positive.")

        self.table_sizes: dict[str, int] = dict(table_sizes)
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden
        self.dropout = float(dropout)
        self.max_position = max_position
        multi_tables = list(MULTI_FIELDS.values())
        self.register_buffer(
            "_single_limits", torch.tensor([table_sizes[t] for t in SINGLE_FIELDS])
        )
        self.register_buffer("_multi_limits", torch.tensor([table_sizes[t] for t in multi_tables]))

        def table(rows: int, dim: int) -> nn.Embedding:
            return nn.Embedding(rows, dim, padding_idx=MISSING_INDEX)

        self.vectors = nn.ModuleDict({t: table(table_sizes[t], embedding_dim) for t in TABLES})
        self.single_linear = nn.ModuleList(table(table_sizes[t], 1) for t in SINGLE_FIELDS)
        self.multi_linear = nn.ModuleList(table(table_sizes[t], 1) for t in multi_tables)
        self.dense_weight = nn.Parameter(torch.empty(len(DENSE_FIELDS)))
        self.dense_vectors = nn.Parameter(torch.empty(len(DENSE_FIELDS), embedding_dim))
        self.bias = nn.Parameter(torch.zeros(()))
        self.position_bias = nn.Embedding(max_position + 1, 1, padding_idx=0)

        layers: list[nn.Module] = []
        width = NUM_FIELDS * embedding_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

        with torch.no_grad():
            embeddings = [*self.vectors.values(), *self.single_linear, *self.multi_linear]
            for emb in embeddings:
                assert isinstance(emb, nn.Embedding)
                nn.init.normal_(emb.weight, std=init_std)
                emb.weight[MISSING_INDEX].zero_()
            nn.init.normal_(self.dense_weight, std=init_std)
            nn.init.normal_(self.dense_vectors, std=init_std)
            self.position_bias.weight.zero_()

    def _validate(self, single: Tensor, history: Tensor, dense: Tensor) -> None:
        b = single.shape[0]
        if single.ndim != 2 or single.shape[1] != len(SINGLE_FIELDS):
            raise ValueError(f"single must be [B, {len(SINGLE_FIELDS)}], got {tuple(single.shape)}")
        if history.ndim != 3 or history.shape[:2] != (b, len(MULTI_FIELDS)):
            raise ValueError(
                f"history must be [B, {len(MULTI_FIELDS)}, L], got {tuple(history.shape)}."
            )
        if dense.shape != (b, len(DENSE_FIELDS)) or not dense.is_floating_point():
            raise ValueError(f"dense must be float [B, {len(DENSE_FIELDS)}].")
        if single.dtype != torch.long or history.dtype != torch.long:
            raise ValueError("single and history indices must be torch.int64.")
        if (single < 0).any() or (single >= self._single_limits).any():
            raise ValueError("single indices are outside their table.")
        if (history < 0).any() or (history >= self._multi_limits.view(1, -1, 1)).any():
            raise ValueError("history indices are outside their table.")
        if not torch.isfinite(dense).all():
            raise ValueError("dense must be finite.")

    def field_vectors(self, single: Tensor, history: Tensor, dense: Tensor) -> Tensor:
        """Shared field vectors [B, F, k] used by both FM and the deep part."""
        single_vecs = [self.vectors[t](single[:, i]) for i, t in enumerate(SINGLE_FIELDS)]
        mask = history != MISSING_INDEX
        multi_vecs = [
            masked_mean(self.vectors[t](history[:, i]).unsqueeze(1), mask[:, i : i + 1])[:, 0]
            for i, t in enumerate(MULTI_FIELDS.values())
        ]
        dense_vecs = dense.unsqueeze(-1) * self.dense_vectors  # [B, D, k]
        return torch.cat(
            [torch.stack(single_vecs, dim=1), torch.stack(multi_vecs, dim=1), dense_vecs], dim=1
        )

    def parts(
        self, single: Tensor, history: Tensor, dense: Tensor, position: Tensor | None = None
    ) -> DeepFMParts:
        self._validate(single, history, dense)
        dense = dense.to(self.dense_weight.dtype)
        vectors = self.field_vectors(single, history, dense)
        mask = history != MISSING_INDEX
        linear = torch.stack(
            [emb(single[:, i]).squeeze(-1) for i, emb in enumerate(self.single_linear)], dim=1
        ).sum(dim=1)
        for i, emb in enumerate(self.multi_linear):
            pooled = masked_mean(emb(history[:, i]).unsqueeze(1), mask[:, i : i + 1])[:, 0, 0]
            linear = linear + pooled
        linear = linear + dense @ self.dense_weight
        fm = fm_interaction(vectors)
        deep = self.mlp(vectors.flatten(start_dim=1)).squeeze(-1)
        if position is None:
            pos = torch.zeros_like(fm)
        else:
            if position.shape != fm.shape or position.dtype != torch.long:
                raise ValueError("position must be int64 [B].")
            pos = self.position_bias(position.clamp(0, self.max_position)).squeeze(-1)
        return DeepFMParts(self.bias.expand_as(fm), linear, fm, deep, pos)

    def forward(
        self, single: Tensor, history: Tensor, dense: Tensor, position: Tensor | None = None
    ) -> Tensor:
        p = self.parts(single, history, dense, position)
        logits: Tensor = p.bias + p.linear + p.fm + p.deep + p.position
        if not torch.isfinite(logits).all():
            raise ValueError("DeepFM produced nonfinite logits.")
        return logits

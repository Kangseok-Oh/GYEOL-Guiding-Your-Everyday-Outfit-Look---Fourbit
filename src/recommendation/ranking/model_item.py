"""DeepFM v2 + item-statistics fields (Part C, artifact format 3).

The production DeepFMV2 (model_v2.py) is kept as ``base`` and E extra dense item fields
(item_stats.py) are added as ordinary DeepFM fields:

- first order: w_e * x_e
- FM: field vector x_e * v_e joins the pairwise interactions with every v2 field
- DNN: the first layer gets an extra weight block for the E item field vectors, i.e. the
  same MLP over all F + E concatenated field vectors

logit = bias + linear + fm + deep (+ training-only position bias), as in v2. Extra
parameters are initialised from their own seeded generator, so with E = 0 the model is the
v2 model exactly (same RNG stream, same outputs).
"""

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from src.recommendation.ranking.model_v2 import DeepFMV2, fm_interaction, masked_mean

_EXTRA_SEED_OFFSET = 7919


class DeepFMItemStats(nn.Module):
    """Returns raw, uncalibrated logits [B]."""

    def __init__(
        self,
        table_sizes: Mapping[str, int],
        embedding_dim: int,
        hidden_layers: Sequence[int],
        n_item_fields: int,
        *,
        dropout: float = 0.0,
        max_position: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if type(n_item_fields) is not int or n_item_fields < 0:
            raise ValueError("n_item_fields must be an int >= 0.")
        self.base = DeepFMV2(
            table_sizes, embedding_dim, hidden_layers, dropout=dropout, max_position=max_position
        )
        self.n_item_fields = n_item_fields
        self.seed = seed
        k = embedding_dim
        first = self.base.mlp[0]
        assert isinstance(first, nn.Linear)
        g = torch.Generator().manual_seed(seed + _EXTRA_SEED_OFFSET)
        self.item_weight = nn.Parameter(torch.randn(n_item_fields, generator=g) * 0.01)
        self.item_vectors = nn.Parameter(torch.randn(n_item_fields, k, generator=g) * 0.01)
        # No block at all when E = 0, so the model (and its RNG use) is exactly DeepFMV2.
        self.item_first: nn.Linear | None = None
        if n_item_fields:
            self.item_first = nn.Linear(n_item_fields * k, first.out_features, bias=False)
            with torch.no_grad():  # same bound as nn.Linear's default over the full input width
                bound = 1.0 / math.sqrt(first.in_features + n_item_fields * k)
                shape = self.item_first.weight.shape
                self.item_first.weight.copy_((torch.rand(shape, generator=g) * 2 - 1) * bound)

    @property
    def table_sizes(self) -> dict[str, int]:
        return self.base.table_sizes

    @property
    def max_position(self) -> int:
        return self.base.max_position

    def forward(
        self,
        single: Tensor,
        history: Tensor,
        dense: Tensor,
        item: Tensor,
        position: Tensor | None = None,
    ) -> Tensor:
        b = self.base
        b._validate(single, history, dense)
        if item.shape != (single.shape[0], self.n_item_fields) or not item.is_floating_point():
            raise ValueError(f"item must be float [B, {self.n_item_fields}].")
        if not torch.isfinite(item).all():
            raise ValueError("item fields must be finite.")
        dense = dense.to(b.dense_weight.dtype)
        item = item.to(b.dense_weight.dtype)
        vectors = b.field_vectors(single, history, dense)
        mask = history != 0
        linear = torch.stack(
            [emb(single[:, i]).squeeze(-1) for i, emb in enumerate(b.single_linear)], dim=1
        ).sum(dim=1)
        for i, emb in enumerate(b.multi_linear):
            linear = (
                linear + masked_mean(emb(history[:, i]).unsqueeze(1), mask[:, i : i + 1])[:, 0, 0]
            )
        linear = linear + dense @ b.dense_weight
        if self.item_first is not None:
            item_vecs = item.unsqueeze(-1) * self.item_vectors  # [B, E, k]
            linear = linear + item @ self.item_weight
            fm = fm_interaction(torch.cat([vectors, item_vecs], dim=1))
            hidden = b.mlp[0](vectors.flatten(1)) + self.item_first(item_vecs.flatten(1))
            deep = b.mlp[1:](hidden).squeeze(-1)
        else:
            fm = fm_interaction(vectors)
            deep = b.mlp(vectors.flatten(1)).squeeze(-1)
        if position is None:
            pos = torch.zeros_like(fm)
        else:
            if position.shape != fm.shape or position.dtype != torch.long:
                raise ValueError("position must be int64 [B].")
            pos = b.position_bias(position.clamp(0, b.max_position)).squeeze(-1)
        logits: Tensor = b.bias.expand_as(fm) + linear + fm + deep + pos
        if not torch.isfinite(logits).all():
            raise ValueError("DeepFM produced nonfinite logits.")
        return logits

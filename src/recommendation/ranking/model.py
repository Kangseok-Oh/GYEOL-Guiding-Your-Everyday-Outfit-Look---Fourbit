"""Attribute-only DeepFM architecture (Part C); no data loading, training loop or serving.

Inputs come from src/recommendation/ranking/features.py:
    indices: int64 [batch, 6] in CATEGORICAL_FIELDS order (0 = missing / unknown)
    price:   floating [batch], log1p price standardized by the encoder
Output: one raw logit per example, shape [batch]. It is an uncalibrated score; apply
sigmoid only as a modelling convenience, not as a calibrated CTR.

logit = bias + linear + fm + deep, built from 7 "fields": the 6 categorical fields
plus price as one numeric field.

- Every categorical field has its own embedding tables (one k-dim vector table and one
  scalar first-order table), so index 3 of color never shares a row with index 3 of
  gender. Index 0 is a padding row fixed at zero with no gradient: missing or unseen
  values (e.g. a new product's unseen color) contribute nothing instead of an
  untrained random vector.
- Price follows the standard FM treatment of a real-valued feature x: first-order
  term w_price * x and field vector e_price = x * v_price. The same e_price joins the
  FM pairwise interactions and the deep input, so price is in every branch.
- FM (second order) over field vectors e_1..e_7, computed in O(fields * k):
      fm = 0.5 * sum_k [ (sum_i e_ik)^2 - sum_i e_ik^2 ] = sum_{i<j} <e_i, e_j>
- Deep: the same 7 vectors are concatenated (7k values) and passed through an MLP
  (ReLU hidden layers) ending in one output. FM and deep share the categorical vectors.

No product/user ID embeddings, persona, history, session or future information.
Call torch.manual_seed (e.g. via src.common.seed.set_seed) before construction for
repeatable initialization.
"""

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from src.recommendation.ranking.features import CATEGORICAL_FIELDS, MISSING_INDEX

DEFAULT_EMBEDDING_DIM = 8
DEFAULT_HIDDEN_LAYERS: tuple[int, ...] = (32, 16)
DEFAULT_INIT_STD = 0.01
NUM_FIELDS = len(CATEGORICAL_FIELDS) + 1  # categorical fields + price


class DeepFMParts(NamedTuple):
    """Per-example contributions, each [batch]. Their sum is the logit."""

    bias: Tensor
    linear: Tensor
    fm: Tensor
    deep: Tensor


def fm_interaction(vectors: Tensor) -> Tensor:
    """Sum of pairwise dot products over fields: [batch, fields, k] -> [batch]."""
    if vectors.ndim != 3:
        raise ValueError("FM input must have shape [batch, fields, embedding_dim].")
    square_of_sum = vectors.sum(dim=1).pow(2)
    sum_of_squares = vectors.pow(2).sum(dim=1)
    result: Tensor = 0.5 * (square_of_sum - sum_of_squares).sum(dim=1)
    return result


class DeepFM(nn.Module):
    """Linear + FM + MLP over attribute fields; returns raw logits [batch]."""

    _size_limits: Tensor  # buffer: per-field table sizes for index bound checks

    def __init__(
        self,
        field_sizes: Mapping[str, int],
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_layers: Sequence[int] = DEFAULT_HIDDEN_LAYERS,
        init_std: float = DEFAULT_INIT_STD,
    ) -> None:
        super().__init__()
        if tuple(field_sizes) != CATEGORICAL_FIELDS:
            raise ValueError(f"field_sizes keys must be exactly {list(CATEGORICAL_FIELDS)}.")
        sizes = [field_sizes[f] for f in CATEGORICAL_FIELDS]
        if any(type(s) is not int or s < 1 for s in sizes):
            raise ValueError("Each field size must be an int >= 1 (including the missing index).")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive int.")
        hidden = tuple(hidden_layers)
        if not hidden or any(type(h) is not int or h <= 0 for h in hidden):
            raise ValueError("hidden_layers must be a nonempty sequence of positive ints.")
        if not (math.isfinite(init_std) and init_std > 0):
            raise ValueError("init_std must be finite and positive.")

        self.field_sizes: tuple[int, ...] = tuple(sizes)
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden
        self.register_buffer("_size_limits", torch.tensor(sizes, dtype=torch.long))

        self.bias = nn.Parameter(torch.zeros(()))
        self.linear_tables = nn.ModuleList(
            nn.Embedding(s, 1, padding_idx=MISSING_INDEX) for s in sizes
        )
        self.vector_tables = nn.ModuleList(
            nn.Embedding(s, embedding_dim, padding_idx=MISSING_INDEX) for s in sizes
        )
        self.price_weight = nn.Parameter(torch.empty(()))
        self.price_vector = nn.Parameter(torch.empty(embedding_dim))

        layers: list[nn.Module] = []
        width = NUM_FIELDS * embedding_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

        # Small embeddings keep initial FM products near zero; padding rows stay zero.
        with torch.no_grad():
            for table in [*self.linear_tables, *self.vector_tables]:
                assert isinstance(table, nn.Embedding)
                nn.init.normal_(table.weight, std=init_std)
                table.weight[MISSING_INDEX].zero_()
            nn.init.normal_(self.price_weight, std=init_std)
            nn.init.normal_(self.price_vector, std=init_std)

    def _validate(self, indices: Tensor, price: Tensor) -> Tensor:
        if indices.ndim != 2 or indices.shape[1] != len(CATEGORICAL_FIELDS):
            raise ValueError(
                f"indices must have shape [batch, {len(CATEGORICAL_FIELDS)}], "
                f"got {tuple(indices.shape)}."
            )
        if indices.dtype != torch.long:
            raise ValueError(f"indices must be torch.int64, got {indices.dtype}.")
        if price.ndim != 1 or price.shape[0] != indices.shape[0]:
            raise ValueError(
                f"price must have shape [batch]={indices.shape[0]}, got {tuple(price.shape)}."
            )
        if not price.is_floating_point():
            raise ValueError(f"price must be a floating tensor, got {price.dtype}.")
        if (indices < 0).any() or (indices >= self._size_limits).any():
            raise ValueError("indices are outside their field's embedding table.")
        if not torch.isfinite(price).all():
            raise ValueError("price must contain only finite values.")
        return price.to(self.price_vector.dtype)

    def field_vectors(self, indices: Tensor, price: Tensor) -> Tensor:
        """Shared field vectors [batch, 7, k]: 6 categorical lookups, then price * v_price."""
        price = self._validate(indices, price)
        return self._field_vectors(indices, price)

    def _field_vectors(self, indices: Tensor, price: Tensor) -> Tensor:
        categorical = [table(indices[:, i]) for i, table in enumerate(self.vector_tables)]
        numeric = price.unsqueeze(1) * self.price_vector
        return torch.stack([*categorical, numeric], dim=1)

    def parts(self, indices: Tensor, price: Tensor) -> DeepFMParts:
        """Validated per-branch contributions; forward() returns their sum."""
        price = self._validate(indices, price)
        vectors = self._field_vectors(indices, price)
        first_order = [
            table(indices[:, i]).squeeze(1) for i, table in enumerate(self.linear_tables)
        ]
        linear = torch.stack(first_order, dim=1).sum(dim=1) + self.price_weight * price
        fm = fm_interaction(vectors)
        deep = self.mlp(vectors.flatten(start_dim=1)).squeeze(1)
        bias = self.bias.expand(indices.shape[0])
        return DeepFMParts(bias=bias, linear=linear, fm=fm, deep=deep)

    def forward(self, indices: Tensor, price: Tensor) -> Tensor:
        """Raw, uncalibrated logits [batch]. Raises ValueError on invalid or nonfinite data."""
        parts = self.parts(indices, price)
        logits: Tensor = parts.bias + parts.linear + parts.fm + parts.deep
        if not torch.isfinite(logits).all():
            raise ValueError("DeepFM produced nonfinite logits (check input scale).")
        return logits

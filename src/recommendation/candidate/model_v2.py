"""Two-Tower v2 training model (torch). Inference uses tower_np.TowerWeights (numpy).

Item Tower  v = sum_f E_f[x_f] + z * w            b = sum_f B_f[x_f] + z * c
User Tower  u = W [masked-mean_t(sum_f H_f[x_tf] + z_t * w_h) ; A[age] ; G[gender]] + w0
Score       s(u, i) = u . v_i + b_i   (FAISS: [u;1] . [v_i;b_i])

Objective: 명세 8장 - Part A's 1 positive : 4 uniform random negatives per purchase.
Loss = softmax cross-entropy over the (1 + negatives) candidates of each example
(sampled softmax with a uniform proposal). It is NOT the exact full-catalog softmax;
full-catalog NLL is only computed as a VALID diagnostic/selection metric.
Optional additional term (aux_cell_weight > 0): cell_logits(u) = u . E_cell + B_cell over
every known (l1, l3) cell, scored with the Item Tower's OWN cell tables (item_emb[2],
item_bias[2]); CE against the positive's cell. No new parameters, same export.
Every row 0 is UNKNOWN (padding_idx: zero, no gradient).
"""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.recommendation.candidate.features_v2 import ITEM_FIELDS
from src.recommendation.candidate.tower_np import WEIGHT_NAMES

N_ITEM = len(ITEM_FIELDS)
CELL_FIELD = ITEM_FIELDS.index("cell")


def _tables(sizes: tuple[int, ...], dim: int) -> nn.ModuleList:
    return nn.ModuleList(nn.Embedding(n, dim, padding_idx=0) for n in sizes)


def _sum_fields(tables: nn.ModuleList, fields: Tensor) -> Tensor:
    out: Tensor = tables[0](fields[..., 0])
    for i in range(1, N_ITEM):
        out = out + tables[i](fields[..., i])
    return out


class TwoTowerV2(nn.Module):
    def __init__(
        self, item_sizes: tuple[int, ...], profile_sizes: tuple[int, int], dim: int
    ) -> None:
        super().__init__()
        if len(item_sizes) != N_ITEM or min(item_sizes) < 2 or min(profile_sizes) < 2 or dim < 1:
            raise ValueError("Invalid vocabulary sizes or dimension.")
        self.dim = dim
        self.item_emb = _tables(item_sizes, dim)
        biases = [nn.Embedding(n, 1, padding_idx=0) for n in item_sizes]
        for table in biases:
            nn.init.zeros_(table.weight)
        self.item_bias = nn.ModuleList(biases)
        self.item_price_w = nn.Parameter(torch.zeros(dim))
        self.item_price_b = nn.Parameter(torch.zeros(1))
        self.hist_emb = _tables(item_sizes, dim)
        self.hist_price_w = nn.Parameter(torch.zeros(dim))
        self.age_emb = nn.Embedding(profile_sizes[0], dim, padding_idx=0)
        self.gender_emb = nn.Embedding(profile_sizes[1], dim, padding_idx=0)
        self.user_proj = nn.Linear(3 * dim, dim)

    def item_vectors(self, fields: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """[..., 5] long + [...] float -> ([..., dim], [...])."""
        vec = _sum_fields(self.item_emb, fields) + z.unsqueeze(-1) * self.item_price_w
        bias = _sum_fields(self.item_bias, fields).squeeze(-1) + z * self.item_price_b
        return vec, bias

    def user_vectors(self, fields: Tensor, z: Tensor, mask: Tensor, profile: Tensor) -> Tensor:
        """History [B, L, 5], z [B, L], bool mask [B, L], profile [B, 2] -> [B, dim]."""
        per_view = _sum_fields(self.hist_emb, fields) + z.unsqueeze(-1) * self.hist_price_w
        weights = mask.unsqueeze(-1).to(per_view.dtype)
        pooled = (per_view * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        joined = torch.cat([pooled, self.age_emb(profile[:, 0]), self.gender_emb(profile[:, 1])], 1)
        out: Tensor = self.user_proj(joined)
        return out

    def cell_logits(self, user: Tensor) -> Tensor:
        """[B, dim] -> [B, n_cells] scores over every known cell (UNKNOWN row 0 excluded),
        using the Item Tower's own cell embedding and bias (no extra head)."""
        emb_table, bias_table = self.item_emb[CELL_FIELD], self.item_bias[CELL_FIELD]
        if not isinstance(emb_table, nn.Embedding) or not isinstance(bias_table, nn.Embedding):
            raise TypeError("Expected nn.Embedding cell tables.")
        out: Tensor = user @ emb_table.weight[1:].T + bias_table.weight[1:, 0]
        return out

    def export(self) -> dict[str, NDArray[np.float32]]:
        """numpy weights under tower_np.WEIGHT_NAMES (float32, detached)."""

        def arr(t: Tensor) -> NDArray[np.float32]:
            return t.detach().cpu().to(torch.float32).numpy().copy()

        out: dict[str, NDArray[np.float32]] = {}
        for i in range(N_ITEM):
            for prefix, tables in (("item_emb", self.item_emb), ("item_bias", self.item_bias),
                                   ("hist_emb", self.hist_emb)):  # fmt: skip
                table = tables[i]
                if not isinstance(table, nn.Embedding):
                    raise TypeError("Expected nn.Embedding tables.")
                out[f"{prefix}_{i}"] = arr(table.weight)
        out["item_price_w"] = arr(self.item_price_w)
        out["item_price_b"] = arr(self.item_price_b)
        out["hist_price_w"] = arr(self.hist_price_w)
        out["age_emb"] = arr(self.age_emb.weight)
        out["gender_emb"] = arr(self.gender_emb.weight)
        out["user_proj_w"] = arr(self.user_proj.weight)
        out["user_proj_b"] = arr(self.user_proj.bias)
        if set(out) != set(WEIGHT_NAMES):
            raise RuntimeError("Export names drifted from tower_np.WEIGHT_NAMES.")
        return out


def sampled_softmax_loss(logits: Tensor, valid: Tensor) -> Tensor:
    """Cross-entropy with the positive in column 0; padded candidates masked out."""
    if logits.shape != valid.shape or not bool(valid[:, 0].all()):
        raise ValueError("Column 0 must be a valid positive for every example.")
    masked = logits.masked_fill(~valid, float("-inf"))
    return (torch.logsumexp(masked, dim=1) - masked[:, 0]).mean()


def aux_cell_loss(model: TwoTowerV2, user: Tensor, positive_fields: Tensor) -> Tensor:
    """Additional training term: mean CE of the positive item's (l1, l3) cell among all
    known cells, from the user vector. ``positive_fields`` = [B, 5] item fields."""
    target = positive_fields[:, CELL_FIELD] - 1  # vocabulary row 0 is UNKNOWN
    if bool((target < 0).any()):
        raise ValueError("Every positive needs a known cell for the auxiliary loss.")
    return nn.functional.cross_entropy(model.cell_logits(user), target)

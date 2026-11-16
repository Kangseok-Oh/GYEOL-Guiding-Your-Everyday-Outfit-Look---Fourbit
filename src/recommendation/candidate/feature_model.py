"""Feature-aware Two-Tower (Part C, Step 3). Separate from the ID-only TwoTowerModel,
whose code and v1 artifact format are unchanged.

Item tower  v_g = E_l1[l1] + E_cell[cell] + E_price[price]           (no item IDs)
            b_g = B_l1[l1] + B_cell[cell] + B_price[price]           (scalar group bias)
User tower  h   = masked mean over the last <= 20 viewed items of
                  H_l1[l1] + H_cell[cell] + H_price[price]           (same vocabularies,
                                                                      separate tables)
            u   = W h + c                                            (no user IDs/persona)
Score       s(u, g) = u . v_g + b_g

Every feature row 0 is UNKNOWN: padding_idx=0, so it is a fixed zero vector/bias with no
gradient. An item with unseen attributes is still scoreable (its known fields count, the
unknown ones contribute 0). An empty history gives h = 0, hence u = c: a defined vector,
used only for training robustness - the generator returns [] for empty history (see
FeatureCandidateGenerator).

Scores depend only on the group triple, so items in one group always score identically
and scoring runs once per group (G ~ cells x price buckets), not per product.
"""

from datetime import datetime

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.contracts.features import FeatureStore
from src.contracts.recommendation import Candidate, SessionState
from src.recommendation.candidate.category import CatalogIndex
from src.recommendation.candidate.features import N_FIELDS, ItemGroups, history_tensor


class FeatureTwoTowerModel(nn.Module):
    def __init__(self, sizes: tuple[int, int, int], dim: int) -> None:
        super().__init__()
        if len(sizes) != N_FIELDS or min(sizes) < 2 or dim < 1:
            raise ValueError("sizes must be 3 vocab sizes (incl. UNKNOWN) and dim >= 1.")
        self.sizes = tuple(sizes)
        self.dim = dim
        self.item_emb = nn.ModuleList(nn.Embedding(n, dim, padding_idx=0) for n in sizes)
        biases = [nn.Embedding(n, 1, padding_idx=0) for n in sizes]
        for table in biases:
            nn.init.zeros_(table.weight)  # start from no group preference
        self.item_bias = nn.ModuleList(biases)
        self.hist_emb = nn.ModuleList(nn.Embedding(n, dim, padding_idx=0) for n in sizes)
        self.user_proj = nn.Linear(dim, dim)

    @staticmethod
    def _check(features: Tensor) -> None:
        if features.dtype != torch.long or features.shape[-1] != N_FIELDS:
            raise ValueError(f"Feature tensors must be long with last dimension {N_FIELDS}.")

    def item_vectors(self, groups: Tensor) -> tuple[Tensor, Tensor]:
        """[G, 3] -> (vectors [G, dim], biases [G])."""
        self._check(groups)
        return _sum_fields(self.item_emb, groups), _sum_fields(self.item_bias, groups).squeeze(-1)

    def user_vectors(self, history: Tensor, mask: Tensor) -> Tensor:
        """[B, L, 3] + bool [B, L] -> [B, dim]; empty rows pool to zero."""
        self._check(history)
        if mask.shape != history.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be bool [B, L].")
        per_view = _sum_fields(self.hist_emb, history)
        weights = mask.unsqueeze(-1).to(per_view.dtype)
        pooled = (per_view * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        out: Tensor = self.user_proj(pooled)
        return out

    def group_logits(self, history: Tensor, mask: Tensor, groups: Tensor) -> Tensor:
        """[B, G] scores s(u, g)."""
        user = self.user_vectors(history, mask)
        vec, bias = self.item_vectors(groups)
        out: Tensor = user @ vec.T + bias
        return out


def _sum_fields(tables: nn.ModuleList, features: Tensor) -> Tensor:
    """Sum of the per-field embeddings: tables[i] looks up features[..., i]."""
    out: Tensor = tables[0](features[..., 0])
    for i in range(1, N_FIELDS):
        out = out + tables[i](features[..., i])
    return out


def grouped_softmax_loss(logits: Tensor, target: Tensor, counts: Tensor) -> Tensor:
    """Exact catalog-aware softmax NLL of the purchased ITEM, computed per group.

    P(item i | u) = exp(s_g(i)) / sum_g n_g exp(s_g)  over items registered at query time.
    logits [B, G]; target [B] group index; counts [B, G] = n_g(query time) >= 0.
    Groups with n_g = 0 are excluded from the denominator; a target group with n_g = 0 is
    an error (the purchased item must be eligible). Mean over the batch.
    """
    if logits.shape != counts.shape or target.shape != logits.shape[:1]:
        raise ValueError("Shapes must be logits [B,G], counts [B,G], target [B].")
    picked = counts.gather(1, target.unsqueeze(1)).squeeze(1)
    if bool((picked <= 0).any()):
        raise ValueError("Target group has no eligible items at the query time.")
    log_counts = torch.where(counts > 0, counts.to(logits.dtype).log(), -torch.inf)
    denominator = torch.logsumexp(logits + log_counts, dim=1)
    numerator = logits.gather(1, target.unsqueeze(1)).squeeze(1)
    return (denominator - numerator).mean()


class FeatureCandidateGenerator:
    """CandidateGenerator over the frozen eligible catalog; history from the FeatureStore.

    Empty/unknown-user history -> [] (same policy as V2; cold start = the documented
    common cell-popularity fallback in evaluation and the ReRanker in serving; no contract
    change). Ranking uses the shared CatalogIndex engine (same ties/eligibility as Step 2).
    """

    def __init__(
        self,
        model: FeatureTwoTowerModel,
        groups: ItemGroups,
        catalog: CatalogIndex,
        store: FeatureStore,
    ) -> None:
        if catalog.cutoff != groups.vocab.cutoff:
            raise ValueError("Catalog and vocabulary cutoffs must match.")
        if catalog.ids != groups.ids:
            raise ValueError("Catalog and group item order must match.")
        self.model = model.eval()
        self.groups = groups
        self.catalog = catalog
        self.store = store
        self.data_cutoff: datetime = catalog.cutoff
        with torch.no_grad():
            vec, bias = model.item_vectors(groups.features())
        self._group_vec = vec.detach().double()
        self._group_bias = bias.detach().double()

    def group_scores(self, recent_views: list[str]) -> NDArray[np.float64] | None:
        """Single scoring path for serving and offline evaluation."""
        triples = self.groups.encode_history(recent_views)
        if not triples:
            return None
        history, mask = history_tensor([triples])
        with torch.no_grad():
            user = self.model.user_vectors(history, mask).double()[0]
        scores: NDArray[np.float64] = (self._group_vec @ user + self._group_bias).numpy()
        return scores

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        scores = self.group_scores(self.store.get(user_id).recent_views)
        if scores is None:
            return []
        return self.catalog.top_k(scores[self.groups.item_group], user_id, n)


def parameter_count(model: nn.Module) -> int:
    """Trainable parameters (padding rows are included in the tables but receive no grad)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

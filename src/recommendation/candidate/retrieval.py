"""Exact in-memory retrieval for a fixed Two-Tower embedding snapshot."""

import math
from collections.abc import Iterable, Mapping

import torch
from pydantic import TypeAdapter
from torch import Tensor

from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import Product, ProductId
from src.recommendation.candidate.model import TwoTowerModel


class InMemoryCandidateGenerator:
    """CandidateGenerator baseline with explicit IDs and no serving dependencies.

    Mappings refer to rows of the supplied model, never catalog positions or the
    numeric suffix of an ID. Only mapped catalog products are eligible. Duplicate
    catalog IDs collapse to one candidate; ties use ascending string product ID.
    Empty catalogs are supported. Invalid IDs, indices, or nonfinite embeddings
    raise ValueError during construction rather than fail inside an API request.

    Both towers are detached CPU snapshots. Rebuild this component after changing
    weights, mappings, or the catalog so user/item vectors remain consistent.
    Optional precomputed item_vectors must match the full item table, including
    row order and dtype; the catalog subset is selected once during construction.
    SessionState is accepted but unused: session fusion is still undecided.
    This is an ID-only baseline, not a production loader or session-aware model.
    """

    def __init__(
        self,
        model: TwoTowerModel,
        user_id_to_index: Mapping[str, int],
        product_id_to_index: Mapping[str, int],
        catalog: Iterable[Product],
        *,
        item_vectors: Tensor | None = None,
    ) -> None:
        self._user_id_to_index = dict(user_id_to_index)
        product_indices = dict(product_id_to_index)
        self._validate_indices(self._user_id_to_index, model.user_embedding.num_embeddings)
        self._validate_indices(product_indices, model.item_embedding.num_embeddings)

        # Validate against the shared ID type, including for unchecked Product objects.
        product_id_type = TypeAdapter(ProductId)
        catalog_ids = {product_id_type.validate_python(p.product_id) for p in catalog}
        self._product_ids = sorted(catalog_ids.intersection(product_indices))
        item_indices = torch.tensor(
            [product_indices[pid] for pid in self._product_ids], dtype=torch.long
        )
        self._user_vectors = model.user_embedding.weight.detach().cpu().clone()
        vectors = model.item_embedding.weight.detach().cpu()
        if item_vectors is not None:
            if (
                item_vectors.shape != vectors.shape
                or item_vectors.dtype != vectors.dtype
                or not torch.equal(item_vectors.detach().cpu(), vectors)
            ):
                raise ValueError("Precomputed item vectors must match the model item table.")
            vectors = item_vectors.detach().cpu()
        self._item_vectors = vectors[item_indices].clone()
        if (
            not torch.isfinite(self._user_vectors).all()
            or not torch.isfinite(self._item_vectors).all()
        ):
            raise ValueError("Embeddings must be finite.")

    @staticmethod
    def _validate_indices(mapping: Mapping[str, int], size: int) -> None:
        if any(type(index) is not int or not 0 <= index < size for index in mapping.values()):
            raise ValueError("Embedding indices must be integers within the model table.")

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        """Return at most n unique catalog candidates, ordered by (-score, ID).

        Unknown users and nonpositive n return []; cold start belongs to ReRanker.
        No training, embedding refresh, data loading, or external I/O occurs here.
        """
        index = self._user_id_to_index.get(user_id)
        if index is None or n <= 0 or not self._product_ids:
            return []

        scores: Tensor = torch.sum(self._item_vectors * self._user_vectors[index], dim=-1)
        candidates = [
            Candidate(product_id=pid, score=float(score))
            for pid, score in zip(self._product_ids, scores.tolist(), strict=True)
        ]
        if any(not math.isfinite(candidate.score) for candidate in candidates):
            raise ValueError("Candidate scores must be finite.")
        candidates.sort(key=lambda candidate: (-candidate.score, candidate.product_id))
        return candidates[:n]

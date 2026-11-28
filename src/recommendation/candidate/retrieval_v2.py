"""Two-Tower v2 CandidateGenerator: numpy User Tower + FAISS item index (no torch).

generate(user_id, n, session):
  1. history = FeatureStore recent_views (last history_limit), encoded with the
     artifact vocabulary; profile = (age_group, gender) from ModelDeps.users.
  2. No usable history -> [] (contract: users without history are the ReRanker's cold
     start; Part D serves popular + trending to users with < 5 events).
  3. query [u ; 1] -> FAISS top search_k (>= n) rows.
  4. Safe handling: if FAISS returns fewer than n valid rows, the exact numpy inner
     product over all indexed items is used instead (counted in ``exact_fallbacks``).
  5. Deterministic order: score descending, then product_id ascending; first n.
Only items in the index (registered <= artifact data cutoff) can be returned; newer
products reach users through Part D's new-item injection.
"""

from collections.abc import Mapping
from datetime import datetime

import faiss
import numpy as np
from numpy.typing import NDArray

from src.contracts.features import FeatureStore
from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import User
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.features_v2 import ItemTable
from src.recommendation.candidate.tower_np import TowerWeights


class FaissCandidateGenerator:
    def __init__(
        self,
        tower: TowerWeights,
        table: ItemTable,
        item_vectors: NDArray[np.float32],
        index: faiss.Index,
        store: FeatureStore,
        users: Mapping[str, User],
        *,
        history_limit: int,
        search_k: int,
    ) -> None:
        if item_vectors.shape != (len(table), tower.dim + 1) or index.ntotal != len(table):
            raise ValueError("Item vectors, index and item table sizes differ.")
        if index.d != tower.dim + 1:
            raise ValueError("Index dimension must be tower dim + 1 (bias).")
        self.tower = tower
        self.table = table
        self.item_vectors = item_vectors
        self.index = index
        self.store = store
        self.users = dict(users)
        self.history_limit = history_limit
        self.search_k = search_k
        self.data_cutoff: datetime = table.vocab.cutoff
        self.exact_fallbacks = 0

    def query(self, user_id: str) -> NDArray[np.float32] | None:
        """[1, d+1] query, or None when the user has no usable history."""
        views = self.store.get(user_id).recent_views[-self.history_limit :]
        fields, z = self.table.encode_history(views)
        if not len(fields):
            return None
        profile = self.table.vocab.encode_profile(self.users.get(user_id))
        return self.tower.faiss_query(fields, z, profile)

    def pool(
        self, query: NDArray[np.float32], n: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """FAISS top max(search_k, n) rows (exact fallback when too few) and their exact
        float64 inner products. Shared by generate() and the session fusion wrapper."""
        rows, _ = faiss_v2.search(self.index, query, max(self.search_k, n))
        if len(rows) < min(n, len(self.table)):
            self.exact_fallbacks += 1
            rows = np.arange(len(self.table), dtype=np.int64)
        scores = self.item_vectors[rows].astype(np.float64) @ query[0].astype(np.float64)
        return rows, scores

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        query = self.query(user_id)
        if query is None or n <= 0:
            return []
        rows, scores = self.pool(query, n)
        # Table rows are in product_id order, so row index breaks ties by product_id.
        order = np.lexsort((rows, -scores))[:n]
        return [
            Candidate(product_id=self.table.ids[int(rows[j])], score=float(scores[j]))
            for j in order
        ]

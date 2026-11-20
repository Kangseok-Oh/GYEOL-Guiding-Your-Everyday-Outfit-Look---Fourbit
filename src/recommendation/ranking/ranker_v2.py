"""Ranker adapter for DeepFM v2 (Part C).

score(user_id, product_ids, context):
- user state from deps.feature_store.get(user_id) (the as_of store in offline runs);
  never Redis or event files directly (model_registry contract)
- profile from deps.users (age_group, gender; persona never read); unknown users and
  unknown IDs map to the missing index, products missing from the catalog use a
  neutral row
- item age from context.request_time and catalog registered_at
- one batched CPU forward without position (scores are position-free), returns
  sigmoid(logit) in input order with duplicates kept; [] for empty input
"""

from collections.abc import Sequence

import torch

from src.contracts.features import FeatureStore
from src.contracts.recommendation import RankingContext
from src.contracts.schemas import Product, User
from src.recommendation.ranking.features_v2 import RankingEncoder
from src.recommendation.ranking.model_v2 import DeepFMV2


class HistoryDeepFMRanker:
    def __init__(
        self,
        encoder: RankingEncoder,
        model: DeepFMV2,
        products: Sequence[Product],
        users: Sequence[User],
        feature_store: FeatureStore,
    ) -> None:
        if model.table_sizes != encoder.table_sizes:
            raise ValueError("DeepFM v2 table sizes do not match the encoder.")
        self._encoder = encoder
        self._model = model.eval()
        self._catalog = encoder.catalog(products)
        self._users: dict[str, User] = {}
        for user in users:
            if user.user_id in self._users:
                raise ValueError(f"Duplicate user ID: {user.user_id!r}.")
            self._users[user.user_id] = user
        self._store = feature_store

    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        if len(product_ids) == 0:
            return []
        state = self._store.get(user_id)
        encoded = self._encoder.encode_request(
            self._catalog, self._users.get(user_id), state, product_ids, context.request_time
        )
        n = len(product_ids)
        with torch.inference_mode():
            history = torch.from_numpy(encoded.history).unsqueeze(0).expand(n, -1, -1)
            logits = self._model(
                torch.from_numpy(encoded.single),
                history,
                torch.from_numpy(encoded.dense),
            )
            probabilities = torch.sigmoid(logits.double())
        scores = [float(v) for v in probabilities.tolist()]
        if len(scores) != n:
            raise ValueError("DeepFM v2 must return one score per product.")
        return scores

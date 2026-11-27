"""Ranker adapter for DeepFM with item statistics (Part C, artifact format 3).

score(user_id, product_ids, context): the v2 inputs (deps.feature_store user state, deps.users
profile, catalog attributes, context.request_time) plus item fields read from the frozen
item snapshot stored in the artifact (TRAIN events before the snapshot time only). No event
log, Redis or simulator state is read. One batched CPU forward without position; returns
sigmoid(logit) in input order, duplicates kept; [] for empty input.
"""

from collections.abc import Sequence

import torch

from src.contracts.features import FeatureStore
from src.contracts.recommendation import RankingContext
from src.contracts.schemas import Product, User
from src.recommendation.ranking.features_v2 import RankingEncoder
from src.recommendation.ranking.item_stats import ItemFeatureEncoder
from src.recommendation.ranking.model_item import DeepFMItemStats


class ItemStatsDeepFMRanker:
    def __init__(
        self,
        encoder: RankingEncoder,
        items: ItemFeatureEncoder,
        model: DeepFMItemStats,
        products: Sequence[Product],
        users: Sequence[User],
        feature_store: FeatureStore,
    ) -> None:
        if model.table_sizes != encoder.table_sizes:
            raise ValueError("DeepFM table sizes do not match the encoder.")
        if model.n_item_fields != items.n_features:
            raise ValueError("DeepFM item field count does not match the item features.")
        self._encoder = encoder
        self._items = items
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
        item = self._items.encode(product_ids, context.request_time)
        n = len(product_ids)
        with torch.inference_mode():
            history = torch.from_numpy(encoded.history).unsqueeze(0).expand(n, -1, -1)
            logits = self._model(
                torch.from_numpy(encoded.single),
                history,
                torch.from_numpy(encoded.dense),
                torch.from_numpy(item),
            )
            probabilities = torch.sigmoid(logits.double())
        scores = [float(v) for v in probabilities.tolist()]
        if len(scores) != n:
            raise ValueError("DeepFM must return one score per product.")
        return scores

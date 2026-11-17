"""Ranker adapter for the attribute-only DeepFM MVP (Part C); no training, loading or I/O.

AttributeDeepFMRanker satisfies src.contracts.recommendation.Ranker. It is built from an
already fitted AttributeEncoder and DeepFM plus the catalog (deps.products) and user
profiles (deps.users); a later loader will construct it from version artifacts.

- Product-side features (category_l1/l2/l3, color, normalized price) are encoded once at
  construction through the fitted encoder. The encoder is never refit or mutated.
- User-side features are age_group and gender only, looked up through the encoder's
  fitted vocabularies. persona and other user attributes are never read. Unknown users
  get MISSING_INDEX for both fields.
- Products absent from TRAIN are still scored from their catalog attributes. Only IDs
  missing from the catalog use the neutral fallback: every product field
  MISSING_INDEX and normalized price 0.0 (the TRAIN mean of log1p price). User fields
  still come from the user.
- score() keeps input order and duplicates, runs one batched CPU inference under
  torch.inference_mode() with the model in eval mode, and returns sigmoid(logit) as
  Python floats in [0, 1]. These are uncalibrated scores, not CTR estimates.
- The RankingContext argument is accepted for contract compatibility but unused in this
  MVP; FeatureStore, session state, timestamps, Redis and event files are never touched.
"""

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from src.contracts.recommendation import RankingContext
from src.contracts.schemas import Product, User
from src.recommendation.ranking.features import CATEGORICAL_FIELDS, MISSING_INDEX, AttributeEncoder
from src.recommendation.ranking.model import DeepFM

USER_FIELDS: tuple[str, ...] = ("age_group", "gender")
NEUTRAL_PRICE = 0.0  # normalized price for IDs missing from the catalog (TRAIN mean)

_USER_COLUMNS = [CATEGORICAL_FIELDS.index(field) for field in USER_FIELDS]


class AttributeDeepFMRanker:
    """Scores candidate products for one user with a fitted attribute-only DeepFM."""

    def __init__(
        self,
        encoder: AttributeEncoder,
        model: DeepFM,
        products: Sequence[Product],
        users: Sequence[User],
    ) -> None:
        expected = tuple(encoder.field_sizes[field] for field in CATEGORICAL_FIELDS)
        if tuple(model.field_sizes) != expected:
            raise ValueError(
                f"DeepFM field sizes {model.field_sizes} do not match the encoder {expected}."
            )
        self._model = model
        self._model.eval()
        self._device = model.price_vector.device

        product_ids = [p.product_id for p in products]
        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Product IDs must be unique.")
        self._product_rows: dict[str, int] = {pid: i for i, pid in enumerate(product_ids)}
        # One extra final row holds the neutral fallback for IDs missing from the catalog.
        encoded = encoder.encode((None, p) for p in products)
        self._fallback_row = len(product_ids)
        self._product_indices: NDArray[np.int64] = np.vstack(
            [encoded.indices, np.full((1, len(CATEGORICAL_FIELDS)), MISSING_INDEX, np.int64)]
        )
        self._product_prices: NDArray[np.float32] = np.append(
            encoded.price, np.float32(NEUTRAL_PRICE)
        ).astype(np.float32)

        vocabularies = encoder.to_state()["vocabularies"]
        lookups = {
            field: {tuple(entry): i + 1 for i, entry in enumerate(vocabularies[field])}
            for field in USER_FIELDS
        }
        self._user_indices: dict[str, tuple[int, ...]] = {}
        for user in users:
            if user.user_id in self._user_indices:
                raise ValueError(f"Duplicate user ID: {user.user_id!r}.")
            self._user_indices[user.user_id] = tuple(
                _user_index(lookups[field], getattr(user, field)) for field in USER_FIELDS
            )
        self._unknown_user = (MISSING_INDEX,) * len(USER_FIELDS)

    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        """Scores in the same order as product_ids (duplicates kept); context is unused."""
        if len(product_ids) == 0:
            return []
        fallback = self._fallback_row
        rows = np.fromiter(
            (self._product_rows.get(pid, fallback) for pid in product_ids),
            dtype=np.int64,
            count=len(product_ids),
        )
        indices = self._product_indices[rows]  # fancy indexing copies; cache stays intact
        indices[:, _USER_COLUMNS] = self._user_indices.get(user_id, self._unknown_user)
        prices = self._product_prices[rows]

        self._model.eval()
        with torch.inference_mode():
            logits = self._model(
                torch.from_numpy(indices).to(self._device),
                torch.from_numpy(prices).to(self._device),
            )
            probabilities = torch.sigmoid(logits.double()).cpu()
        scores = [float(value) for value in probabilities.tolist()]
        if len(scores) != len(product_ids) or not all(0.0 <= s <= 1.0 for s in scores):
            raise ValueError("DeepFM scores must be finite values in [0, 1].")
        return scores


def _user_index(lookup: dict[tuple[str, ...], int], value: object) -> int:
    """Same rule as the encoder: stripped string; blank, missing or unknown -> 0."""
    if not isinstance(value, str) or not value.strip():
        return MISSING_INDEX
    return lookup.get((value.strip(),), MISSING_INDEX)

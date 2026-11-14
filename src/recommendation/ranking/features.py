"""Attribute feature encoder for the DeepFM MVP (Part C); no model, artifacts, or I/O.

Turns a (User | None, Product) pair into one integer index per categorical field plus
one normalized price value. Learned IDs, persona, timestamps, events and session
history are deliberately not features, so brand-new catalog products and unknown
users can always be encoded from their attributes alone.

- Field order is fixed by CATEGORICAL_FIELDS and equals the index-matrix column order.
- Each field has its own vocabulary. Index 0 (MISSING_INDEX) means missing or
  out-of-vocabulary in every field; known values get 1..n in sorted order, so the
  result does not depend on row order or PYTHONHASHSEED.
- Categories are hierarchical: category_l2 is keyed by (l1, l2) and category_l3 by
  (l1, l2, l3), so the same name under different parents gets different indices.
  A missing value or missing ancestor makes the key missing.
- Price is log1p(price) standardized with the TRAIN mean and population standard
  deviation. Negative, non-finite, boolean or non-numeric prices are rejected.
  Outputs are always finite float32.

fit() must receive TRAIN rows only; encode() never changes the fitted state.
to_state()/from_state() give a JSON-compatible state for a later artifact format.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from src.contracts.schemas import Product, User

CATEGORICAL_FIELDS: tuple[str, ...] = (
    "category_l1",
    "category_l2",
    "category_l3",
    "color",
    "age_group",
    "gender",
)
MISSING_INDEX = 0

# field -> (source object, attribute path from the top of the hierarchy down to the field)
_FIELD_SOURCES: dict[str, tuple[Literal["product", "user"], tuple[str, ...]]] = {
    "category_l1": ("product", ("category_l1",)),
    "category_l2": ("product", ("category_l1", "category_l2")),
    "category_l3": ("product", ("category_l1", "category_l2", "category_l3")),
    "color": ("product", ("color",)),
    "age_group": ("user", ("age_group",)),
    "gender": ("user", ("gender",)),
}
# Standard deviations at or below this (e.g. a single price) fall back to scale 1.0.
_MIN_PRICE_SCALE = 1e-12
_FLOAT32_MAX = float(np.finfo(np.float32).max)

Key = tuple[str, ...]
Row = tuple[User | None, Product]


@dataclass(frozen=True)
class EncodedBatch:
    """indices: int64 [n, len(CATEGORICAL_FIELDS)]; price: finite float32 [n]."""

    indices: NDArray[np.int64]
    price: NDArray[np.float32]


class _EncoderState(BaseModel):
    """Private serializable state; not a shared contract or artifact format."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_version: Literal[1]
    fields: list[str]
    vocabularies: dict[str, list[list[str]]]  # entry i has index i + 1
    price_mean: float
    price_scale: float

    @model_validator(mode="after")
    def _check(self) -> Self:
        if tuple(self.fields) != CATEGORICAL_FIELDS:
            raise ValueError(f"fields must be exactly {list(CATEGORICAL_FIELDS)}.")
        if set(self.vocabularies) != set(CATEGORICAL_FIELDS):
            raise ValueError("vocabularies must have exactly one entry per field.")
        for field, entries in self.vocabularies.items():
            depth = len(_FIELD_SOURCES[field][1])
            if any(len(e) != depth or any(_clean(p) != p for p in e) for e in entries):
                raise ValueError(f"Invalid vocabulary entry for {field}.")
            if len({tuple(e) for e in entries}) != len(entries):
                raise ValueError(f"Duplicate vocabulary entry for {field}.")
        if not math.isfinite(self.price_mean):
            raise ValueError("price_mean must be finite.")
        if not (math.isfinite(self.price_scale) and self.price_scale > 0):
            raise ValueError("price_scale must be finite and positive.")
        return self


def _clean(value: object) -> str | None:
    """Stripped string, or None for missing (None or blank)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Categorical attribute must be a string, got {type(value).__name__}.")
    stripped = value.strip()
    return stripped or None


def _key(field: str, user: User | None, product: Product) -> Key | None:
    source, attributes = _FIELD_SOURCES[field]
    obj = product if source == "product" else user
    if obj is None:
        return None
    parts = [_clean(getattr(obj, name)) for name in attributes]
    if any(part is None for part in parts):
        return None  # own value or an ancestor is missing
    return tuple(p for p in parts if p is not None)


def log_price(price: object) -> float:
    """log1p(price) as a finite float; rejects negative, non-finite or non-numeric input.

    Integers too large for a float use log(price), which equals log1p at that size.
    """
    if isinstance(price, bool) or not isinstance(price, int | float | np.integer | np.floating):
        raise ValueError(f"Price must be a number, got {type(price).__name__}.")
    if isinstance(price, int | np.integer):
        value = int(price)
        if value < 0:
            raise ValueError("Price must be nonnegative.")
        try:
            return math.log1p(value)
        except OverflowError:
            return math.log(value)
    number = float(price)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Price must be finite and nonnegative.")
    return math.log1p(number)


class AttributeEncoder:
    """Fitted, immutable attribute encoder. Build with fit() or from_state()."""

    def __init__(self, state: _EncoderState) -> None:
        self._state = state
        self._lookups: dict[str, dict[Key, int]] = {
            field: {tuple(e): i + 1 for i, e in enumerate(state.vocabularies[field])}
            for field in CATEGORICAL_FIELDS
        }

    @classmethod
    def fit(cls, rows: Iterable[Row]) -> "AttributeEncoder":
        """Fit vocabularies and price scaling on TRAIN rows only (one row per example)."""
        seen: dict[str, set[Key]] = {field: set() for field in CATEGORICAL_FIELDS}
        prices: list[float] = []
        for user, product in rows:
            for field in CATEGORICAL_FIELDS:
                key = _key(field, user, product)
                if key is not None:
                    seen[field].add(key)
            prices.append(log_price(product.price))
        if not prices:
            raise ValueError("Cannot fit the encoder on zero TRAIN rows.")
        values = np.asarray(prices, dtype=np.float64)
        mean = float(values.mean())
        std = float(values.std())
        scale = std if math.isfinite(std) and std > _MIN_PRICE_SCALE else 1.0
        state = _EncoderState(
            format_version=1,
            fields=list(CATEGORICAL_FIELDS),
            vocabularies={f: [list(k) for k in sorted(seen[f])] for f in CATEGORICAL_FIELDS},
            price_mean=mean,
            price_scale=scale,
        )
        return cls(state)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "AttributeEncoder":
        """Restore from to_state() output (e.g. after a JSON round trip); validates it."""
        return cls(_EncoderState.model_validate(dict(state)))

    def to_state(self) -> dict[str, Any]:
        """JSON-compatible copy of the fitted state."""
        return self._state.model_dump(mode="json")

    @property
    def field_sizes(self) -> dict[str, int]:
        """Number of indices per field including MISSING_INDEX (embedding table rows)."""
        return {f: len(self._state.vocabularies[f]) + 1 for f in CATEGORICAL_FIELDS}

    def normalize_price(self, price: object) -> float:
        z = (log_price(price) - self._state.price_mean) / self._state.price_scale
        # Clip so that float32 conversion can never overflow to infinity.
        return min(max(z, -_FLOAT32_MAX), _FLOAT32_MAX)

    def encode(self, rows: Iterable[Row]) -> EncodedBatch:
        """Encode rows in order (duplicates kept); unknown or missing values become 0."""
        indices: list[list[int]] = []
        prices: list[float] = []
        for user, product in rows:
            row = []
            for field in CATEGORICAL_FIELDS:
                key = _key(field, user, product)
                row.append(MISSING_INDEX if key is None else self._lookups[field].get(key, 0))
            indices.append(row)
            prices.append(self.normalize_price(product.price))
        index_array = np.asarray(indices, dtype=np.int64).reshape(-1, len(CATEGORICAL_FIELDS))
        price_array = np.asarray(prices, dtype=np.float32)
        if not np.isfinite(price_array).all():
            raise ValueError("Normalized prices must be finite.")
        return EncodedBatch(indices=index_array, price=price_array)

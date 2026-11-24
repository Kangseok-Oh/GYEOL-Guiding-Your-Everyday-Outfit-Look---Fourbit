"""DeepFM v2 feature encoder (Part C): profile + catalog + FeatureStore history + request time.

One encode path (encode_request) is shared by training replay and serving, so the
model never sees a feature at training time that Ranker.score cannot compute:

- user: user_id, age_group, gender from deps.users (persona is never read).
- candidate: product_id, category_l1/l2/l3, color, price bucket, normalized log price,
  item age at request_time (catalog registered_at; new-item flag uses
  recommendation.reranking.new_item_days).
- history: OnlineUserFeatures from the FeatureStore (src/contracts/features.py), i.e.
  recent_views (oldest -> newest), session_clicks and n_events_total. The multi-valued
  fields pool the recent views' l1/l3/color/price bucket; dense fields measure how
  well the candidate matches that history.

Not features: position (unknown when scoring; the model may learn a training-only
position bias), persona, simulator popularity/preferences, labels, future events.

Fitted state (vocabularies, price edges and dense standardization) comes from the
fitting rows only and is stored in the artifact; index 0 means missing / unknown in
every field. Vocabularies are sorted, so encoding does not depend on row order or
PYTHONHASHSEED.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Product, User

MISSING_INDEX = 0

# Embedding tables. History fields share the candidate's table so that FM dot products
# compare "what the user viewed" with "what the candidate is" in one space.
TABLES: tuple[str, ...] = (
    "user_id",
    "age_group",
    "gender",
    "product_id",
    "category_l1",
    "category_l2",
    "category_l3",
    "color",
    "price_bucket",
)
SINGLE_FIELDS: tuple[str, ...] = TABLES  # one field per table, same order
MULTI_FIELDS: dict[str, str] = {  # field -> shared table
    "hist_category_l1": "category_l1",
    "hist_category_l3": "category_l3",
    "hist_color": "color",
    "hist_price_bucket": "price_bucket",
}
DENSE_FIELDS: tuple[str, ...] = (
    "price",
    "hist_same_l1",
    "hist_same_l2",
    "hist_same_l3",
    "hist_same_color",
    "hist_same_price_bucket",
    "session_same_l3",
    "session_same_color",
    "hist_price_gap",
    "viewed_before",
    "has_history",
    "log_events_total",
    "log_recent_views",
    "log_session_clicks",
    "is_new",
    "log_item_age_days",
)
_PRODUCT_TABLES = ("product_id", "category_l1", "category_l2", "category_l3", "color")
_MIN_SCALE = 1e-6
_SECONDS_PER_DAY = 86400.0

Key = tuple[str, ...]


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _product_key(table: str, product: Product) -> Key | None:
    """Hierarchical keys: l2 = (l1, l2), l3 = (l1, l2, l3); missing ancestor -> None."""
    if table == "product_id":
        return (product.product_id,)
    if table == "color":
        color = _clean(product.color)
        return None if color is None else (color,)
    depth = {"category_l1": 1, "category_l2": 2, "category_l3": 3}[table]
    parts = [_clean(getattr(product, f"category_l{i}")) for i in range(1, depth + 1)]
    if any(p is None for p in parts):
        return None
    return tuple(p for p in parts if p is not None)


def _user_key(table: str, user: User) -> Key | None:
    if table == "user_id":
        return (user.user_id,)
    value = _clean(getattr(user, table))
    return None if value is None else (value,)


def log_price(price: int | float) -> float:
    if isinstance(price, bool) or not math.isfinite(float(price)) or price < 0:
        raise ValueError(f"Price must be finite and nonnegative, got {price!r}.")
    return math.log1p(float(price))


class _State(BaseModel):
    """Serializable fitted state (stored in artifact.json)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_version: Literal[2]
    vocabularies: dict[str, list[list[str]]]  # entry i has index i + 1
    price_edges: list[float]  # ascending interior edges on log1p price
    price_mean: float
    price_scale: float
    dense_mean: list[float]
    dense_scale: list[float]
    history_limit: int
    new_item_days: float

    @model_validator(mode="after")
    def _check(self) -> Self:
        if set(self.vocabularies) != set(TABLES):
            raise ValueError(f"vocabularies must cover exactly {list(TABLES)}.")
        for table, entries in self.vocabularies.items():
            if len({tuple(e) for e in entries}) != len(entries):
                raise ValueError(f"Duplicate vocabulary entry in {table}.")
        if self.price_edges != sorted(self.price_edges):
            raise ValueError("price_edges must be ascending.")
        if len(self.dense_mean) != len(DENSE_FIELDS) or len(self.dense_scale) != len(DENSE_FIELDS):
            raise ValueError("dense statistics must have one entry per dense field.")
        values = [self.price_mean, self.price_scale, *self.dense_mean, *self.dense_scale]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Normalization statistics must be finite.")
        if self.price_scale <= 0 or any(s <= 0 for s in self.dense_scale):
            raise ValueError("Scales must be positive.")
        if self.history_limit < 1 or self.new_item_days < 0:
            raise ValueError("history_limit must be >= 1 and new_item_days >= 0.")
        return self


@dataclass(frozen=True)
class EncodedRequest:
    """One request: n candidates share one history.

    single: int64 [n, len(SINGLE_FIELDS)]; history: int64 [len(MULTI_FIELDS), L]
    (0 = padding); dense: float32 [n, len(DENSE_FIELDS)] already standardized.
    """

    single: NDArray[np.int64]
    history: NDArray[np.int64]
    dense: NDArray[np.float32]


class _Catalog:
    """Per-product arrays in catalog order + one trailing neutral row for unknown IDs."""

    def __init__(self, encoder: "RankingEncoder", products: Sequence[Product]) -> None:
        ids = [p.product_id for p in products]
        if len(set(ids)) != len(ids):
            raise ValueError("Product IDs must be unique.")
        self.row: dict[str, int] = {pid: i for i, pid in enumerate(ids)}
        self.fallback = len(ids)
        n = len(ids) + 1
        self.indices = np.zeros((n, len(_PRODUCT_TABLES) + 1), dtype=np.int64)  # + bucket
        self.price = np.zeros(n, dtype=np.float64)  # standardized log price; fallback = mean
        self.registered = np.full(n, np.nan, dtype=np.float64)  # epoch seconds
        for i, p in enumerate(products):
            for j, table in enumerate(_PRODUCT_TABLES):
                self.indices[i, j] = encoder.index(table, _product_key(table, p))
            lp = log_price(p.price)
            self.indices[i, -1] = encoder.price_bucket(lp)
            self.price[i] = (lp - encoder.state.price_mean) / encoder.state.price_scale
            self.registered[i] = p.registered_at.timestamp()
        # attribute codes used for history matching (raw vocabulary indices; 0 never matches)
        self.attrs = self.indices[:, [1, 2, 3, 4, 5]]  # l1, l2, l3, color, bucket

    def rows(self, product_ids: Iterable[str]) -> NDArray[np.int64]:
        return np.fromiter((self.row.get(p, self.fallback) for p in product_ids), dtype=np.int64)


class RankingEncoder:
    """Fitted, immutable v2 encoder. Build with fit() or from_state()."""

    def __init__(self, state: _State) -> None:
        self.state = state
        self._lookup: dict[str, dict[Key, int]] = {
            t: {tuple(e): i + 1 for i, e in enumerate(state.vocabularies[t])} for t in TABLES
        }
        self._edges = np.asarray(state.price_edges, dtype=np.float64)
        self._dense_mean = np.asarray(state.dense_mean, dtype=np.float64)
        self._dense_scale = np.asarray(state.dense_scale, dtype=np.float64)

    # ---- fitting -------------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        rows: Sequence[tuple[str, str]],
        products: Sequence[Product],
        users: Sequence[User],
        *,
        price_buckets: int,
        id_min_count: int,
        history_limit: int,
        id_embeddings: bool = True,
        new_item_days: float,
    ) -> "RankingEncoder":
        """Fit vocabularies and price statistics on fitting rows (user_id, product_id) only.

        Attribute vocabularies come from the products seen in the fitting rows; ID
        vocabularies keep IDs with at least id_min_count fitting rows (none when
        id_embeddings is False: every ID then maps to MISSING_INDEX). Dense statistics
        are set to identity here; call with_dense_stats() on encoded fitting rows.
        """
        if not rows:
            raise ValueError("Cannot fit the encoder on zero rows.")
        if price_buckets < 1 or id_min_count < 1:
            raise ValueError("price_buckets and id_min_count must be >= 1.")
        by_pid = {p.product_id: p for p in products}
        by_uid = {u.user_id: u for u in users}
        user_counts: dict[str, int] = {}
        product_counts: dict[str, int] = {}
        for uid, pid in rows:
            user_counts[uid] = user_counts.get(uid, 0) + 1
            product_counts[pid] = product_counts.get(pid, 0) + 1
        seen: dict[str, set[Key]] = {t: set() for t in TABLES}
        prices: list[float] = []
        for pid, count in product_counts.items():
            product = by_pid.get(pid)
            if product is None:
                continue
            for table in _PRODUCT_TABLES:
                key = _product_key(table, product)
                if key is not None and (table != "product_id" or count >= id_min_count):
                    seen[table].add(key)
            prices.append(log_price(product.price))
        for uid, count in user_counts.items():
            user = by_uid.get(uid)
            if user is None:
                continue
            for table in ("user_id", "age_group", "gender"):
                key = _user_key(table, user)
                if key is not None and (table != "user_id" or count >= id_min_count):
                    seen[table].add(key)
        if not prices:
            raise ValueError("No fitting row has a catalog product.")
        if not id_embeddings:
            seen["user_id"], seen["product_id"] = set(), set()
        values = np.asarray(prices)
        quantiles = np.quantile(values, np.linspace(0, 1, price_buckets + 1)[1:-1])
        edges = sorted({float(q) for q in quantiles})
        n_buckets = len(edges) + 1
        seen["price_bucket"] = {(str(b),) for b in range(n_buckets)}
        std = float(values.std())
        state = _State(
            format_version=2,
            vocabularies={t: [list(k) for k in sorted(seen[t], key=_bucket_sort)] for t in TABLES},
            price_edges=edges,
            price_mean=float(values.mean()),
            price_scale=std if std > _MIN_SCALE else 1.0,
            dense_mean=[0.0] * len(DENSE_FIELDS),
            dense_scale=[1.0] * len(DENSE_FIELDS),
            history_limit=history_limit,
            new_item_days=float(new_item_days),
        )
        return cls(state)

    def with_dense_stats(self, raw_dense: NDArray[np.float64]) -> "RankingEncoder":
        """Return a copy whose dense standardization is fitted on raw (unscaled) rows."""
        if raw_dense.ndim != 2 or raw_dense.shape[1] != len(DENSE_FIELDS) or len(raw_dense) == 0:
            raise ValueError("raw_dense must be a nonempty [n, len(DENSE_FIELDS)] array.")
        mean = raw_dense.mean(axis=0)
        std = raw_dense.std(axis=0)
        scale = np.where(std > _MIN_SCALE, std, 1.0)
        state = self.state.model_copy(
            update={
                "dense_mean": [float(v) for v in mean],
                "dense_scale": [float(v) for v in scale],
            }
        )
        return RankingEncoder(_State.model_validate(state.model_dump()))

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "RankingEncoder":
        return cls(_State.model_validate(dict(state)))

    def to_state(self) -> dict[str, Any]:
        return self.state.model_dump(mode="json")

    @property
    def table_sizes(self) -> dict[str, int]:
        """Rows per embedding table including MISSING_INDEX."""
        return {t: len(self.state.vocabularies[t]) + 1 for t in TABLES}

    def index(self, table: str, key: Key | None) -> int:
        return MISSING_INDEX if key is None else self._lookup[table].get(key, MISSING_INDEX)

    def price_bucket(self, log_price_value: float) -> int:
        bucket = int(np.searchsorted(self._edges, log_price_value, side="right"))
        return self._lookup["price_bucket"].get((str(bucket),), MISSING_INDEX)

    def catalog(self, products: Sequence[Product]) -> _Catalog:
        """Precompute product arrays once (serving: at load; training: once per run)."""
        return _Catalog(self, products)

    def user_indices(self, user: User | None) -> tuple[int, int, int]:
        if user is None:
            return (MISSING_INDEX, MISSING_INDEX, MISSING_INDEX)
        fields = ("user_id", "age_group", "gender")
        uid, age, gender = (self.index(t, _user_key(t, user)) for t in fields)
        return (uid, age, gender)

    # ---- encoding ------------------------------------------------------------------
    def raw_request(
        self,
        catalog: _Catalog,
        user: User | None,
        state: OnlineUserFeatures,
        product_ids: Sequence[str],
        request_time: datetime,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        """Unscaled (single, history, dense) for one request; see encode_request."""
        n = len(product_ids)
        rows = catalog.rows(product_ids)
        single = np.empty((n, len(SINGLE_FIELDS)), dtype=np.int64)
        single[:, 0:3] = self.user_indices(user)
        single[:, 3:] = catalog.indices[rows]

        limit = self.state.history_limit
        recent = list(state.recent_views)[-limit:]
        hist_rows = catalog.rows(recent)
        known = hist_rows[hist_rows != catalog.fallback]
        hist_attrs = catalog.attrs[known]  # [h, 5] l1, l2, l3, color, bucket
        history = np.zeros((len(MULTI_FIELDS), limit), dtype=np.int64)
        h = len(known)
        if h:
            history[0, :h] = hist_attrs[:, 0]  # l1
            history[1, :h] = hist_attrs[:, 2]  # l3
            history[2, :h] = hist_attrs[:, 3]  # color
            history[3, :h] = hist_attrs[:, 4]  # bucket

        cand = catalog.attrs[rows]  # [n, 5]
        dense = np.zeros((n, len(DENSE_FIELDS)), dtype=np.float64)
        dense[:, 0] = catalog.price[rows]
        if h:
            same = (cand[:, None, :] == hist_attrs[None, :, :]) & (cand[:, None, :] != 0)
            frac = same.mean(axis=1)  # [n, 5]
            dense[:, 1:6] = frac
            dense[:, 8] = np.abs(catalog.price[rows] - catalog.price[known].mean())
            dense[:, 10] = 1.0
        session_rows = catalog.rows(state.session_clicks)
        session_rows = session_rows[session_rows != catalog.fallback]
        if len(session_rows):
            s_attrs = catalog.attrs[session_rows]
            for col, attr in ((6, 2), (7, 3)):  # l3, color
                match = (cand[:, None, attr] == s_attrs[None, :, attr]) & (cand[:, None, attr] != 0)
                dense[:, col] = match.mean(axis=1)
        viewed = set(recent)
        dense[:, 9] = [1.0 if pid in viewed else 0.0 for pid in product_ids]
        dense[:, 11] = math.log1p(state.n_events_total)
        dense[:, 12] = math.log1p(len(recent))
        dense[:, 13] = math.log1p(state.session_click_count)
        age_days = (request_time.timestamp() - catalog.registered[rows]) / _SECONDS_PER_DAY
        known_age = np.isfinite(age_days)
        age = np.where(known_age, age_days, -1.0)
        dense[:, 14] = ((age >= 0) & (age <= self.state.new_item_days)).astype(np.float64)
        dense[:, 15] = np.log1p(np.clip(age, 0.0, None))
        return single, history, dense

    def scale_dense(self, raw: NDArray[np.float64]) -> NDArray[np.float32]:
        scaled = (raw - self._dense_mean) / self._dense_scale
        return np.clip(scaled, -1e4, 1e4).astype(np.float32)

    def encode_request(
        self,
        catalog: _Catalog,
        user: User | None,
        state: OnlineUserFeatures,
        product_ids: Sequence[str],
        request_time: datetime,
    ) -> EncodedRequest:
        """Encode one scoring request; candidates keep their order (duplicates kept)."""
        single, history, raw = self.raw_request(catalog, user, state, product_ids, request_time)
        return EncodedRequest(single=single, history=history, dense=self.scale_dense(raw))


def _bucket_sort(key: Key) -> tuple[int, str]:
    """Numeric order for price bucket keys, lexical for everything else."""
    return (int(key[0]), "") if key and key[0].isdigit() else (0, "\x00".join(key))

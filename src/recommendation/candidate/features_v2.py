"""Two-Tower v2 feature encoding (명세 4.3 Stage 1). torch-free: shared by training,
offline item-vector precomputation and FAISS serving.

Item Tower input (category + attributes + price):
  l1, l2       category_l1, category_l2
  cell         (category_l1, category_l3) tuple - l3 names repeat across l1
  color        product color
  price        quantile bucket (price_buckets from config; edges fitted on the catalog)
  z_price      standardized log(1 + price) (mean/std fitted on the catalog)
User Tower input (behaviour sequence + profile):
  history      <= history_limit OnlineUserFeatures.recent_views, encoded with the item
               categorical fields above (same vocabularies) plus z_price
  profile      age_group, gender from contracts.schemas.User (ModelDeps.users)
Never used: item/user IDs, persona (simulator-hidden), image, newness (query-time
dependent; would make precomputed FAISS vectors stale - Part D injects new items).

Index 0 of every vocabulary is UNKNOWN (zero row, no gradient). Vocabularies, price edges
and price statistics are FITTED on products registered at or before the cutoff and on
users signed up by then, then stored in the model artifact - they are not configuration.
"""

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.contracts.schemas import Event, Product, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate.evaluate import frame_to_events

UNKNOWN = 0
ITEM_FIELDS = ("l1", "l2", "cell", "color", "price")
PROFILE_FIELDS = ("age_group", "gender")
IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float32]


def _aware(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware.")
    return stamp


def _lookup(values: Sequence[Any], key: Any) -> int:
    i = bisect.bisect_left(values, key)
    return i + 1 if i < len(values) and values[i] == key else UNKNOWN


@dataclass(frozen=True)
class VocabV2:
    cutoff: datetime
    l1: tuple[str, ...]
    l2: tuple[str, ...]
    cells: tuple[tuple[str, str], ...]
    colors: tuple[str, ...]
    price_edges: tuple[float, ...]
    log_price_mean: float
    log_price_std: float
    age_groups: tuple[str, ...]
    genders: tuple[str, ...]

    @classmethod
    def build(
        cls,
        products: Iterable[Product],
        users: Iterable[User],
        cutoff: datetime,
        price_buckets: int,
    ) -> "VocabV2":
        if price_buckets < 1:
            raise ValueError("price_buckets must be >= 1.")
        stamp = _aware(cutoff)
        eligible = [p for p in products if _aware(p.registered_at) <= stamp]
        known_users = [u for u in users if _aware(u.signup_at) <= stamp]
        if not eligible:
            raise ValueError("No products registered at or before the cutoff.")
        prices = np.array(sorted(p.price for p in eligible), dtype=np.float64)
        logs = np.log1p(prices)
        std = float(logs.std())
        return cls(
            cutoff=stamp.to_pydatetime(),
            l1=tuple(sorted({p.category_l1 for p in eligible})),
            l2=tuple(sorted({p.category_l2 for p in eligible})),
            cells=tuple(sorted({(p.category_l1, p.category_l3) for p in eligible})),
            colors=tuple(sorted({p.color for p in eligible})),
            price_edges=tuple(
                float(x)
                for x in np.quantile(prices, [i / price_buckets for i in range(1, price_buckets)])
            ),
            log_price_mean=float(logs.mean()),
            log_price_std=std if std > 0 else 1.0,
            age_groups=tuple(sorted({u.age_group for u in known_users})),
            genders=tuple(sorted({u.gender for u in known_users})),
        )

    @property
    def item_sizes(self) -> tuple[int, ...]:
        """Embedding rows per ITEM_FIELDS entry, UNKNOWN included."""
        buckets = len(self.price_edges) + 1
        return (len(self.l1) + 1, len(self.l2) + 1, len(self.cells) + 1,
                len(self.colors) + 1, buckets + 1)  # fmt: skip

    @property
    def profile_sizes(self) -> tuple[int, int]:
        return len(self.age_groups) + 1, len(self.genders) + 1

    def price_bucket(self, price: float) -> int:
        if not math.isfinite(price) or price < 0:
            return UNKNOWN
        return 1 + int(np.searchsorted(np.asarray(self.price_edges), price, side="right"))

    def z_price(self, price: float) -> float:
        if not math.isfinite(price) or price < 0:
            return 0.0
        return float((math.log1p(price) - self.log_price_mean) / self.log_price_std)

    def encode_item(self, product: Product) -> tuple[tuple[int, ...], float]:
        fields = (
            _lookup(self.l1, product.category_l1),
            _lookup(self.l2, product.category_l2),
            _lookup(self.cells, (product.category_l1, product.category_l3)),
            _lookup(self.colors, product.color),
            self.price_bucket(float(product.price)),
        )
        return fields, self.z_price(float(product.price))

    def encode_profile(self, user: User | None) -> tuple[int, int]:
        if user is None:
            return UNKNOWN, UNKNOWN
        return _lookup(self.age_groups, user.age_group), _lookup(self.genders, user.gender)

    def to_json(self) -> dict[str, Any]:
        return {
            "cutoff": self.cutoff.isoformat(),
            "l1": list(self.l1),
            "l2": list(self.l2),
            "cells": [list(c) for c in self.cells],
            "colors": list(self.colors),
            "price_edges": list(self.price_edges),
            "log_price_mean": self.log_price_mean,
            "log_price_std": self.log_price_std,
            "age_groups": list(self.age_groups),
            "genders": list(self.genders),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "VocabV2":
        return cls(
            cutoff=_aware(datetime.fromisoformat(str(data["cutoff"]))).to_pydatetime(),
            l1=tuple(data["l1"]),
            l2=tuple(data["l2"]),
            cells=tuple((str(a), str(b)) for a, b in data["cells"]),
            colors=tuple(data["colors"]),
            price_edges=tuple(float(x) for x in data["price_edges"]),
            log_price_mean=float(data["log_price_mean"]),
            log_price_std=float(data["log_price_std"]),
            age_groups=tuple(data["age_groups"]),
            genders=tuple(data["genders"]),
        )


class ItemTable:
    """Encoded catalog. ``ids`` = products registered at or before the vocab cutoff, sorted
    by product_id; that order is the FAISS row order. Every catalog product (eligible or
    not) is encodable for user history."""

    def __init__(self, vocab: VocabV2, products: Iterable[Product]) -> None:
        catalog = sorted(products, key=lambda p: p.product_id)
        if len({p.product_id for p in catalog}) != len(catalog):
            raise ValueError("Duplicate product_id in catalog.")
        self.vocab = vocab
        self._encoded = {p.product_id: vocab.encode_item(p) for p in catalog}
        self.registered = {p.product_id: _aware(p.registered_at) for p in catalog}
        cutoff = _aware(vocab.cutoff)
        self.ids: list[str] = [
            p.product_id for p in catalog if self.registered[p.product_id] <= cutoff
        ]
        self.position = {pid: i for i, pid in enumerate(self.ids)}
        fields = np.array([self._encoded[pid][0] for pid in self.ids], dtype=np.int64)
        self.fields: IntArray = fields.reshape(len(self.ids), len(ITEM_FIELDS))
        self.z: FloatArray = np.array([self._encoded[pid][1] for pid in self.ids], dtype=np.float32)
        self.registered_ns = np.array(
            [self.registered[pid].value for pid in self.ids], dtype=np.int64
        )

    def __len__(self) -> int:
        return len(self.ids)

    def encode_history(self, product_ids: Sequence[str]) -> tuple[IntArray, FloatArray]:
        """Viewed products (oldest -> newest) -> ([L, 5] fields, [L] z). Off-catalog ids
        carry no evidence and are dropped. Used identically in training and serving."""
        rows = [self._encoded[pid] for pid in product_ids if pid in self._encoded]
        fields = np.array([r[0] for r in rows], dtype=np.int64).reshape(len(rows), len(ITEM_FIELDS))
        return fields, np.array([r[1] for r in rows], dtype=np.float32)


def pad_histories(
    histories: Sequence[tuple[IntArray, FloatArray]], limit: int
) -> tuple[IntArray, FloatArray, NDArray[np.bool_]]:
    """[B, limit, 5] fields, [B, limit] z, [B, limit] mask; newest views kept."""
    fields = np.zeros((len(histories), limit, len(ITEM_FIELDS)), dtype=np.int64)
    z = np.zeros((len(histories), limit), dtype=np.float32)
    mask = np.zeros((len(histories), limit), dtype=bool)
    for row, (f, zz) in enumerate(histories):
        f, zz = f[-limit:], zz[-limit:]
        fields[row, : len(f)] = f
        z[row, : len(zz)] = zz
        mask[row, : len(f)] = True
    return fields, z, mask


@dataclass(frozen=True)
class SampledExample:
    """One Part A 1:4 group with ONE recommendation cutoff (session start).

    candidates[0] = purchased item; candidates[1:] = Part A's uniform random negatives that
    are still eligible at eligibility_time (= min(session start, vocab cutoff))."""

    user_id: str
    session_id: str
    query_time: datetime
    eligibility_time: datetime
    candidates: tuple[int, ...]  # ItemTable positions
    history: tuple[str, ...]  # recent_views strictly before query_time
    profile: tuple[int, int]


def build_sampled_examples(
    events: pd.DataFrame,
    samples: pd.DataFrame,
    table: ItemTable,
    users: Mapping[str, User],
    *,
    history_limit: int,
    window: tuple[datetime, datetime] | None = None,
) -> tuple[list[SampledExample], dict[str, int]]:
    """Attach history/profile to Part A's TwoTowerSample groups (1 positive : 4 negatives).

    window=None: TRAIN - every event must precede the vocab cutoff.
    window=(start, end): VALID - groups whose purchase session starts in [start, end);
        history may use supplied events strictly before each session start.
    Groups/negatives that are not eligible at the example cutoff are dropped and counted.
    """
    cutoff = _aware(table.vocab.cutoff)
    if events["timestamp"].dt.tz is None or samples["timestamp"].dt.tz is None:
        raise ValueError("Timestamps must be timezone-aware.")
    if window is None and len(events) and events["timestamp"].max() >= cutoff:
        raise ValueError("TRAIN events at/after the vocab cutoff (leakage).")
    if window is not None and len(events) and events["timestamp"].max() >= _aware(window[1]):
        raise ValueError("Events at/after the window end were supplied (leakage).")
    ordered = events.sort_values(["timestamp", "event_id"], kind="stable")
    stamps = pd.DatetimeIndex(ordered["timestamp"])
    session_start = ordered.groupby("session_id")["timestamp"].min()
    buys = ordered.loc[
        ordered["event_type"] == "purchase", ["user_id", "product_id", "timestamp", "session_id"]
    ]
    buy_key = buys.drop_duplicates(["user_id", "product_id", "timestamp"], keep=False)
    stats = {"groups": 0, "positive_unmatched": 0, "outside_window": 0,
             "positive_not_eligible": 0, "negatives_dropped": 0, "no_negative_left": 0,
             "examples": 0, "examples_empty_history": 0, "negatives_kept": 0}  # fmt: skip
    pos = samples.loc[samples["label"] == 1]
    neg = samples.loc[samples["label"] == 0]
    stats["groups"] = len(pos)
    merged = pos.merge(buy_key, on=["user_id", "product_id", "timestamp"], how="left")
    stats["positive_unmatched"] = int(merged["session_id"].isna().sum())
    merged = merged.dropna(subset=["session_id"])
    merged["query_time"] = merged["session_id"].map(session_start)
    if window is not None:
        inside = (merged["query_time"] >= _aware(window[0])) & (
            merged["timestamp"] < _aware(window[1])
        )
        stats["outside_window"] = int((~inside).sum())
        merged = merged.loc[inside]
    negatives = {
        k: list(g["product_id"]) for k, g in neg.groupby(["user_id", "timestamp"], sort=False)
    }
    merged = merged.sort_values(["query_time", "user_id", "timestamp", "product_id"], kind="stable")
    store = InMemoryFeatureStore(HistoryFeatureUpdater(history_limit))
    examples: list[SampledExample] = []
    consumed = 0
    for row in merged.itertuples(index=False):
        query = row.query_time
        upto = int(stamps.searchsorted(query, side="left"))
        if upto > consumed:
            batch: list[Event] = frame_to_events(ordered.iloc[consumed:upto])
            store.ingest(batch)
            consumed = upto
        eligible_at = min(query, cutoff)
        target = str(row.product_id)
        if target not in table.position or table.registered[target] > eligible_at:
            stats["positive_not_eligible"] += 1
            continue
        kept = []
        for pid in negatives.get((row.user_id, row.timestamp), []):
            if pid in table.position and table.registered[pid] <= eligible_at and pid != target:
                kept.append(table.position[pid])
            else:
                stats["negatives_dropped"] += 1
        if not kept:
            stats["no_negative_left"] += 1
            continue
        history = tuple(store.get(str(row.user_id)).recent_views)
        stats["examples_empty_history"] += int(not table.encode_history(history)[0].size)
        stats["negatives_kept"] += len(kept)
        examples.append(
            SampledExample(
                user_id=str(row.user_id),
                session_id=str(row.session_id),
                query_time=query.to_pydatetime(),
                eligibility_time=eligible_at.to_pydatetime(),
                candidates=(table.position[target], *kept),
                history=history,
                profile=table.vocab.encode_profile(users.get(str(row.user_id))),
            )
        )
    stats["examples"] = len(examples)
    return examples, stats


class UniformNegativeSampler:
    """Fresh uniform random negatives per epoch at the protocol ratio (명세 8장 1:4).

    For each example: ``ratio`` distinct items drawn uniformly from products registered at
    or before the example's eligibility_time, excluding the positive and every item the
    user purchased strictly before the example's query_time (Part A's exclusion rule,
    applied at our single recommendation cutoff). Deterministic for a given seed.
    """

    def __init__(
        self,
        table: ItemTable,
        examples: Sequence[SampledExample],
        purchases: pd.DataFrame,
    ) -> None:
        self._order = np.argsort(table.registered_ns, kind="stable")
        self._sorted_ns = table.registered_ns[self._order]
        self._n_eligible = np.searchsorted(
            self._sorted_ns,
            np.array([pd.Timestamp(e.eligibility_time).value for e in examples], dtype=np.int64),
            side="right",
        )
        bought: dict[str, list[tuple[int, int]]] = {}
        for row in purchases.itertuples(index=False):
            pos = table.position.get(str(row.product_id))
            if pos is not None:
                bought.setdefault(str(row.user_id), []).append(
                    (pd.Timestamp(row.timestamp).value, pos)
                )
        self._excluded: list[frozenset[int]] = []
        for e in examples:
            query_ns = pd.Timestamp(e.query_time).value
            past = {pos for ts, pos in bought.get(e.user_id, []) if ts < query_ns}
            self._excluded.append(frozenset(past | {e.candidates[0]}))

    def sample(self, seed: int, ratio: int) -> IntArray:
        """[N, ratio] item positions; raises if an example has too few eligible items."""
        rng = np.random.default_rng(seed)
        out = np.empty((len(self._excluded), ratio), dtype=np.int64)
        for row, (n, excluded) in enumerate(zip(self._n_eligible, self._excluded, strict=True)):
            if n - len(excluded) < ratio:
                raise ValueError("Too few eligible negatives for an example.")
            chosen: list[int] = []
            while len(chosen) < ratio:
                for rank in rng.integers(0, n, size=2 * ratio):
                    pos = int(self._order[rank])
                    if pos not in excluded and pos not in chosen:
                        chosen.append(pos)
                        if len(chosen) == ratio:
                            break
            out[row] = chosen
        return out

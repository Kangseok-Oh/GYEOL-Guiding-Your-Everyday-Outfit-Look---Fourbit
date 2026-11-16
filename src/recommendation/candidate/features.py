"""Deterministic feature encoding for the feature-aware Two-Tower (Part C, Step 3).

Item features (no item IDs, no color/image: the simulator has no per-item, color or
image effect on purchases):
  l1    category_l1
  cell  (category_l1, category_l3) tuple - l3 names repeat across l1, so l3 is never
        encoded alone or as a joined string
  price PRICE_BUCKETS quantile buckets of eligible-catalog prices at the vocabulary cutoff
Newness is deliberately absent from v1: it depends on the query time and would make item
vectors non-precomputable.

Index 0 of every vocabulary is UNKNOWN (category/cell absent at the vocabulary cutoff,
or a product missing from the catalog). Vocabularies use only catalog attributes of
products registered at or before the cutoff: no event, label or VALID information.

An item's feature triple (l1, cell, price) is its GROUP. Items in the same group share one
modelled vector and therefore one score; scoring is done once per group. Exact
catalog-aware softmax needs n_g(t), the number of products of group g registered at or
before t, which ItemGroups.counts_at(t) provides.
"""

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from src.contracts.schemas import Event, Product
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import RECENT_VIEWS_LIMIT, HistoryFeatureUpdater
from src.recommendation.candidate.evaluate import frame_to_events

PRICE_BUCKETS = 5  # quantile buckets (predeclared; edges come from the catalog only)
UNKNOWN = 0
N_FIELDS = 3  # (l1, cell, price)
Cell = tuple[str, str]
Triple = tuple[int, int, int]


def _aware(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware.")
    return stamp


@dataclass(frozen=True)
class FeatureVocab:
    """Deterministic vocabularies (sorted, UNKNOWN = 0) frozen at ``cutoff``."""

    cutoff: datetime
    l1: tuple[str, ...]
    cells: tuple[Cell, ...]
    price_edges: tuple[float, ...]  # len = PRICE_BUCKETS - 1, ascending

    @classmethod
    def build(cls, products: Iterable[Product], cutoff: datetime) -> "FeatureVocab":
        eligible = [p for p in products if _aware(p.registered_at) <= _aware(cutoff)]
        if not eligible:
            raise ValueError("No products registered at or before the vocabulary cutoff.")
        prices = np.array(sorted(p.price for p in eligible), dtype=np.float64)
        quantiles = [i / PRICE_BUCKETS for i in range(1, PRICE_BUCKETS)]
        edges = tuple(float(x) for x in np.quantile(prices, quantiles))
        return cls(
            cutoff=_aware(cutoff).to_pydatetime(),
            l1=tuple(sorted({p.category_l1 for p in eligible})),
            cells=tuple(sorted({(p.category_l1, p.category_l3) for p in eligible})),
            price_edges=edges,
        )

    @property
    def sizes(self) -> tuple[int, int, int]:
        """Embedding table sizes including the UNKNOWN row."""
        return len(self.l1) + 1, len(self.cells) + 1, PRICE_BUCKETS + 1

    def price_bucket(self, price: float) -> int:
        """1..PRICE_BUCKETS; a price equal to an edge falls in the upper bucket."""
        if not math.isfinite(price) or price < 0:
            return UNKNOWN
        return 1 + int(np.searchsorted(np.asarray(self.price_edges), price, side="right"))

    def encode(self, product: Product) -> Triple:
        l1 = _lookup(self.l1, product.category_l1)
        cell = _lookup(self.cells, (product.category_l1, product.category_l3))
        return l1, cell, self.price_bucket(float(product.price))


def _lookup(values: Sequence[Any], key: Any) -> int:
    """Binary search in a sorted tuple; UNKNOWN when absent."""
    i = bisect.bisect_left(values, key)
    return i + 1 if i < len(values) and values[i] == key else UNKNOWN


class ItemGroups:
    """Unique feature triples of the eligible catalog and per-group registration times."""

    def __init__(self, vocab: FeatureVocab, products: Iterable[Product]) -> None:
        self.vocab = vocab
        catalog = sorted(products, key=lambda p: p.product_id)
        if len({p.product_id for p in catalog}) != len(catalog):
            raise ValueError("Duplicate product_id in catalog.")
        self.product_triple: dict[str, Triple] = {p.product_id: vocab.encode(p) for p in catalog}
        self.product_registered: dict[str, pd.Timestamp] = {
            p.product_id: _aware(p.registered_at) for p in catalog
        }
        eligible = [p for p in catalog if _aware(p.registered_at) <= _aware(vocab.cutoff)]
        self.triples: tuple[Triple, ...] = tuple(
            sorted({self.product_triple[p.product_id] for p in eligible})
        )
        self.group_index = {t: g for g, t in enumerate(self.triples)}
        self.ids: list[str] = [p.product_id for p in eligible]  # sorted by product_id
        self.item_group = np.array(
            [self.group_index[self.product_triple[pid]] for pid in self.ids], dtype=np.int64
        )
        # Exact cumulative counts: row r = products registered at or before the r-th
        # distinct registration time (row 0 = nothing registered yet).
        reg = np.array([_aware(p.registered_at).value for p in eligible], dtype=np.int64)
        self._stamps, inverse = np.unique(reg, return_inverse=True)
        per_stamp = np.zeros((len(self._stamps) + 1, len(self.triples)), dtype=np.int64)
        np.add.at(per_stamp, (inverse + 1, self.item_group), 1)
        self._count_table = np.cumsum(per_stamp, axis=0)

    def __len__(self) -> int:
        return len(self.triples)

    def features(self) -> torch.Tensor:
        """LongTensor [G, 3] of group feature triples (row order = group index)."""
        return torch.tensor(self.triples, dtype=torch.long).reshape(-1, N_FIELDS)

    def count_row(self, at: datetime) -> int:
        """Row of the count table for eligibility time ``at`` (<= vocab cutoff)."""
        if _aware(at) > _aware(self.vocab.cutoff):
            raise ValueError("Eligibility time cannot be after the vocabulary cutoff.")
        return int(np.searchsorted(self._stamps, _aware(at).value, side="right"))

    def counts_at(self, at: datetime) -> NDArray[np.int64]:
        """n_g(at): products per group registered at or before ``at`` (<= vocab cutoff)."""
        counts: NDArray[np.int64] = self._count_table[self.count_row(at)].copy()
        return counts

    def example_counts(self, examples: Sequence["TrainingExample"]) -> torch.Tensor:
        """[B, G] softmax denominators n_g(eligibility_time) - the ONLY source of counts
        for training/selection, so the denominator always shares the example's cutoff."""
        rows = [self.count_row(e.eligibility_time) for e in examples]
        return torch.from_numpy(self._count_table[rows])

    def encode_history(self, product_ids: Sequence[str]) -> list[Triple]:
        """Viewed products -> triples via catalog attributes, oldest -> newest.

        Products absent from the catalog carry no evidence and are dropped (so a history
        of only unknown products is empty). Known products with attributes unseen at the
        vocabulary cutoff keep their known fields; unseen fields are UNKNOWN (zero).
        Training (build_examples) and serving (FeatureCandidateGenerator) both use this.
        """
        return [self.product_triple[pid] for pid in product_ids if pid in self.product_triple]


def history_tensor(
    histories: Sequence[Sequence[Triple]], limit: int = RECENT_VIEWS_LIMIT
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to [B, limit, 3] (newest kept) and a bool mask; empty histories are all-False."""
    batch = torch.zeros((len(histories), limit, N_FIELDS), dtype=torch.long)
    mask = torch.zeros((len(histories), limit), dtype=torch.bool)
    for row, history in enumerate(histories):
        kept = list(history)[-limit:]
        if kept:
            batch[row, : len(kept)] = torch.tensor(kept, dtype=torch.long)
            mask[row, : len(kept)] = True
    return batch, mask


@dataclass(frozen=True)
class TrainingExample:
    """One purchase prediction with a SINGLE recommendation cutoff.

    query_time        session start = the recommendation cutoff. History uses events
                      strictly before it; nothing at/after it is visible.
    eligibility_time  min(query_time, vocab cutoff): the catalog the model can rank at
                      that cutoff (its catalog is frozen at the vocab cutoff). The target
                      and every softmax-denominator product are registered at or before it.
    """

    user_id: str
    session_id: str
    query_time: datetime
    eligibility_time: datetime
    target: str  # purchased product_id
    target_group: int
    history: tuple[Triple, ...]


def build_examples(
    events: pd.DataFrame,
    groups: ItemGroups,
    *,
    window: tuple[datetime, datetime] | None = None,
    limit: int = RECENT_VIEWS_LIMIT,
) -> tuple[list[TrainingExample], dict[str, int]]:
    """Leakage-safe purchase examples; one cutoff (session start) per example.

    window=None (TRAIN): every event must be strictly before the vocab cutoff; targets are
        all purchases. Used for optimization.
    window=(start, end) (VALID): targets are purchases in sessions that START in
        [start, end) (sessions begun earlier are excluded and counted, as in rolling
        evaluation); history may use any supplied event strictly before each session start
        (observed VALID-period behaviour included, never the target session or later).
        Every supplied event must be before ``end``.

    History = recent_views after replaying events strictly before query_time through
    HistoryFeatureUpdater (serving's updater). Targets are dropped and counted, never
    repaired, when registered after the query time or outside the model's frozen catalog.
    """
    if events["timestamp"].dt.tz is None:
        raise ValueError("events.timestamp must be timezone-aware.")
    cutoff = _aware(groups.vocab.cutoff)
    if window is None:
        if len(events) and events["timestamp"].max() >= cutoff:
            raise ValueError("Training events at/after the vocabulary cutoff (leakage).")
    else:
        start, end = _aware(window[0]), _aware(window[1])
        if not start < end:
            raise ValueError("window start must precede end.")
        if len(events) and events["timestamp"].max() >= end:
            raise ValueError("Events at/after the window end were supplied (leakage).")
    ordered = events.sort_values(["timestamp", "event_id"], kind="stable")
    stamps = pd.DatetimeIndex(ordered["timestamp"])
    session_start = ordered.groupby("session_id")["timestamp"].min()
    buys = ordered.loc[ordered["event_type"] == "purchase"].copy()
    buys["query_time"] = buys["session_id"].map(session_start)
    stats = {
        "purchases": len(buys),
        "sessions_started_before_window": 0,
        "target_registered_after_query_time": 0,
        "target_outside_model_catalog": 0,
        "target_unknown": 0,
        "examples": 0,
        "examples_empty_history": 0,
    }
    if window is not None:
        in_window = (buys["timestamp"] >= start) & (buys["timestamp"] < end)
        early = in_window & (buys["query_time"] < start)
        stats["sessions_started_before_window"] = int(buys.loc[early, "session_id"].nunique())
        stats["purchases_in_window"] = int(in_window.sum())
        buys = buys.loc[in_window & ~early]
        stats["purchases"] = len(buys)
    buys = buys.sort_values(["query_time", "user_id", "event_id"], kind="stable")
    store = InMemoryFeatureStore(HistoryFeatureUpdater(limit))
    examples: list[TrainingExample] = []
    consumed = 0
    for row in buys.itertuples(index=False):
        upto = int(stamps.searchsorted(row.query_time, side="left"))  # strictly before
        if upto > consumed:
            batch: list[Event] = frame_to_events(ordered.iloc[consumed:upto])
            store.ingest(batch)
            consumed = upto
        pid = str(row.product_id)
        registered = groups.product_registered.get(pid)
        triple = groups.product_triple.get(pid)
        group = groups.group_index.get(triple) if triple is not None else None
        if registered is None:  # not in the catalog at all
            stats["target_unknown"] += 1
            continue
        if registered > row.query_time:
            stats["target_registered_after_query_time"] += 1
            continue
        if registered > cutoff:
            stats["target_outside_model_catalog"] += 1
            continue
        if group is None:  # cannot happen for products registered by the cutoff
            stats["target_unknown"] += 1
            continue
        history = tuple(groups.encode_history(store.get(str(row.user_id)).recent_views))
        stats["examples_empty_history"] += int(not history)
        examples.append(
            TrainingExample(
                user_id=str(row.user_id),
                session_id=str(row.session_id),
                query_time=row.query_time.to_pydatetime(),
                eligibility_time=min(row.query_time, cutoff).to_pydatetime(),
                target=pid,
                target_group=group,
                history=history,
            )
        )
    stats["examples"] = len(examples)
    return examples, stats

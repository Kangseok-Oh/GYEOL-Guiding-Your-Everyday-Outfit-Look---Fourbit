"""Count-based category candidate retrievers and shared Top-K engine (Part C, Step 2).

PREDECLARED before any VALID evaluation (no tuning on VALID):

Cell        c = (category_l1, category_l3) as a tuple. l3 names repeat across l1 (and the
            simulator matches preferred l3 by name), so a cell is never keyed by l3 alone
            and never by a joined string.
Catalog     products with registered_at <= data_cutoff (VALID snapshot: train_end ->
            94,739 products). n_c = number of such products in cell c.
Global      g_c = (TRAIN purchases in c + GLOBAL_LAPLACE) / (TRAIN purchases + GLOBAL_LAPLACE*C)
            over the C non-empty eligible cells.

V1 purchase_history  p(c|u) = (n_uc + ALPHA*g_c) / (N_u + ALPHA), n_uc = the user's TRAIN
                     purchases in c (frozen model statistic: the online contract has no
                     purchase history). Item score = p(c|u) / n_c.
V2 view_history      Same formula with n_uc counted over OnlineUserFeatures.recent_views
                     (<= 20, built by HistoryFeatureUpdater from events before the query
                     cutoff). Item score = p(c|u) / n_c.
V3 conversion        Exposure-conditional purchase rate from Part A's ranking samples
                     (impression rows, ``purchased`` label = A's attribution rule):
                     r_c  = (buy_c + CELL_PRIOR*r0) / (imp_c + CELL_PRIOR), r0 = global rate
                     r_uc = (buy_uc + USER_PRIOR*r_c) / (imp_uc + USER_PRIOR)
                     per-user counts are frozen TRAIN statistics (never online features).
                     Item score = r_uc (NOT divided by n_c: a per-impression conversion
                     estimate, conditional on the logging policy, not unbiased preference).
cell_popularity      Non-personal: item score = g_c / n_c for every user.

Personal variants (V1-V3) return [] when the user has no evidence of that kind
(contract: cold start is the ReRanker's job). Non-personal baselines serve every user.

Ranking (all retrievers, including baselines.py): score descending; ties by a per-user
pseudo-random key  sha256(product_id)[:8] XOR sha256("user:" + user_id)[:8]  ascending,
then product_id. Deterministic across processes (no Python hash()). Items with score
-inf are not rankable. Previously purchased items are NOT excluded (repeat purchases are
allowed by the simulator; policy pending Part A) - identical for every method.

Expected within-tie recall: a CatalogIndex built with a non-empty ``tie_salt`` keys the
user part as sha256(tie_salt + "|user:" + user_id); score order and eligibility are
unchanged, only the order inside equal-score ties moves. Averaging the OFFICIAL recall
over a predeclared salt list estimates recall under random within-cell order. This is not
an independent metric implementation. The unsalted default is the realized/serving order.

Serving status: V1 (TrainStats.user_purchase_cells) and V3 (ConversionGenerator
user_counts) user statistics are frozen TRAIN snapshots held in memory, kept separate from
OnlineUserFeatures and never written to a FeatureStore. They are SNAPSHOT-ONLY until a
persisted artifact format and Part D integration exist; in rolling evaluation they do not
absorb in-window behaviour (V2 does, through recent_views).
"""

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.contracts.features import FeatureStore
from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import Product, RankingSample

GLOBAL_LAPLACE = 1.0
PURCHASE_ALPHA = 1.0
VIEW_ALPHA = 1.0
CONVERSION_CELL_PRIOR = 100.0  # impressions
CONVERSION_USER_PRIOR = 10.0  # impressions

Cell = tuple[str, str]
FloatArray = NDArray[np.float64]


def hash64(text: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"))


def _aware(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware.")
    return stamp


class CatalogIndex:
    """Eligible catalog at ``cutoff`` plus the shared deterministic Top-K engine."""

    def __init__(self, products: Iterable[Product], cutoff: datetime, tie_salt: str = "") -> None:
        self.cutoff = _aware(cutoff).to_pydatetime()
        self.tie_salt = tie_salt
        all_products = list(products)
        ids = [p.product_id for p in all_products]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate product_id in catalog.")
        # Cell of every known product (eligible or not) for history lookups.
        self.product_cell: dict[str, Cell] = {
            p.product_id: (p.category_l1, p.category_l3) for p in all_products
        }
        eligible = sorted(
            (p for p in all_products if _aware(p.registered_at) <= _aware(self.cutoff)),
            key=lambda p: p.product_id,
        )
        self.ids: list[str] = [p.product_id for p in eligible]
        self.position = {pid: i for i, pid in enumerate(self.ids)}
        self.item_hash = np.array([hash64(pid) for pid in self.ids], dtype=np.uint64)
        self.cells: list[Cell] = sorted({self.product_cell[pid] for pid in self.ids})
        self.cell_index = {cell: i for i, cell in enumerate(self.cells)}
        self.item_cell = np.array(
            [self.cell_index[self.product_cell[pid]] for pid in self.ids], dtype=np.int64
        )
        self.cell_size = np.bincount(self.item_cell, minlength=len(self.cells)).astype(np.float64)

    def __len__(self) -> int:
        return len(self.ids)

    def user_key(self, user_id: str) -> np.uint64:
        """Tie key part for a user; the unsalted default is the realized ranking."""
        prefix = f"{self.tie_salt}|" if self.tie_salt else ""
        return hash64(f"{prefix}user:{user_id}")

    def cell_counts(self, product_ids: Iterable[str]) -> FloatArray:
        """Counts per eligible cell; products in non-eligible cells/unknown ids are ignored."""
        counts = np.zeros(len(self.cells), dtype=np.float64)
        for pid in product_ids:
            cell = self.product_cell.get(pid)
            index = self.cell_index.get(cell) if cell is not None else None
            if index is not None:
                counts[index] += 1.0
        return counts

    def top_k(self, scores: FloatArray, user_id: str, k: int) -> list[Candidate]:
        """Deterministic Top-K (module docstring ranking rule) over item scores."""
        if scores.shape != (len(self.ids),):
            raise ValueError("Scores must align with the eligible catalog.")
        if np.isnan(scores).any() or np.isposinf(scores).any():
            raise ValueError("Scores must not be NaN or +inf.")
        rankable = np.flatnonzero(np.isfinite(scores))
        k = min(k, len(rankable))
        if k <= 0:
            return []
        values = scores[rankable]
        kth = np.partition(values, len(values) - k)[len(values) - k]
        pool = rankable[values >= kth]
        tie = self.item_hash[pool] ^ self.user_key(user_id)
        order = pool[np.lexsort((pool, tie, -scores[pool]))][:k]
        return [Candidate(product_id=self.ids[i], score=float(scores[i])) for i in order]


@dataclass(frozen=True)
class TrainStats:
    """TRAIN-only statistics; every input row must be strictly before data_cutoff."""

    catalog: CatalogIndex
    global_share: FloatArray  # g_c
    user_purchase_cells: Mapping[str, FloatArray]  # n_uc for V1

    @classmethod
    def build(cls, catalog: CatalogIndex, train_events: pd.DataFrame) -> "TrainStats":
        check_before(train_events, catalog.cutoff, "train_events")
        purchases = train_events.loc[train_events["event_type"] == "purchase"]
        total = catalog.cell_counts(purchases["product_id"])
        share = (total + GLOBAL_LAPLACE) / (total.sum() + GLOBAL_LAPLACE * len(total))
        per_user = {
            str(user): catalog.cell_counts(group["product_id"])
            for user, group in purchases.groupby("user_id", sort=True)
        }
        return cls(catalog=catalog, global_share=share, user_purchase_cells=per_user)


def check_before(frame: pd.DataFrame, cutoff: datetime, name: str) -> None:
    if frame["timestamp"].dt.tz is None:
        raise ValueError(f"{name}.timestamp must be timezone-aware.")
    if len(frame) and frame["timestamp"].max() >= _aware(cutoff):
        raise ValueError(f"{name} contains rows at/after data_cutoff {cutoff} (leakage).")


def preference(counts: FloatArray, share: FloatArray, alpha: float) -> FloatArray:
    """Smoothed p(c|u) = (n_uc + alpha*g_c) / (N_u + alpha). Shared by every caller."""
    return (counts + alpha * share) / (counts.sum() + alpha)


class _Base:
    def __init__(self, stats: TrainStats) -> None:
        self.stats = stats
        self.catalog = stats.catalog
        self.data_cutoff: datetime = stats.catalog.cutoff

    def _rank_cells(self, cell_scores: FloatArray, user_id: str, n: int) -> list[Candidate]:
        return self.catalog.top_k(cell_scores[self.catalog.item_cell], user_id, n)


class CellPopularityGenerator(_Base):
    """Non-personal: per-item purchase probability g_c / n_c, same for every user."""

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self._rank_cells(self.stats.global_share / self.catalog.cell_size, user_id, n)


class PurchaseHistoryGenerator(_Base):
    """V1: frozen TRAIN purchase profile; [] for users without TRAIN purchases."""

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        counts = self.stats.user_purchase_cells.get(user_id)
        if counts is None or counts.sum() == 0:
            return []
        p = preference(counts, self.stats.global_share, PURCHASE_ALPHA)
        return self._rank_cells(p / self.catalog.cell_size, user_id, n)


class ViewHistoryGenerator(_Base):
    """V2: recent_views from the FeatureStore (as-of history); [] without views."""

    def __init__(self, stats: TrainStats, store: FeatureStore) -> None:
        super().__init__(stats)
        self.store = store

    def cell_scores(self, recent_views: Iterable[str]) -> FloatArray | None:
        """Single scoring path for offline evaluation and serving (parity tests use it)."""
        counts = self.catalog.cell_counts(recent_views)
        if counts.sum() == 0:
            return None
        return preference(counts, self.stats.global_share, VIEW_ALPHA) / self.catalog.cell_size

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        scores = self.cell_scores(self.store.get(user_id).recent_views)
        return [] if scores is None else self._rank_cells(scores, user_id, n)


class ConversionGenerator(_Base):
    """V3: exposure-conditional conversion from Part A's TRAIN ranking samples."""

    def __init__(self, stats: TrainStats, ranking_train: pd.DataFrame) -> None:
        """``ranking_train`` must be Part A's ranking_train.parquet (RankingSample columns);
        its ``purchased`` label is A's attribution rule and is used unchanged."""
        super().__init__(stats)
        if list(ranking_train.columns) != list(RankingSample.model_fields):
            raise ValueError("ranking_train must have exactly the RankingSample columns.")
        if not ranking_train["purchased"].isin([0, 1]).all():
            raise ValueError("ranking_train.purchased must be 0/1 (Part A attribution label).")
        check_before(ranking_train, self.data_cutoff, "ranking_train")
        cats = self.catalog
        imp = cats.cell_counts(ranking_train["product_id"])
        bought = ranking_train.loc[ranking_train["purchased"] == 1, "product_id"]
        buy = cats.cell_counts(bought)
        overall = float(buy.sum() / imp.sum()) if imp.sum() else 0.0
        self.cell_rate = (buy + CONVERSION_CELL_PRIOR * overall) / (imp + CONVERSION_CELL_PRIOR)
        self.user_counts: dict[str, tuple[FloatArray, FloatArray]] = {}
        for user, group in ranking_train.groupby("user_id", sort=True):
            self.user_counts[str(user)] = (
                cats.cell_counts(group["product_id"]),
                cats.cell_counts(group.loc[group["purchased"] == 1, "product_id"]),
            )

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        counts = self.user_counts.get(user_id)
        if counts is None or counts[0].sum() == 0:
            return []
        imp, buy = counts
        rate = (buy + CONVERSION_USER_PRIOR * self.cell_rate) / (imp + CONVERSION_USER_PRIOR)
        return self._rank_cells(rate, user_id, n)

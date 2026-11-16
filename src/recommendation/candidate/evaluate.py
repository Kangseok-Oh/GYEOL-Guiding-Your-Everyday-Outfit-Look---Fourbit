"""Part C-private full-catalog candidate evaluation harness (Recall@K, coverage).

Not a metric implementation: recall and coverage come only from src/evaluation/metrics.py
(AGENTS.md 8장), loaded lazily, or are injected by tests. This module builds queries,
replays history, validates generator output and aggregates/compares per-query values.

Two protocols, reported separately and never mixed:

snapshot  One retrieval per user at a fixed ``as_of`` (VALID: SplitMeta.train_end).
          History = events with timestamp < as_of, replayed through the FeatureUpdater
          into Part D's InMemoryFeatureStore. Relevant = distinct products the user
          purchased in [as_of, end). Eligible = products with registered_at <= as_of.
          Purchases of later-registered products are counted as misses ("unreachable")
          and also reported with a reachable-only variant.

rolling   Online-like secondary view. One retrieval per (user, purchase session) whose
          session STARTS inside the window; history and eligibility are both frozen at
          that session start, so the views that immediately precede a purchase cannot
          leak into the query. Eligible = products registered at or before session start.
          Sessions that began before the window are excluded and counted.

Catalog population: both protocols use Part A's products.parquet filtered by
registration time (snapshot at train_end: 94,739 products). This is NOT the simulator's
catalog (registered <= sim_date: 95,964), which applies only to closed-loop runs.

Every generator must declare ``data_cutoff`` (latest time its statistics or catalog use);
a query whose cutoff precedes it is rejected as leakage.

Cohorts come from history before the query cutoff: purchase_history (>=1 purchase),
activity_only (search/view/cart but no purchase) and cold (nothing but impressions).
Uncertainty: user-clustered bootstrap over per-query values.
"""

import importlib
import math
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.contracts.features import FeatureStore, FeatureUpdater
from src.contracts.metrics import CoverageMetric, RankingMetric
from src.contracts.recommendation import CandidateGenerator
from src.contracts.schemas import Event, Product
from src.feature_store.memory import InMemoryFeatureStore

Cohort = Literal["purchase_history", "activity_only", "cold"]
COHORTS: tuple[Cohort, ...] = ("purchase_history", "activity_only", "cold")
_ACTIVITY = {"search", "view", "cart", "purchase"}
# Builds the generator from the as-of FeatureStore (as loaders receive deps.feature_store).
GeneratorFactory = Callable[[FeatureStore], CandidateGenerator]


@dataclass(frozen=True)
class Metrics:
    """Official metric functions (src/evaluation/metrics.py) or test doubles."""

    recall_at_k: RankingMetric
    coverage: CoverageMetric


def load_metrics() -> Metrics:
    """Import Part A's metrics lazily; fails clearly until that module is merged."""
    try:
        module = importlib.import_module("src.evaluation.metrics")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "src/evaluation/metrics.py (Part A) is not available yet; inject Metrics "
            "explicitly for tests. Official numbers require Part A's implementation."
        ) from error
    return Metrics(recall_at_k=module.recall_at_k, coverage=module.coverage)


@dataclass(frozen=True)
class Query:
    user_id: str
    cutoff: datetime  # history uses events strictly before this; eligibility <= this
    relevant: frozenset[str]
    reachable: frozenset[str]  # relevant products eligible at cutoff
    cohort: Cohort
    session_id: str | None = None  # rolling only


@dataclass
class EvalReport:
    protocol: Literal["snapshot", "rolling"]
    k: int
    n_queries: int
    n_users: int
    eligible_catalog_size: int | None  # snapshot only (rolling eligibility varies)
    recall: float  # official metric over all queries (unreachable count as misses)
    recall_reachable_only: float | None
    queries_without_reachable_relevant: int
    unreachable_relevant: list[tuple[str, str]]  # (user_id, product_id)
    coverage: float | None
    unique_candidates: int
    empty_candidate_queries: int
    # relevant purchases of products registered after the generator's data_cutoff: they are
    # eligible at the query cutoff (rolling) but outside the generator's frozen catalog
    relevant_after_generator_cutoff: int
    by_cohort: dict[str, dict[str, float | int]]
    per_query: list[dict[str, Any]] = field(repr=False)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k not in {"per_query"}}
        out["unreachable_relevant"] = len(self.unreachable_relevant)
        return out


# ---------------------------------------------------------------- data helpers


def frame_to_events(frame: pd.DataFrame) -> list[Event]:
    """Event-schema rows -> validated Events (NaN -> None, float position -> int)."""
    events = []
    for row in frame.to_dict("records"):
        clean = {k: (None if _missing(v) else v) for k, v in row.items()}
        position = clean.get("position")
        if position is not None:
            clean["position"] = int(position)
        events.append(Event.model_validate(clean))
    return events


def _missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value))


def _registered(products: Iterable[Product]) -> pd.Series:
    reg = pd.Series({p.product_id: pd.Timestamp(p.registered_at) for p in products})
    if not reg.index.is_unique:
        raise ValueError("Duplicate product_id in catalog.")
    return reg


def eligible_ids(registered: pd.Series, cutoff: datetime) -> frozenset[str]:
    return frozenset(registered.index[registered <= pd.Timestamp(cutoff)])


def _check_frame(events: pd.DataFrame) -> None:
    missing = set(Event.model_fields) - set(events.columns)
    if missing:
        raise ValueError(f"events missing Event columns: {sorted(missing)}")
    if events["timestamp"].dt.tz is None:
        raise ValueError("events.timestamp must be timezone-aware.")


class CohortIndex:
    """Cohort of a user at any cutoff, from first activity/purchase times (< cutoff)."""

    def __init__(self, events: pd.DataFrame) -> None:
        active = events.loc[events["event_type"].isin(_ACTIVITY)]
        self._first_activity = active.groupby("user_id")["timestamp"].min()
        bought = events.loc[events["event_type"] == "purchase"]
        self._first_purchase = bought.groupby("user_id")["timestamp"].min()

    def at(self, user_id: str, cutoff: datetime) -> Cohort:
        stamp = pd.Timestamp(cutoff)
        purchase = self._first_purchase.get(user_id)
        if purchase is not None and purchase < stamp:
            return "purchase_history"
        activity = self._first_activity.get(user_id)
        if activity is not None and activity < stamp:
            return "activity_only"
        return "cold"


# ---------------------------------------------------------------- queries


def snapshot_queries(
    events: pd.DataFrame, products: Iterable[Product], as_of: datetime, end: datetime
) -> tuple[list[Query], frozenset[str]]:
    """Users with >=1 purchase in [as_of, end); one query each. Returns (queries, eligible)."""
    _check_frame(events)
    if not as_of < end:
        raise ValueError("as_of must precede end.")
    registered = _registered(products)
    eligible = eligible_ids(registered, as_of)
    window = events.loc[
        (events["timestamp"] >= as_of)
        & (events["timestamp"] < end)
        & (events["event_type"] == "purchase")
    ]
    cohorts = CohortIndex(events)
    queries = []
    for user_id, group in window.groupby("user_id", sort=True):
        relevant = frozenset(group["product_id"])
        queries.append(
            Query(
                user_id=str(user_id),
                cutoff=as_of,
                relevant=relevant,
                reachable=relevant & eligible,
                cohort=cohorts.at(str(user_id), as_of),
            )
        )
    return queries, eligible


def rolling_queries(
    events: pd.DataFrame, products: Iterable[Product], start: datetime, end: datetime
) -> tuple[list[Query], int]:
    """One query per (user, session) whose session STARTS in [start, end) and contains a
    purchase before end; history and eligibility are frozen at that session start.

    Returns (queries, excluded) where excluded counts purchase sessions that began before
    start (their cutoff would precede the window, e.g. a model's data cutoff).
    """
    _check_frame(events)
    if not start < end:
        raise ValueError("start must precede end.")
    registered = _registered(products)
    session_start = events.groupby("session_id")["timestamp"].min()
    window = events.loc[
        (events["timestamp"] >= start)
        & (events["timestamp"] < end)
        & (events["event_type"] == "purchase")
    ]
    starts = window["session_id"].map(session_start)
    excluded = int(window.loc[starts < pd.Timestamp(start), "session_id"].nunique())
    window = window.loc[starts >= pd.Timestamp(start)]
    cohorts = CohortIndex(events)
    queries = []
    for (user_id, session_id), group in window.groupby(["user_id", "session_id"], sort=True):
        cutoff = session_start[session_id].to_pydatetime()
        relevant = frozenset(group["product_id"])
        queries.append(
            Query(
                user_id=str(user_id),
                cutoff=cutoff,
                relevant=relevant,
                reachable=relevant & eligible_ids(registered, cutoff),
                cohort=cohorts.at(str(user_id), cutoff),
                session_id=str(session_id),
            )
        )
    ordered = sorted(queries, key=lambda q: (q.cutoff, q.user_id, q.session_id or ""))
    return ordered, excluded


# ---------------------------------------------------------------- evaluation


def data_cutoff(generator: CandidateGenerator) -> datetime:
    """Every evaluated generator must declare the latest time its statistics/catalog use."""
    cutoff = getattr(generator, "data_cutoff", None)
    if not isinstance(cutoff, datetime) or cutoff.tzinfo is None:
        raise ValueError("Generators must declare a timezone-aware data_cutoff attribute.")
    return cutoff


def _retrieve(
    generator: CandidateGenerator,
    store: InMemoryFeatureStore,
    query: Query,
    k: int,
    eligible: Collection[str],
) -> list[str]:
    if data_cutoff(generator) > query.cutoff:
        raise ValueError(
            f"{query.user_id}: generator data_cutoff {data_cutoff(generator)} is after the "
            f"query cutoff {query.cutoff} (leakage)."
        )
    session = store.get(query.user_id).session_state()
    ids = [c.product_id for c in generator.generate(query.user_id, k, session)]
    if len(ids) > k:
        raise ValueError(f"{query.user_id}: generator returned {len(ids)} > k={k}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{query.user_id}: duplicate candidates")
    outside = [pid for pid in ids if pid not in eligible]
    if outside:
        raise ValueError(f"{query.user_id}: ineligible candidates at cutoff {outside[:5]}")
    return ids


def _score(
    protocol: Literal["snapshot", "rolling"],
    queries: Sequence[Query],
    ranked: Sequence[Sequence[str]],
    k: int,
    metrics: Metrics,
    eligible_size: int | None,
    notes: list[str],
    after_generator_cutoff: int,
) -> EvalReport:
    if not queries:
        raise ValueError("No queries to evaluate.")
    per_value = [
        metrics.recall_at_k([r], [q.relevant], k) for q, r in zip(queries, ranked, strict=True)
    ]
    overall = metrics.recall_at_k(ranked, [q.relevant for q in queries], k)
    if not math.isclose(overall, float(np.mean(per_value)), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Per-query recall does not average to the official metric value.")
    reach = [(q, r) for q, r in zip(queries, ranked, strict=True) if q.reachable]
    reachable = (
        metrics.recall_at_k([r for _, r in reach], [q.reachable for q, _ in reach], k)
        if reach
        else None
    )
    per_query = [
        {"user_id": q.user_id, "session_id": q.session_id, "cohort": q.cohort,
         "cutoff": q.cutoff.isoformat(), "n_relevant": len(q.relevant),
         "n_reachable": len(q.reachable), "n_candidates": len(r), "recall": v}
        for q, r, v in zip(queries, ranked, per_value, strict=True)
    ]  # fmt: skip
    by_cohort: dict[str, dict[str, float | int]] = {}
    for cohort in COHORTS:
        idx = [i for i, q in enumerate(queries) if q.cohort == cohort]
        by_cohort[cohort] = {
            "n_queries": len(idx),
            "n_users": len({queries[i].user_id for i in idx}),
            "recall": float(np.mean([per_value[i] for i in idx])) if idx else float("nan"),
            "empty_candidate_queries": sum(not ranked[i] for i in idx),
        }
    return EvalReport(
        protocol=protocol,
        k=k,
        n_queries=len(queries),
        n_users=len({q.user_id for q in queries}),
        eligible_catalog_size=eligible_size,
        recall=float(overall),
        recall_reachable_only=None if reachable is None else float(reachable),
        queries_without_reachable_relevant=len(queries) - len(reach),
        unreachable_relevant=sorted(
            (q.user_id, pid) for q in queries for pid in q.relevant - q.reachable
        ),
        coverage=(float(metrics.coverage(ranked, eligible_size, k)) if eligible_size else None),
        unique_candidates=len({pid for r in ranked for pid in r}),
        empty_candidate_queries=sum(not r for r in ranked),
        relevant_after_generator_cutoff=after_generator_cutoff,
        by_cohort=by_cohort,
        per_query=per_query,
        notes=notes,
    )


def _after_cutoff(queries: Sequence[Query], products: Iterable[Product], cutoff: datetime) -> int:
    """Relevant purchases of products registered after the generator's own data cutoff."""
    registered = _registered(products)
    return sum(
        1 for q in queries for pid in q.relevant
        if pid in registered.index and registered[pid] > pd.Timestamp(cutoff)
    )  # fmt: skip


@dataclass
class SnapshotContext:
    """Queries, eligible catalog and the as-of FeatureStore, built once per snapshot."""

    queries: list[Query]
    eligible: frozenset[str]
    store: InMemoryFeatureStore
    products: Sequence[Product]
    notes: list[str]


def prepare_snapshot(
    events: pd.DataFrame,
    products: Sequence[Product],
    as_of: datetime,
    end: datetime,
    updater: FeatureUpdater,
) -> SnapshotContext:
    """Build the snapshot inputs once (only events < as_of enter the store)."""
    queries, eligible = snapshot_queries(events, products, as_of, end)
    store = InMemoryFeatureStore(updater)
    store.ingest(frame_to_events(events.loc[events["timestamp"] < as_of]))
    notes = []
    crossing = events.loc[events["timestamp"] < as_of, "session_id"]
    bought = events.loc[
        (events["timestamp"] >= as_of) & (events["timestamp"] < end)
        & (events["event_type"] == "purchase") & events["session_id"].isin(set(crossing))
    ]  # fmt: skip
    if len(bought):
        notes.append(
            f"{len(bought)} relevant purchase events belong to sessions that began before "
            "as_of; their earlier same-session views are part of the history."
        )
    return SnapshotContext(queries, eligible, store, products, notes)


def evaluate_prepared(
    context: SnapshotContext,
    make_generator: GeneratorFactory,
    metrics: Metrics,
    k: int = 300,
    determinism_checks: int = 20,
) -> EvalReport:
    """Snapshot protocol on a prepared context (identical to evaluate_snapshot)."""
    store, queries, eligible = context.store, context.queries, context.eligible
    generator = make_generator(store)
    ranked = [_retrieve(generator, store, q, k, eligible) for q in queries]
    for q, r in zip(queries[:determinism_checks], ranked, strict=False):
        if _retrieve(generator, store, q, k, eligible) != r:
            raise ValueError(f"{q.user_id}: generator is not deterministic")
    after = _after_cutoff(queries, context.products, data_cutoff(generator))
    notes = list(context.notes)
    return _score("snapshot", queries, ranked, k, metrics, len(eligible), notes, after)


def evaluate_snapshot(
    make_generator: GeneratorFactory,
    events: pd.DataFrame,
    products: Sequence[Product],
    as_of: datetime,
    end: datetime,
    updater: FeatureUpdater,
    metrics: Metrics,
    k: int = 300,
    determinism_checks: int = 20,
) -> EvalReport:
    """Snapshot protocol (module docstring). Only events < as_of build history.

    ``make_generator`` receives the as-of FeatureStore, as serving loaders receive
    ``ModelDeps.feature_store``.
    """
    context = prepare_snapshot(events, products, as_of, end, updater)
    return evaluate_prepared(context, make_generator, metrics, k, determinism_checks)


def evaluate_rolling(
    make_generator: GeneratorFactory,
    events: pd.DataFrame,
    products: Sequence[Product],
    start: datetime,
    end: datetime,
    updater: FeatureUpdater,
    metrics: Metrics,
    k: int = 300,
) -> EvalReport:
    """Rolling protocol (module docstring); history grows chronologically up to each cutoff.

    The generator is built once (its statistics/catalog stay frozen at its data_cutoff);
    each query is validated against eligibility at its own session start.
    """
    queries, excluded = rolling_queries(events, products, start, end)
    registered = _registered(products)
    ordered = events.sort_values("timestamp", kind="stable")
    stamps = pd.DatetimeIndex(ordered["timestamp"])  # tz-aware comparisons only
    store = InMemoryFeatureStore(updater)
    generator = make_generator(store)
    consumed = 0
    ranked = []
    for q in queries:
        upto = int(stamps.searchsorted(pd.Timestamp(q.cutoff), side="left"))
        if upto > consumed:
            store.ingest(frame_to_events(ordered.iloc[consumed:upto]))
            consumed = upto
        ranked.append(_retrieve(generator, store, q, k, eligible_ids(registered, q.cutoff)))
    notes = [
        "Rolling uses as-of history including earlier in-window events; model "
        "statistics stay frozen at the generator's data_cutoff (not re-fit here).",
        f"{excluded} purchase sessions began before the window start and are excluded.",
    ]
    after = _after_cutoff(queries, products, data_cutoff(generator))
    return _score("rolling", queries, ranked, k, metrics, None, notes, after)


# ---------------------------------------------------------------- comparison


@dataclass(frozen=True)
class Comparison:
    n_queries: int
    n_users: int
    mean_a: float
    mean_b: float
    delta: float  # a - b
    ci_low: float
    ci_high: float
    iterations: int
    seed: int


def _query_key(row: dict[str, Any]) -> tuple[Any, Any, Any]:
    return row["user_id"], row["session_id"], row["cutoff"]


def compare(
    a: EvalReport, b: EvalReport, *, iterations: int, seed: int, level: float = 0.95
) -> Comparison:
    """Paired a-b recall difference with a user-clustered percentile bootstrap.

    Both reports must cover identical queries (same users, sessions and cutoffs).
    """
    if [_query_key(r) for r in a.per_query] != [_query_key(r) for r in b.per_query]:
        raise ValueError("Reports do not cover identical queries; no paired comparison.")
    if iterations < 1 or not 0 < level < 1:
        raise ValueError("iterations must be positive and level in (0, 1).")
    diff = np.array(
        [x["recall"] - y["recall"] for x, y in zip(a.per_query, b.per_query, strict=True)]
    )
    users = np.array([r["user_id"] for r in a.per_query])
    uniq, inv = np.unique(users, return_inverse=True)
    sums, counts = np.bincount(inv, weights=diff), np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    for i in range(iterations):
        pick = rng.integers(0, len(uniq), len(uniq))
        draws[i] = sums[pick].sum() / counts[pick].sum()
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return Comparison(
        n_queries=len(diff),
        n_users=len(uniq),
        mean_a=float(np.mean([r["recall"] for r in a.per_query])),
        mean_b=float(np.mean([r["recall"] for r in b.per_query])),
        delta=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        iterations=iterations,
        seed=seed,
    )


GateResult = Literal["superior", "non_inferior", "not_non_inferior"]


def gate(
    comparison: Comparison, *, superiority_margin: float, noninferiority_margin: float
) -> GateResult:
    """Engineering gate (not a statistical standard), margins in recall units.

    superior:      delta >= superiority_margin and ci_low > 0
    non_inferior:  ci_low > -noninferiority_margin
    """
    if superiority_margin <= 0 or noninferiority_margin <= 0:
        raise ValueError("Margins must be positive.")
    if comparison.delta >= superiority_margin and comparison.ci_low > 0:
        return "superior"
    if comparison.ci_low > -noninferiority_margin:
        return "non_inferior"
    return "not_non_inferior"

"""Part C evaluation harness. Metric functions are injected TEST DOUBLES, not the official
implementation (that lives only in Part A's src/evaluation/metrics.py)."""

import types
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import Product
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import evaluate as ev
from src.serving.stubs import StubFeatureUpdater

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
AS_OF = T0 + timedelta(days=10)
END = T0 + timedelta(days=20)


def _recall_double(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int
) -> float:
    vals = [len(set(r[:k]) & set(g)) / len(g) for r, g in zip(ranked, relevant, strict=True) if g]
    return sum(vals) / len(vals)


def _coverage_double(ranked: Sequence[Sequence[str]], catalog_size: int, k: int) -> float:
    return len({p for r in ranked for p in r[:k]}) / catalog_size


METRICS = ev.Metrics(recall_at_k=_recall_double, coverage=_coverage_double)


def _product(i: int, registered: datetime) -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko="n",
        name_en="n",
        desc_ko="d",
        category_l1="a",
        category_l2="b",
        category_l3="c",
        color="x",
        price=1000,
        image_path="i.jpg",
        registered_at=registered,
    )


PRODUCTS = [_product(i, T0) for i in range(1, 9)] + [_product(9, AS_OF + timedelta(days=1))]


def _row(i: int, user: str, session: str, kind: str, at: datetime, product: int | None) -> dict:
    return {
        "event_id": f"E{i}",
        "user_id": user,
        "session_id": session,
        "event_type": kind,
        "product_id": None if product is None else f"P{product}",
        "query": "q" if kind == "search" else None,
        "position": 1.0 if kind == "impression" else float("nan"),
        "timestamp": at,
    }


def _events() -> pd.DataFrame:
    h = timedelta(hours=1)
    rows = [
        # U1: buyer before as_of; session S2 spans as_of; buys P2 and unreachable P9 after.
        _row(1, "U1", "S1", "view", T0 + h, 1),
        _row(2, "U1", "S1", "purchase", T0 + 2 * h, 1),
        _row(3, "U1", "S2", "view", AS_OF - h, 3),
        _row(4, "U1", "S2", "view", AS_OF + h, 2),  # after as_of: must not reach history
        _row(5, "U1", "S3", "view", AS_OF + 2 * h, 2),
        _row(6, "U1", "S3", "purchase", AS_OF + 3 * h, 2),
        _row(7, "U1", "S4", "purchase", AS_OF + 30 * h, 9),
        # U2: activity only before as_of.
        _row(8, "U2", "S5", "search", T0 + h, None),
        _row(9, "U2", "S6", "view", AS_OF + h, 4),
        _row(10, "U2", "S6", "purchase", AS_OF + 2 * h, 4),
        # U3: impressions only before as_of -> cold.
        _row(11, "U3", "S7", "impression", T0 + h, 5),
        _row(12, "U3", "S8", "purchase", AS_OF + h, 5),
        # Purchase after END is ignored.
        _row(13, "U2", "S9", "purchase", END + h, 6),
    ]
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


class FixedGenerator:
    """Deterministic test generator; records the SessionState it receives."""

    def __init__(self, lists: dict[str, list[str]], cutoff: datetime = AS_OF) -> None:
        self.lists = lists
        self.data_cutoff = cutoff
        self.sessions: list[tuple[str, SessionState]] = []

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        self.sessions.append((user_id, session))
        return [Candidate(product_id=p, score=1.0) for p in self.lists.get(user_id, [])[:n]]


def _snapshot(gen: FixedGenerator, updater: object | None = None) -> ev.EvalReport:
    return ev.evaluate_snapshot(
        lambda store: gen,
        _events(),
        PRODUCTS,
        AS_OF,
        END,
        updater or HistoryFeatureUpdater(),
        METRICS,
        k=3,
    )  # type: ignore[arg-type]


def test_load_metrics_lazy_and_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> object:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(ev.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="Part A"):
        ev.load_metrics()
    fake = types.SimpleNamespace(recall_at_k=_recall_double, coverage=_coverage_double)
    monkeypatch.setattr(ev.importlib, "import_module", lambda name: fake)
    assert ev.load_metrics().recall_at_k is _recall_double


def test_snapshot_queries_cohorts_and_unreachable() -> None:
    gen = FixedGenerator({"U1": ["P2", "P3", "P1"], "U2": ["P1"], "U3": []})
    report = _snapshot(gen)
    rows = {r["user_id"]: r for r in report.per_query}
    assert {u: r["cohort"] for u, r in rows.items()} == {
        "U1": "purchase_history",
        "U2": "activity_only",
        "U3": "cold",
    }
    assert rows["U1"]["recall"] == 0.5  # P2 hit, P9 unreachable counts as a miss
    assert report.unreachable_relevant == [("U1", "P9")]
    assert report.recall == pytest.approx((0.5 + 0 + 0) / 3)
    assert report.recall_reachable_only == pytest.approx((1 + 0 + 0) / 3)
    assert report.eligible_catalog_size == 8 and report.empty_candidate_queries == 1
    assert report.coverage == pytest.approx(3 / 8)
    assert report.notes == []  # no relevant purchase sits in a session begun before as_of


def test_snapshot_discloses_boundary_session_purchases() -> None:
    frame = _events()
    extra = pd.DataFrame([_row(14, "U1", "S2", "purchase", AS_OF + timedelta(minutes=90), 3)])
    extra["timestamp"] = pd.to_datetime(extra["timestamp"])
    report = ev.evaluate_snapshot(
        lambda store: FixedGenerator({}),
        pd.concat([frame, extra]),
        PRODUCTS,
        AS_OF,
        END,
        HistoryFeatureUpdater(),
        METRICS,
        k=3,
    )
    assert len(report.notes) == 1 and report.notes[0].startswith("1 relevant purchase")


def test_snapshot_history_stops_before_as_of() -> None:
    gen = FixedGenerator({})
    _snapshot(gen)
    seen = {u: s for u, s in gen.sessions}
    assert seen["U1"].session_id == "S2" and seen["U1"].recent_clicks == ["P3"]  # not P2


@pytest.mark.parametrize(
    ("lists", "message"),
    [
        ({"U1": ["P9"]}, "ineligible"),  # registered after as_of
        ({"U1": ["P1", "P1"]}, "duplicate"),
    ],
)
def test_invalid_generator_output_rejected(lists: dict[str, list[str]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _snapshot(FixedGenerator(lists))


def test_too_many_and_nondeterministic_rejected() -> None:
    class TooMany(FixedGenerator):
        def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
            return [Candidate(product_id=f"P{i}", score=1.0) for i in range(1, n + 2)]

    with pytest.raises(ValueError, match="> k"):
        _snapshot(TooMany({}))

    class Flaky(FixedGenerator):
        calls = 0

        def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
            Flaky.calls += 1
            return [Candidate(product_id=f"P{1 + Flaky.calls % 2}", score=1.0)]

    with pytest.raises(ValueError, match="deterministic"):
        _snapshot(Flaky({}))


def test_metric_semantics_guard() -> None:
    bad = ev.Metrics(recall_at_k=lambda r, g, k: float(len(r)), coverage=_coverage_double)
    with pytest.raises(ValueError, match="average"):
        ev.evaluate_snapshot(
            lambda store: FixedGenerator({}),
            _events(),
            PRODUCTS,
            AS_OF,
            END,
            HistoryFeatureUpdater(),
            bad,
            k=3,
        )


def test_updater_parity_gives_identical_report() -> None:
    lists = {"U1": ["P2", "P3"], "U2": ["P4"], "U3": ["P5"]}
    ours = _snapshot(FixedGenerator(lists), HistoryFeatureUpdater())
    stub = _snapshot(FixedGenerator(lists), StubFeatureUpdater())
    assert ours.summary() == stub.summary() and ours.per_query == stub.per_query


def test_rolling_cuts_history_at_session_start() -> None:
    gen = FixedGenerator({"U1": ["P2"], "U2": ["P4"], "U3": ["P5"]})
    report = ev.evaluate_rolling(
        lambda store: gen, _events(), PRODUCTS, AS_OF, END, HistoryFeatureUpdater(), METRICS, k=3
    )
    keys = [(r["user_id"], r["session_id"]) for r in report.per_query]
    assert keys == [("U2", "S6"), ("U3", "S8"), ("U1", "S3"), ("U1", "S4")]  # by cutoff
    first_u1 = next(s for u, s in gen.sessions if u == "U1")
    # S3 starts with the view of P2 that precedes the purchase: it must not be visible.
    assert "P2" in first_u1.recent_clicks  # P2 viewed in S2 (before S3) is legitimate history
    assert first_u1.session_id == "S2"
    s4 = [r for r in report.per_query if r["session_id"] == "S4"][0]
    assert s4["n_reachable"] == 1 and s4["recall"] == 0.0  # P9 registered before S4 start
    u2 = next(s for u, s in gen.sessions if u == "U2")
    assert u2.recent_clicks == []  # S6's own view of P4 is excluded
    assert report.relevant_after_generator_cutoff == 1  # P9: eligible at S4, after data_cutoff
    assert report.notes[1].startswith("0 purchase sessions began before")


def test_rolling_excludes_sessions_started_before_window() -> None:
    extra = pd.DataFrame([_row(14, "U1", "S2", "purchase", AS_OF + timedelta(minutes=90), 3)])
    extra["timestamp"] = pd.to_datetime(extra["timestamp"])
    report = ev.evaluate_rolling(
        lambda store: FixedGenerator({}),
        pd.concat([_events(), extra]),
        PRODUCTS,
        AS_OF,
        END,
        HistoryFeatureUpdater(),
        METRICS,
        k=3,
    )
    assert "S2" not in {r["session_id"] for r in report.per_query}
    assert report.notes[1].startswith("1 purchase sessions began before")


def test_generator_cutoff_guard() -> None:
    with pytest.raises(ValueError, match="leakage"):
        _snapshot(FixedGenerator({}, cutoff=AS_OF + timedelta(seconds=1)))

    class NoCutoff:
        def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
            return []

    with pytest.raises(ValueError, match="data_cutoff"):
        ev.evaluate_snapshot(
            lambda store: NoCutoff(),
            _events(),
            PRODUCTS,
            AS_OF,
            END,
            HistoryFeatureUpdater(),
            METRICS,
            k=3,
        )


def _report(values: list[tuple[str, float]]) -> ev.EvalReport:
    rows = [
        {"user_id": u, "session_id": None, "cutoff": "t", "recall": v, "cohort": "cold"}
        for u, v in values
    ]
    return ev.EvalReport(
        "snapshot",
        3,
        len(rows),
        len({u for u, _ in values}),
        1,
        0.0,
        None,
        0,
        [],
        None,
        0,
        0,
        0,
        {},
        rows,
    )


def test_compare_and_gate() -> None:
    a = _report([("U1", 0.5), ("U2", 0.4), ("U3", 0.3), ("U4", 0.6)])
    same = ev.compare(a, a, iterations=200, seed=42)
    assert same.delta == 0 and same.ci_low == same.ci_high == 0
    b = _report([("U1", 0.1), ("U2", 0.1), ("U3", 0.1), ("U4", 0.1)])
    up = ev.compare(a, b, iterations=500, seed=42)
    assert up.delta == pytest.approx(0.35) and up.ci_low > 0
    assert ev.gate(up, superiority_margin=0.02, noninferiority_margin=0.01) == "superior"
    assert ev.gate(same, superiority_margin=0.02, noninferiority_margin=0.01) == "non_inferior"
    down = ev.compare(b, a, iterations=500, seed=42)
    assert ev.gate(down, superiority_margin=0.02, noninferiority_margin=0.01) == "not_non_inferior"
    with pytest.raises(ValueError, match="identical queries"):
        ev.compare(a, _report([("U9", 0.1)] * 4), iterations=10, seed=1)


def test_compare_clusters_by_user() -> None:
    # One user with three queries counts as one bootstrap unit.
    a = _report([("U1", 1.0), ("U1", 1.0), ("U1", 1.0), ("U2", 0.0)])
    b = _report([("U1", 0.0), ("U1", 0.0), ("U1", 0.0), ("U2", 0.0)])
    c = ev.compare(a, b, iterations=2000, seed=0)
    assert c.n_users == 2 and c.n_queries == 4
    assert c.ci_low == 0.0 and c.ci_high == 1.0  # only {U2,U2}/{U1,U1} extremes possible

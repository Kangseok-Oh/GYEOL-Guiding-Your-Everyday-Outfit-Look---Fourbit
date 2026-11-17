"""Count-based category retrievers and baseline adapters (Part C, Step 2)."""

from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts.features import OnlineUserFeatures
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Event, Product
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import category as cat
from src.recommendation.candidate import evaluate as ev
from src.recommendation.candidate.baselines import (
    FallbackGenerator,
    GlobalPopularityGenerator,
    IdTwoTowerAdapter,
    RandomGenerator,
)
from src.recommendation.candidate.model import TwoTowerModel

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUT = T0 + timedelta(days=10)
END = CUT + timedelta(days=5)
S = SessionState()

# (id, l1, l3, registered offset days from T0)
SPEC = [
    (1, "여성복", "티셔츠", 0),
    (2, "여성복", "티셔츠", 0),
    (3, "여성복", "티셔츠", 0),
    (4, "남성복", "티셔츠", 0),
    (5, "남성복", "티셔츠", 0),  # same l3 name, other l1
    (6, "a b", "c", 0),
    (7, "a", "b c", 0),  # joined-string collision
    (8, "여성복", "모자", 0),  # singleton cell
    (9, "여성복", "티셔츠", 10),  # registered AT cutoff
    (10, "여성복", "티셔츠", 11),  # after cutoff
]


def _product(i: int, l1: str, l3: str, days: int) -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko="n",
        name_en="n",
        desc_ko="d",
        category_l1=l1,
        category_l2="x",
        category_l3=l3,
        color="c",
        price=1000,
        image_path="i.jpg",
        registered_at=T0 + timedelta(days=days),
    )


PRODUCTS = [_product(*s) for s in SPEC]


def _ev(i: int, user: str, session: str, kind: str, at: datetime, pid: int | None) -> dict:
    return {
        "event_id": f"E{i}",
        "user_id": user,
        "session_id": session,
        "event_type": kind,
        "product_id": None if pid is None else f"P{pid}",
        "query": "q" if kind == "search" else None,
        "position": 1.0 if kind == "impression" else float("nan"),
        "timestamp": at,
    }


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


H = timedelta(hours=1)
TRAIN = _frame(
    [
        _ev(1, "U1", "S1", "view", T0 + H, 4),
        _ev(2, "U1", "S1", "purchase", T0 + 2 * H, 4),
        _ev(3, "U2", "S2", "view", T0 + H, 1),
        _ev(4, "U2", "S2", "purchase", T0 + 2 * H, 1),
        _ev(5, "U3", "S3", "purchase", T0 + 3 * H, 1),
        _ev(6, "U4", "S4", "view", T0 + H, 8),
        _ev(7, "U5", "S5", "impression", T0 + H, 2),
    ]
)
RANKING = pd.DataFrame(
    {
        "user_id": ["U1", "U1", "U2", "U2", "U3"],
        "session_id": ["S1"] * 5,
        "product_id": ["P4", "P1", "P1", "P8", "P1"],
        "position": [1, 2, 1, 2, 1],
        "timestamp": pd.to_datetime([T0 + H] * 5),
        "clicked": [1, 0, 1, 0, 1],
        "purchased": [1, 0, 1, 0, 1],
    }
)


@pytest.fixture
def catalog() -> cat.CatalogIndex:
    return cat.CatalogIndex(PRODUCTS, CUT)


@pytest.fixture
def stats(catalog: cat.CatalogIndex) -> cat.TrainStats:
    return cat.TrainStats.build(catalog, TRAIN)


def _store(views: dict[str, list[int]]) -> InMemoryFeatureStore:
    store = InMemoryFeatureStore(HistoryFeatureUpdater())
    for user, pids in views.items():
        store.ingest(
            [
                Event(
                    event_id=f"E{user[1:]}0{i}",
                    user_id=user,
                    session_id="S9",
                    event_type="view",
                    product_id=f"P{p}",
                    timestamp=T0 + i * H,
                )
                for i, p in enumerate(pids)
            ]
        )
    return store


def ids(cands: Sequence[object]) -> list[str]:
    return [c.product_id for c in cands]  # type: ignore[attr-defined]


# ------------------------------------------------------------ catalog and engine


def test_cutoff_eligibility_includes_boundary_excludes_future(catalog: cat.CatalogIndex) -> None:
    assert "P9" in catalog.position and "P10" not in catalog.position
    for gen in (
        RandomGenerator(catalog),
        cat.CellPopularityGenerator(cat.TrainStats.build(catalog, TRAIN)),
    ):
        assert "P10" not in ids(gen.generate("U1", 100, S))


def test_category_name_collisions_are_distinct_cells(catalog: cat.CatalogIndex) -> None:
    cells = set(catalog.cells)
    assert ("여성복", "티셔츠") in cells and ("남성복", "티셔츠") in cells
    assert ("a b", "c") in cells and ("a", "b c") in cells and len(cells) == 5
    assert catalog.cell_size[catalog.cell_index[("여성복", "티셔츠")]] == 4  # P1-3, P9


def test_hash_is_process_independent() -> None:
    # sha256-based, fixed value: never Python's salted hash().
    assert int(cat.hash64("P1")) == int.from_bytes(
        __import__("hashlib").sha256(b"P1").digest()[:8], "big"
    )


def test_top_k_rules(catalog: cat.CatalogIndex) -> None:
    scores = np.zeros(len(catalog))
    scores[catalog.position["P3"]] = 2.0
    scores[catalog.position["P5"]] = -np.inf  # not rankable
    out = catalog.top_k(scores, "U1", 100)
    assert ids(out)[0] == "P3" and "P5" not in ids(out) and len(out) == len(catalog) - 1
    assert catalog.top_k(scores, "U1", 0) == []
    with pytest.raises(ValueError):
        catalog.top_k(np.full(len(catalog), np.nan), "U1", 3)


def test_ties_deterministic_per_user_and_across_instances(catalog: cat.CatalogIndex) -> None:
    again = cat.CatalogIndex(list(reversed(PRODUCTS)), CUT)  # different input order
    r1 = ids(RandomGenerator(catalog).generate("U1", 9, S))
    assert r1 == ids(RandomGenerator(catalog).generate("U1", 9, S))
    assert r1 == ids(RandomGenerator(again).generate("U1", 9, S))
    orders = {tuple(ids(RandomGenerator(catalog).generate(f"U{i}", 9, S))) for i in range(10)}
    assert len(orders) > 1  # ties spread differently per user


def test_popularity_ties(catalog: cat.CatalogIndex) -> None:
    pop = GlobalPopularityGenerator(catalog, TRAIN)
    out = pop.generate("U7", 9, S)
    assert ids(out)[0] == "P1" and out[0].score == 2.0 and ids(out)[1] == "P4"
    zeros = [c for c in out if c.score == 0]
    keys = [
        int(catalog.item_hash[catalog.position[c.product_id]] ^ cat.hash64("user:U7"))
        for c in zeros
    ]
    assert keys == sorted(keys)  # zero-count ties follow the per-user key


# ------------------------------------------------------------ variants


def test_cold_users_and_empty_history(stats: cat.TrainStats) -> None:
    store = _store({})
    assert cat.PurchaseHistoryGenerator(stats).generate("U4", 5, S) == []  # views, no purchase
    assert cat.ViewHistoryGenerator(stats, store).generate("U1", 5, S) == []  # empty store
    conv = cat.ConversionGenerator(stats, RANKING)
    assert conv.generate("U9", 5, S) == []
    for gen in (cat.CellPopularityGenerator(stats), RandomGenerator(stats.catalog)):
        assert len(gen.generate("U9", 5, S)) == 5
    fb = FallbackGenerator(cat.PurchaseHistoryGenerator(stats), cat.CellPopularityGenerator(stats))
    assert ids(fb.generate("U9", 5, S)) == ids(
        cat.CellPopularityGenerator(stats).generate("U9", 5, S)
    )


def test_v1_purchase_profile_and_cell_size(stats: cat.TrainStats) -> None:
    gen = cat.PurchaseHistoryGenerator(stats)
    top = ids(gen.generate("U1", 2, S))  # bought P4 (남성복/티셔츠, 2 items)
    assert set(top) == {"P4", "P5"}  # stays inside the 남성복 cell, not 여성복 티셔츠
    c = stats.catalog
    p = cat.preference(stats.user_purchase_cells["U1"], stats.global_share, cat.PURCHASE_ALPHA)
    expected = c.top_k((p / c.cell_size)[c.item_cell], "U1", 5)
    assert gen.generate("U1", 5, S) == expected


def test_v2_view_history_uses_store_only(stats: cat.TrainStats) -> None:
    gen = cat.ViewHistoryGenerator(stats, _store({"U8": [8]}))
    assert ids(gen.generate("U8", 1, S)) == ["P8"]  # singleton 모자 cell wins
    assert gen.generate("U1", 1, S) == []  # U1 has TRAIN purchases but no views in the store


def test_v2_serving_parity_bulk_vs_incremental(stats: cat.TrainStats) -> None:
    events = [
        Event(
            event_id=f"E{i}",
            user_id="U8",
            session_id=f"S{i % 3}",
            event_type="view",
            product_id=f"P{p}",
            timestamp=T0 + i * H,
        )
        for i, p in enumerate([1, 4, 4, 6, 7, 8, 2])
    ]
    bulk = InMemoryFeatureStore(HistoryFeatureUpdater())
    bulk.ingest(list(reversed(events)))  # offline replay (store sorts by time)
    online = InMemoryFeatureStore(HistoryFeatureUpdater())
    for e in events:  # online, one event per request
        online.ingest([e])
    a = cat.ViewHistoryGenerator(stats, bulk).generate("U8", 9, S)
    b = cat.ViewHistoryGenerator(stats, online).generate("U8", 9, S)
    scores = cat.ViewHistoryGenerator(stats, bulk).cell_scores(online.get("U8").recent_views)
    assert scores is not None
    assert a == b == stats.catalog.top_k(scores[stats.catalog.item_cell], "U8", 9)


def test_v3_conversion_not_divided_by_cell_size(stats: cat.TrainStats) -> None:
    conv = cat.ConversionGenerator(stats, RANKING)
    i = stats.catalog.cell_index[("여성복", "티셔츠")]
    # TRAIN ranking rows: 여성복/티셔츠 3 impressions, 2 purchases; overall 3/5.
    assert conv.cell_rate[i] == pytest.approx((2 + 100 * 0.6) / (3 + 100))
    top = ids(conv.generate("U2", 4, S))
    assert set(top) == {"P1", "P2", "P3", "P9"}  # whole 4-item cell first (no / n_c)


def test_training_statistics_reject_leakage(catalog: cat.CatalogIndex) -> None:
    late = _frame([_ev(9, "U1", "S1", "purchase", CUT, 1)])  # exactly at cutoff
    with pytest.raises(ValueError, match="leakage"):
        cat.TrainStats.build(catalog, pd.concat([TRAIN, late]))
    with pytest.raises(ValueError, match="leakage"):
        GlobalPopularityGenerator(catalog, late)
    bad = RANKING.assign(timestamp=pd.to_datetime([CUT] * 5))
    with pytest.raises(ValueError, match="leakage"):
        cat.ConversionGenerator(cat.TrainStats.build(catalog, TRAIN), bad)


def test_id_adapter_rules(catalog: cat.CatalogIndex) -> None:
    model = TwoTowerModel(2, 3, 2)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        model.item_embedding.weight.copy_(torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0]]))
    adapter = IdTwoTowerAdapter(
        catalog, model, {"U1": 0, "U2": 1}, {"P1": 0, "P2": 1, "P10": 2}, CUT
    )
    assert ids(adapter.generate("U1", 9, S)) == ["P2", "P1"]  # P10 ineligible, unmapped skipped
    assert adapter.generate("U9", 9, S) == []
    with pytest.raises(ValueError):
        IdTwoTowerAdapter(catalog, model, {}, {}, CUT + H)


# ------------------------------------------------------------ harness integration


def _recall(ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int) -> float:
    vals = [len(set(r[:k]) & set(g)) / len(g) for r, g in zip(ranked, relevant, strict=True) if g]
    return sum(vals) / len(vals)


def _coverage(ranked: Sequence[Sequence[str]], size: int, k: int) -> float:
    return len({p for r in ranked for p in r[:k]}) / size


DOUBLES = ev.Metrics(recall_at_k=_recall, coverage=_coverage)  # TEST DOUBLES only


def test_every_method_passes_harness_validation(stats: cat.TrainStats) -> None:
    valid = _frame(
        [
            _ev(20, "U1", "S20", "view", CUT + H, 5),
            _ev(21, "U1", "S20", "purchase", CUT + 2 * H, 5),
            _ev(22, "U2", "S21", "purchase", CUT + H, 2),
            _ev(23, "U6", "S22", "purchase", CUT + H, 10),
            _ev(24, "U8", "S23", "view", CUT + H, 8),  # after cutoff: must not reach U8's history
        ]
    )
    events = pd.concat([TRAIN, valid], ignore_index=True)
    makers = {
        "random": lambda store: RandomGenerator(stats.catalog),
        "global_popularity": lambda store: GlobalPopularityGenerator(stats.catalog, TRAIN),
        "cell_popularity": lambda store: cat.CellPopularityGenerator(stats),
        "purchase_history": lambda store: cat.PurchaseHistoryGenerator(stats),
        "view_history": lambda store: cat.ViewHistoryGenerator(stats, store),
        "conversion": lambda store: cat.ConversionGenerator(stats, RANKING),
    }
    for name, make in makers.items():
        snap = ev.evaluate_snapshot(
            make, events, PRODUCTS, CUT, END, HistoryFeatureUpdater(), DOUBLES, k=3
        )
        roll = ev.evaluate_rolling(
            make, events, PRODUCTS, CUT, END, HistoryFeatureUpdater(), DOUBLES, k=3
        )
        assert snap.n_queries == 3 and roll.n_queries == 3, name
        assert snap.unreachable_relevant == [("U6", "P10")], name


def test_view_history_never_sees_post_cutoff_views(stats: cat.TrainStats) -> None:
    valid = _frame(
        [_ev(30, "U8", "S30", "view", CUT + H, 8), _ev(31, "U8", "S30", "purchase", CUT + 2 * H, 8)]
    )
    seen: list[OnlineUserFeatures] = []

    def make(store: object) -> cat.ViewHistoryGenerator:
        seen.append(store.get("U8"))  # type: ignore[attr-defined]
        return cat.ViewHistoryGenerator(stats, store)  # type: ignore[arg-type]

    report = ev.evaluate_snapshot(
        make,
        pd.concat([TRAIN, valid], ignore_index=True),
        PRODUCTS,
        CUT,
        END,
        HistoryFeatureUpdater(),
        DOUBLES,
        k=3,
    )
    assert seen[0].recent_views == []  # the VALID view of P8 is not history at as_of
    assert report.per_query[0]["n_candidates"] == 0  # so V2 has no evidence for U8


# ------------------------------------------------------------ Step 2 confirmations


def test_tie_salt_moves_only_ties(catalog: cat.CatalogIndex) -> None:
    plain = cat.CatalogIndex(PRODUCTS, CUT, tie_salt="")
    salted = cat.CatalogIndex(PRODUCTS, CUT, tie_salt="s1")
    assert ids(RandomGenerator(plain).generate("U1", 9, S)) == ids(
        RandomGenerator(catalog).generate("U1", 9, S)
    )  # default salt is the realized order
    orders = {
        tuple(ids(RandomGenerator(cat.CatalogIndex(PRODUCTS, CUT, f"s{i}")).generate("U1", 9, S)))
        for i in range(8)
    }
    assert len(orders) > 1  # salts permute ties
    a = GlobalPopularityGenerator(plain, TRAIN).generate("U1", 9, S)
    b = GlobalPopularityGenerator(salted, TRAIN).generate("U1", 9, S)
    assert ids(a)[:2] == ids(b)[:2] == ["P1", "P4"]  # score order unchanged
    assert set(ids(a)) == set(ids(b))  # same eligible set
    assert [c.score for c in a] == [c.score for c in b]


def test_v3_requires_part_a_ranking_samples(stats: cat.TrainStats) -> None:
    with pytest.raises(ValueError, match="RankingSample"):
        cat.ConversionGenerator(stats, TRAIN)  # an event log is not a ranking-sample file
    with pytest.raises(ValueError, match="0/1"):
        cat.ConversionGenerator(stats, RANKING.assign(purchased=[2, 0, 1, 0, 1]))


def test_rolling_v1_frozen_v2_absorbs_in_window_views(stats: cat.TrainStats) -> None:
    valid = _frame(
        [
            _ev(40, "U1", "S40", "view", CUT + H, 8),
            _ev(41, "U1", "S40", "purchase", CUT + 2 * H, 8),
            _ev(42, "U1", "S41", "purchase", CUT + 5 * H, 1),
        ]
    )
    events = pd.concat([TRAIN, valid], ignore_index=True)
    seen: dict[str, list[list[str]]] = {"v1": [], "v2": []}

    class Recorder:
        def __init__(self, inner: object, key: str) -> None:
            self.inner, self.key = inner, key
            self.data_cutoff = CUT

        def generate(self, user_id: str, n: int, session: SessionState) -> list:  # type: ignore[type-arg]
            out = self.inner.generate(user_id, n, session)  # type: ignore[attr-defined]
            seen[self.key].append(ids(out))
            return out  # type: ignore[no-any-return]

    for key, make in (
        ("v1", lambda store: Recorder(cat.PurchaseHistoryGenerator(stats), "v1")),
        ("v2", lambda store: Recorder(cat.ViewHistoryGenerator(stats, store), "v2")),
    ):
        report = ev.evaluate_rolling(
            make, events, PRODUCTS, CUT, END, HistoryFeatureUpdater(), DOUBLES, k=2
        )
        assert [r["session_id"] for r in report.per_query] == ["S40", "S41"], key
    assert seen["v1"][0] == seen["v1"][1]  # frozen TRAIN snapshot: VALID purchase ignored
    assert seen["v2"][0] != seen["v2"][1] and seen["v2"][1][0] == "P8"  # S40 view absorbed


def test_secondary_fallback_replaces_only_empty_lists(stats: cat.TrainStats) -> None:
    valid = _frame(
        [
            _ev(50, "U1", "S50", "purchase", CUT + H, 5),
            _ev(51, "U9", "S51", "purchase", CUT + H, 2),  # no TRAIN purchases -> V1 empty
        ]
    )
    events = pd.concat([TRAIN, valid], ignore_index=True)
    fallback = cat.CellPopularityGenerator(stats)
    args = (events, PRODUCTS, CUT, END, HistoryFeatureUpdater(), DOUBLES)
    primary = ev.evaluate_snapshot(lambda s: cat.PurchaseHistoryGenerator(stats), *args, k=3)
    combo = ev.evaluate_snapshot(
        lambda s: FallbackGenerator(cat.PurchaseHistoryGenerator(stats), fallback), *args, k=3
    )
    only_fb = ev.evaluate_snapshot(lambda s: fallback, *args, k=3)
    assert primary.empty_candidate_queries == 1  # fallback share = 1/2 queries
    for p, c, f in zip(primary.per_query, combo.per_query, only_fb.per_query, strict=True):
        assert c["recall"] == (p["recall"] if p["n_candidates"] else f["recall"])
    assert combo.empty_candidate_queries == 0

"""Two-Tower x session GRU fusion (candidate/session_fusion.py) and the GRU request cache."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.contracts.model_registry import ModelDeps, ModelMeta, TrainingData
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Event, Product, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.artifacts_v2 import write_v2
from src.recommendation.candidate.features_v2 import ItemTable, VocabV2
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.candidate.session_fusion import (
    SessionFusedGenerator,
    SessionFusionSettings,
    with_session_fusion,
)
from src.recommendation.candidate.settings import FaissSettings
from src.recommendation.candidate.tower_np import WEIGHT_NAMES, TowerWeights
from src.recommendation.session.encoder import GRUSessionEncoder
from src.recommendation.session.features import SessionVocab, cell_key
from src.recommendation.session.model import SessionGRU

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUT = T0 + timedelta(days=10)
FS = FaissSettings(index_type="hnsw", hnsw_m=8, hnsw_ef_construction=40, hnsw_ef_search=64,
                   search_k=20, candidate_n=10)  # fmt: skip
L1, L3, COLORS = (
    ["여성복", "남성복", "아동복"],
    ["티셔츠", "모자", "바지", "니트"],
    ["검정", "흰색"],
)
USERS = [User(user_id=u, age_group="20s", gender="F", signup_at=T0, persona="trendsetter")
         for u in ("U1", "U2")]  # fmt: skip
ON = SessionFusionSettings(weight=0.5, top_cells=2, per_cell=5)


def _products() -> list[Product]:
    return [
        Product(product_id=f"P{i:03d}", name_ko="n", name_en="n", desc_ko="d",
                category_l1=L1[i % 3], category_l2="x", category_l3=L3[i % 4],
                color=COLORS[i % 2], price=1000 + 500 * i, image_path="i.jpg",
                registered_at=T0 + timedelta(days=12 if i >= 115 else i % 5))
        for i in range(120)
    ]  # fmt: skip


PRODUCTS = _products()
BY_ID = {p.product_id: p for p in PRODUCTS}


def _weights(vocab: VocabV2, dim: int = 4) -> dict[str, NDArray[np.float32]]:
    rng = np.random.default_rng(0)
    w: dict[str, NDArray[np.float32]] = {}
    for i, n in enumerate(vocab.item_sizes):
        for name, width in (("item_emb", dim), ("item_bias", 1), ("hist_emb", dim)):
            table = rng.normal(size=(n, width)).astype(np.float32)
            table[0] = 0.0
            w[f"{name}_{i}"] = table
    w["item_price_w"] = rng.normal(size=dim).astype(np.float32)
    w["item_price_b"] = rng.normal(size=1).astype(np.float32)
    w["hist_price_w"] = rng.normal(size=dim).astype(np.float32)
    for name, n in (("age_emb", vocab.profile_sizes[0]), ("gender_emb", vocab.profile_sizes[1])):
        table = rng.normal(size=(n, dim)).astype(np.float32)
        table[0] = 0.0
        w[name] = table
    w["user_proj_w"] = rng.normal(size=(dim, 3 * dim)).astype(np.float32)
    w["user_proj_b"] = rng.normal(size=dim).astype(np.float32)
    assert set(w) == set(WEIGHT_NAMES)
    return w


def _store() -> InMemoryFeatureStore:
    store = InMemoryFeatureStore(HistoryFeatureUpdater())
    history = {"U1": ["P001", "P005", "P009"], "U2": ["P002", "P014", "P026"]}
    store.ingest([
        Event(event_id=f"E{n}{i}", user_id=u, session_id=f"S{n}", event_type="view",
              product_id=p, timestamp=T0 + timedelta(hours=i))
        for n, (u, views) in enumerate(history.items(), start=1) for i, p in enumerate(views)
    ])  # fmt: skip
    return store


class Parts:
    def __init__(self) -> None:
        self.vocab = VocabV2.build(PRODUCTS, USERS, CUT, price_buckets=3)
        self.table = ItemTable(self.vocab, PRODUCTS)
        self.weights = _weights(self.vocab)
        self.tower = TowerWeights(self.weights)
        self.vectors = self.tower.faiss_vectors(self.table.fields, self.table.z)
        self.index = faiss_v2.build_index(self.vectors, "hnsw", FS)
        self.store = _store()
        self.base = FaissCandidateGenerator(
            self.tower, self.table, self.vectors, self.index, self.store,
            {u.user_id: u for u in USERS}, history_limit=20, search_k=FS.search_k,
        )  # fmt: skip
        self.session_vocab = SessionVocab.fit(PRODUCTS, price_buckets=3)


@pytest.fixture
def parts() -> Parts:
    return Parts()


class FixedCells:
    """Cell-probability encoder with a fixed distribution (controlled short-term interest)."""

    def __init__(self, vocab: SessionVocab, probs: dict[str, float] | None) -> None:
        self._vocab = vocab
        self.probs = probs
        self.calls = 0

    @property
    def vocab(self) -> SessionVocab:
        return self._vocab

    def next_cell_probabilities(self, clicks: Sequence[str]) -> NDArray[np.float64] | None:
        self.calls += 1
        if not clicks or self.probs is None:
            return None
        out = np.full(self._vocab.n_targets, 1e-6)
        for label, p in self.probs.items():
            out[self._vocab.state.targets.index(label)] = p
        result: NDArray[np.float64] = out / out.sum()
        return result


def _gru(vocab: SessionVocab) -> GRUSessionEncoder:
    torch.manual_seed(0)
    model = SessionGRU(vocab.table_sizes, vocab.n_targets, embedding_dim=4, hidden_dim=8)
    return GRUSessionEncoder(vocab, model, PRODUCTS, max_len=5)


def _cells(ids: Sequence[str]) -> list[str | None]:
    return [cell_key(BY_ID[p]) for p in ids]


TARGET = "아동복 / 바지"  # P010, P022, ... (i % 3 == 2 and i % 4 == 2)
SESSION = SessionState(session_id="S9", recent_clicks=["P010"])


def test_disabled_or_unusable_returns_the_base_generator(parts: Parts) -> None:
    gru = _gru(parts.session_vocab)
    deps = ModelDeps(config={"two_tower": {}}, products=PRODUCTS, users=USERS,
                     feature_store=parts.store, session_encoder=gru)  # fmt: skip
    assert with_session_fusion(parts.base, deps) is parts.base  # no section
    off = {"two_tower": {"session_fusion": {"weight": 0.0, "top_cells": 3, "per_cell": 10}}}
    assert (
        with_session_fusion(parts.base, ModelDeps(**{**deps.__dict__, "config": off})) is parts.base
    )
    on = {"two_tower": {"session_fusion": {"weight": 0.5, "top_cells": 3, "per_cell": 10}}}
    no_gru = ModelDeps(**{**deps.__dict__, "config": on, "session_encoder": None})
    assert with_session_fusion(parts.base, no_gru) is parts.base  # stub / missing encoder
    fused = with_session_fusion(parts.base, ModelDeps(**{**deps.__dict__, "config": on}))
    assert isinstance(fused, SessionFusedGenerator)
    with pytest.raises(ValueError):
        SessionFusionSettings(weight=1.5)


def test_empty_unknown_or_no_probability_sessions_equal_base(parts: Parts) -> None:
    fused = SessionFusedGenerator(parts.base, _gru(parts.session_vocab), PRODUCTS, ON)
    for user in ("U1", "U2"):
        expected = parts.base.generate(user, 10, SessionState())
        assert fused.generate(user, 10, SessionState()) == expected  # empty session
        unknown = SessionState(session_id="S9", recent_clicks=["P999999"])
        assert fused.generate(user, 10, unknown) == expected  # no catalog-known click
    none = SessionFusedGenerator(parts.base, FixedCells(parts.session_vocab, None), PRODUCTS, ON)
    assert none.generate("U1", 10, SESSION) == parts.base.generate("U1", 10, SESSION)
    assert fused.generate("U404", 10, SESSION) == []  # no long-term history: same as base
    assert fused.generate("U1", 0, SESSION) == []


def test_session_interest_moves_candidates_toward_the_predicted_cell(parts: Parts) -> None:
    enc = FixedCells(parts.session_vocab, {TARGET: 0.9})
    fused = SessionFusedGenerator(parts.base, enc, PRODUCTS, SessionFusionSettings(1.0, 2, 5))
    before = [c.product_id for c in parts.base.generate("U1", 10, SESSION)]
    after = [c.product_id for c in fused.generate("U1", 10, SESSION)]
    assert _cells(after).count(TARGET) > _cells(before).count(TARGET)
    other = FixedCells(parts.session_vocab, {"여성복 / 티셔츠": 0.9})
    moved = SessionFusedGenerator(parts.base, other, PRODUCTS, SessionFusionSettings(1.0, 2, 5))
    assert [c.product_id for c in moved.generate("U1", 10, SESSION)] != after


def test_fused_score_formula_and_within_cell_long_term_order(parts: Parts) -> None:
    enc = FixedCells(parts.session_vocab, {TARGET: 0.6, "여성복 / 티셔츠": 0.3})
    w = 0.7
    fused = SessionFusedGenerator(parts.base, enc, PRODUCTS, SessionFusionSettings(w, 2, 5))
    out = fused.generate("U1", 30, SESSION)
    query = parts.base.query("U1")
    assert query is not None
    s_all = parts.vectors.astype(np.float64) @ query[0].astype(np.float64)
    cells = _cells(parts.table.ids)
    probs = enc.next_cell_probabilities(["x"])
    assert probs is not None
    shared = sorted({c for c in cells if c is not None})
    lse = {c: np.log(np.sum(np.exp([s for s, k in zip(s_all, cells, strict=True) if k == c])))
           for c in shared}  # fmt: skip
    total_long = np.log(sum(np.exp(v) for v in lse.values()))
    short = {c: probs[parts.session_vocab.state.targets.index(c)] for c in shared}
    total_short = sum(short.values())
    for cand in out:
        c = cell_key(BY_ID[cand.product_id])
        row = parts.table.position[cand.product_id]
        expected = s_all[row] + w * (np.log(short[c] / total_short) - (lse[c] - total_long))
        assert cand.score == pytest.approx(expected, rel=1e-6)  # cell masses use float32 scores
    # inside one cell the fusion adds a constant, so the User Tower order is kept
    in_target = [c for c in out if cell_key(BY_ID[c.product_id]) == TARGET]
    tower_scores = [s_all[parts.table.position[c.product_id]] for c in in_target]
    assert tower_scores == sorted(tower_scores, reverse=True)
    keys = [(-c.score, c.product_id) for c in out]
    assert keys == sorted(keys) and len({c.product_id for c in out}) == len(out)
    assert all(c.product_id in parts.table.position for c in out)  # indexed items only
    assert out == fused.generate("U1", 30, SESSION)  # deterministic


def test_long_term_preference_still_differs_between_users(parts: Parts) -> None:
    enc = FixedCells(parts.session_vocab, {TARGET: 0.9})
    fused = SessionFusedGenerator(parts.base, enc, PRODUCTS, ON)
    u1 = [c.product_id for c in fused.generate("U1", 10, SESSION)]
    u2 = [c.product_id for c in fused.generate("U2", 10, SESSION)]
    assert u1 != u2


def test_one_probability_call_per_request(parts: Parts) -> None:
    enc = FixedCells(parts.session_vocab, {TARGET: 0.9})
    SessionFusedGenerator(parts.base, enc, PRODUCTS, ON).generate("U1", 10, SESSION)
    assert enc.calls == 1


def test_gru_cache_shares_one_forward_pass_between_fusion_and_interest(parts: Parts) -> None:
    gru = _gru(parts.session_vocab)
    probs = gru.next_cell_probabilities(["P010", "P003"])
    label = gru.interest(["P010", "P003"])
    assert gru.forward_calls == 1 and probs is not None
    assert label == parts.session_vocab.target_label(int(np.argmax(probs)))
    gru.encode(["P010", "P003", "P999999"])  # unknown id dropped -> same input, cache hit
    assert gru.forward_calls == 1
    gru.interest(["P003", "P010"])  # order matters -> new forward pass
    assert gru.forward_calls == 2
    assert gru.next_cell_probabilities([]) is None and gru.interest([]) is None


def test_loader_wraps_only_when_configured(parts: Parts, tmp_path: Path) -> None:
    meta = ModelMeta(model="two_tower", version=1, created_at=datetime(2026, 11, 28, tzinfo=UTC),
                     data=TrainingData(train_end=CUT, valid_end=CUT + timedelta(days=5),
                                       n_events=3), metrics={}, params={})  # fmt: skip
    version_dir = tmp_path / "two_tower" / "v1"
    write_v2(version_dir, meta, parts.vocab, parts.weights, parts.table, parts.vectors,
             parts.index, FS, 20, {"run_dir": "test"})  # fmt: skip
    gru = _gru(parts.session_vocab)
    base_cfg: dict[str, Any] = {"two_tower": {}}
    deps = ModelDeps(config=base_cfg, products=PRODUCTS, users=USERS,
                     feature_store=parts.store, session_encoder=gru)  # fmt: skip
    plain = load(version_dir, meta, deps)
    assert isinstance(plain, FaissCandidateGenerator)
    on = {"two_tower": {"session_fusion": {"weight": 0.5, "top_cells": 2, "per_cell": 5}}}
    fused = load(version_dir, meta, ModelDeps(**{**deps.__dict__, "config": on}))
    assert isinstance(fused, SessionFusedGenerator)
    assert fused.generate("U1", 10, SessionState()) == plain.generate("U1", 10, SessionState())
    assert fused.data_cutoff == plain.data_cutoff  # base attributes stay reachable


class ExactCells(FixedCells):
    """Probabilities with exact zeros (no floor) or NaN, to exercise the numerics."""

    def __init__(self, vocab: SessionVocab, probs: NDArray[np.float64]) -> None:
        super().__init__(vocab, {})
        self.array = probs

    def next_cell_probabilities(self, clicks: Sequence[str]) -> NDArray[np.float64] | None:
        return self.array


def test_zero_tiny_and_nan_probabilities_stay_finite_or_fall_back(parts: Parts) -> None:
    v = parts.session_vocab
    zero = np.zeros(v.n_targets)
    zero[v.state.targets.index(TARGET)] = 1.0  # every other cell exactly 0
    fused = SessionFusedGenerator(parts.base, ExactCells(v, zero), PRODUCTS, ON)
    out = fused.generate("U1", 30, SESSION)
    assert out and all(np.isfinite(c.score) for c in out)
    assert cell_key(BY_ID[out[0].product_id]) == TARGET
    assert out == fused.generate("U1", 30, SESSION)
    tiny = np.full(v.n_targets, 1e-300)
    tiny[v.state.targets.index(TARGET)] = 1.0
    out = SessionFusedGenerator(parts.base, ExactCells(v, tiny), PRODUCTS, ON).generate(
        "U1", 30, SESSION
    )
    assert all(np.isfinite(c.score) for c in out)
    nan = np.full(v.n_targets, np.nan)
    fallback = SessionFusedGenerator(parts.base, ExactCells(v, nan), PRODUCTS, ON)
    assert fallback.generate("U1", 10, SESSION) == parts.base.generate("U1", 10, SESSION)


def test_gru_log_softmax_has_no_underflow(parts: Parts) -> None:
    gru = _gru(parts.session_vocab)
    clicks = ["P010", "P003"]
    probs, logp = gru.next_cell_probabilities(clicks), gru.next_cell_log_probabilities(clicks)
    assert probs is not None and logp is not None
    assert np.allclose(np.log(probs), logp)
    with torch.no_grad():  # extreme logits: plain softmax underflows to exact zeros
        gru._model.head.bias.copy_(torch.linspace(-2000.0, 2000.0, parts.session_vocab.n_targets))
    other = ["P011", "P004"]  # new input -> new forward pass with the extreme head
    probs, logp = gru.next_cell_probabilities(other), gru.next_cell_log_probabilities(other)
    assert probs is not None and logp is not None
    assert (probs == 0.0).any() and np.isfinite(logp).all()
    out = SessionFusedGenerator(parts.base, gru, PRODUCTS, ON).generate(
        "U1", 20, SessionState(session_id="S9", recent_clicks=other)
    )
    assert out and all(np.isfinite(c.score) for c in out)


def test_gru_cache_is_exact_per_input_and_per_instance(parts: Parts) -> None:
    from src.recommendation.session.encoder import CACHE_SIZE

    a, b = _gru(parts.session_vocab), _gru(parts.session_vocab)
    torch.manual_seed(1)
    b._model.head.reset_parameters()  # a different model version
    clicks = ["P010", "P003"]
    pa, pb = a.next_cell_probabilities(clicks), b.next_cell_probabilities(clicks)
    assert pa is not None and pb is not None and not np.allclose(pa, pb)  # no sharing
    assert a.forward_calls == 1 and b.forward_calls == 1
    # same input from another user / session -> the same (pure-function) prediction
    again = a.next_cell_probabilities(list(clicks))
    assert again is not None and np.array_equal(again, pa) and a.forward_calls == 1
    # eviction: after CACHE_SIZE other distinct inputs the entry is recomputed, identically
    ids = [p.product_id for p in PRODUCTS]
    seen = {a._clicks.encode(clicks, 5).tobytes()}
    for first in ids:
        for second in ids:
            for third in ids[:3]:
                key = a._clicks.encode([first, second, third], 5).tobytes()
                if key not in seen and len(seen) <= CACHE_SIZE + 5:
                    seen.add(key)
                    a.next_cell_probabilities([first, second, third])
    assert len(seen) > CACHE_SIZE + 1
    calls = a.forward_calls
    recomputed = a.next_cell_probabilities(clicks)
    assert a.forward_calls == calls + 1 and recomputed is not None
    assert np.array_equal(recomputed, pa)

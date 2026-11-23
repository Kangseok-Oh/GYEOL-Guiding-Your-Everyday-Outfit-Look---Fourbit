"""DeepFM v2: FM math, masking, shapes, encoder, point-in-time replay, ranker, artifacts."""

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts.features import FeatureStore, OnlineUserFeatures
from src.contracts.model_registry import CURRENT_FILE, ModelDeps, ModelMeta, TrainingData
from src.contracts.recommendation import Ranker, RankingContext, SessionState
from src.contracts.schemas import Event, EventType, Persona, Product, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.ranking import loader as loader_module
from src.recommendation.ranking.artifacts_v2 import load_artifacts_v2, save_artifacts_v2
from src.recommendation.ranking.dataset_v2 import build_frame, replay_states
from src.recommendation.ranking.features_v2 import (
    DENSE_FIELDS,
    MISSING_INDEX,
    MULTI_FIELDS,
    SINGLE_FIELDS,
    RankingEncoder,
)
from src.recommendation.ranking.model_v2 import DeepFMV2, fm_interaction, masked_mean
from src.recommendation.ranking.ranker_v2 import HistoryDeepFMRanker
from src.serving.models import Fallbacks, ModelSet

T0 = datetime(2019, 10, 1, 12, tzinfo=UTC)
TRAIN_END = datetime(2019, 10, 11, tzinfo=UTC)
VALID_END = datetime(2019, 10, 23, tzinfo=UTC)
DENSE = {name: i for i, name in enumerate(DENSE_FIELDS)}


def product(pid: str, l1: str, l3: str, color: str, price: int, days_old: int = 100) -> Product:
    return Product(
        product_id=pid, name_ko="이름", name_en="name", desc_ko="설명",
        category_l1=l1, category_l2=l1 + "-mid", category_l3=l3, color=color, price=price,
        image_path=f"raw/{pid}.jpg", registered_at=T0 - timedelta(days=days_old),
    )  # fmt: skip


def user(uid: str, age: str = "20s", gender: str = "F") -> User:
    return User(
        user_id=uid, age_group=age, gender=gender, signup_at=T0,  # type: ignore[arg-type]
        persona=Persona.PRAGMATIST,
    )  # fmt: skip


CATALOG = [
    product("P1", "상의", "반팔", "검정", 10000),
    product("P2", "상의", "반팔", "흰색", 20000),
    product("P3", "하의", "청바지", "파랑", 40000),
    product("P4", "하의", "청바지", "검정", 30000, days_old=2),  # new item
    product("P5", "신발", "운동화", "보라", 90000),  # never in fitting rows
]
USERS = [user("U1"), user("U2", "30s", "M"), user("U3")]
FIT_ROWS = [("U1", "P1"), ("U1", "P2"), ("U2", "P3"), ("U2", "P4"), ("U1", "P3"), ("U2", "P1")]


def encoder(id_min_count: int = 1) -> RankingEncoder:
    return RankingEncoder.fit(
        FIT_ROWS, CATALOG, USERS, price_buckets=2, id_min_count=id_min_count,
        history_limit=5, new_item_days=7,
    )  # fmt: skip


def model(enc: RankingEncoder, seed: int = 42, max_position: int = 10) -> DeepFMV2:
    torch.manual_seed(seed)
    return DeepFMV2(enc.table_sizes, 4, (8,), dropout=0.0, max_position=max_position)


def state(views: list[str], session: list[str] | None = None, n: int = 0) -> OnlineUserFeatures:
    clicks = session or []
    return OnlineUserFeatures(
        user_id="U1", recent_views=views, session_id="S1" if clicks else None,
        session_clicks=clicks, session_click_count=len(clicks), n_events_total=n,
    )  # fmt: skip


class Store:
    def __init__(self, states: dict[str, OnlineUserFeatures]) -> None:
        self.states = states
        self.calls: list[str] = []

    def get(self, user_id: str) -> OnlineUserFeatures:
        self.calls.append(user_id)
        return self.states.get(user_id) or OnlineUserFeatures(user_id=user_id)

    def ingest(self, events: Any) -> None:
        raise AssertionError("the ranker must not write to the FeatureStore")


CONTEXT = RankingContext(request_time=T0, session=SessionState())


# ---- model math ------------------------------------------------------------------------


def test_fm_interaction_equals_explicit_pairwise_dot_products() -> None:
    torch.manual_seed(0)
    v = torch.randn(3, 5, 4, dtype=torch.float64)
    explicit = sum((v[:, i] * v[:, j]).sum(-1) for i in range(5) for j in range(i + 1, 5))
    assert torch.allclose(fm_interaction(v), cast(torch.Tensor, explicit))
    with pytest.raises(ValueError):
        fm_interaction(torch.zeros(3, 4))


def test_masked_mean_ignores_padding_and_empty_history_is_zero() -> None:
    values = torch.tensor([[[[1.0], [3.0], [100.0]]], [[[5.0], [6.0], [7.0]]]])
    mask = torch.tensor([[[True, True, False]], [[False, False, False]]])
    out = masked_mean(values, mask)
    assert out.shape == (2, 1, 1)
    assert out[0, 0, 0] == 2.0 and out[1, 0, 0] == 0.0


def test_forward_shapes_parts_sum_and_padding_rows() -> None:
    enc = encoder()
    net = model(enc)
    b = 6
    single = torch.zeros(b, len(SINGLE_FIELDS), dtype=torch.long)
    history = torch.zeros(b, len(MULTI_FIELDS), 5, dtype=torch.long)
    dense = torch.zeros(b, len(DENSE_FIELDS))
    parts = net.parts(single, history, dense)
    logits = net(single, history, dense)
    assert logits.shape == (b,)
    assert torch.allclose(logits, parts.bias + parts.linear + parts.fm + parts.deep)
    assert torch.all(parts.fm == 0) and torch.all(parts.linear == 0)  # all-missing input
    assert net.field_vectors(single, history, dense).shape == (b, net_fields(), 4)
    with pytest.raises(ValueError):
        net(single[:, :3], history, dense)
    with pytest.raises(ValueError):
        bad = single.clone()
        bad[0, 0] = enc.table_sizes["user_id"]
        net(bad, history, dense)


def net_fields() -> int:
    return len(SINGLE_FIELDS) + len(MULTI_FIELDS) + len(DENSE_FIELDS)


def test_position_bias_only_applies_when_position_is_passed() -> None:
    enc = encoder()
    net = model(enc)
    with torch.no_grad():
        net.position_bias.weight[1:, 0] = torch.linspace(1.0, -1.0, 10)
    single = torch.ones(2, len(SINGLE_FIELDS), dtype=torch.long)
    history = torch.zeros(2, len(MULTI_FIELDS), 5, dtype=torch.long)
    dense = torch.zeros(2, len(DENSE_FIELDS))
    free = net(single, history, dense)
    assert free[0] == free[1]
    logged = net(single, history, dense, torch.tensor([1, 10]))
    assert logged[0] > logged[1]


# ---- encoder ---------------------------------------------------------------------------


def test_encoder_unknowns_map_to_missing_and_vocab_is_fit_rows_only() -> None:
    enc = encoder(id_min_count=2)
    catalog = enc.catalog(CATALOG)
    single, _, _ = enc.raw_request(catalog, None, state([]), ["P5", "P_UNKNOWN", "P1"], T0)
    assert list(single[0, :3]) == [MISSING_INDEX] * 3  # unknown user
    p5 = single[0, 3:]
    assert list(p5[:5]) == [MISSING_INDEX] * 5  # P5 never in fitting rows: id + attributes
    assert list(single[1, 3:]) == [MISSING_INDEX] * 6  # not in catalog -> neutral row
    assert single[2, 3] != MISSING_INDEX  # P1 has 2 fitting rows >= id_min_count
    uid_u3 = enc.user_indices(USERS[2])[0]
    assert uid_u3 == MISSING_INDEX  # U3 has no fitting rows


def test_dense_history_features_match_hand_computation() -> None:
    enc = encoder()
    catalog = enc.catalog(CATALOG)
    hist = state(["P1", "P2", "P3"], session=["P3"], n=7)
    _, history, raw = enc.raw_request(catalog, USERS[0], hist, ["P2", "P4", "P1"], T0)
    p2, p4 = raw[0], raw[1]
    assert p2[DENSE["hist_same_l1"]] == pytest.approx(2 / 3)
    assert p2[DENSE["hist_same_l3"]] == pytest.approx(2 / 3)
    assert p2[DENSE["hist_same_color"]] == pytest.approx(1 / 3)
    assert p2[DENSE["viewed_before"]] == 1.0 and p4[DENSE["viewed_before"]] == 0.0
    assert p4[DENSE["session_same_l3"]] == 1.0 and p2[DENSE["session_same_l3"]] == 0.0
    assert p4[DENSE["is_new"]] == 1.0 and p2[DENSE["is_new"]] == 0.0
    assert p2[DENSE["log_events_total"]] == pytest.approx(np.log1p(7))
    assert p2[DENSE["has_history"]] == 1.0
    assert history.shape == (len(MULTI_FIELDS), 5)
    assert (history[:, :3] != 0).all() and (history[:, 3:] == 0).all()
    _, empty_hist, empty = enc.raw_request(catalog, USERS[0], state([]), ["P2"], T0)
    assert (empty_hist == 0).all() and empty[0, DENSE["has_history"]] == 0.0


def test_encoder_state_round_trip_is_identical() -> None:
    enc = encoder()
    raw = np.random.default_rng(0).normal(size=(10, len(DENSE_FIELDS)))
    enc = enc.with_dense_stats(raw)
    again = RankingEncoder.from_state(enc.to_state())
    a = enc.encode_request(enc.catalog(CATALOG), USERS[0], state(["P1"]), ["P1", "P3"], T0)
    b = again.encode_request(again.catalog(CATALOG), USERS[0], state(["P1"]), ["P1", "P3"], T0)
    assert np.array_equal(a.single, b.single) and np.array_equal(a.dense, b.dense)


# ---- point-in-time replay and labels ---------------------------------------------------


def _events() -> pd.DataFrame:
    rows = [
        ("E1", "U1", "S1", "impression", "P1", 1, T0),
        ("E2", "U1", "S1", "view", "P1", None, T0 + timedelta(seconds=5)),
        ("E3", "U1", "S1", "impression", "P2", 1, T0 + timedelta(seconds=60)),
        ("E4", "U1", "S1", "view", "P2", None, T0 + timedelta(seconds=65)),
        ("E5", "U1", "S2", "impression", "P3", 1, T0 + timedelta(seconds=600)),
    ]
    cols = [
        "event_id",
        "user_id",
        "session_id",
        "event_type",
        "product_id",
        "position",
        "timestamp",
    ]
    return pd.DataFrame(rows, columns=cols)


def test_replay_is_strictly_before_request_and_matches_d_feature_store() -> None:
    events = _events()
    requests = events[events.event_type == "impression"][["user_id", "session_id", "timestamp"]]
    states = replay_states(events, requests, HistoryFeatureUpdater(5))
    assert states[0].recent_views == []  # its own click (E2) is in the future
    assert states[1].recent_views == ["P1"]  # sees E2, not its own click E4
    assert states[2].recent_views == ["P1", "P2"]
    # parity: D's InMemoryFeatureStore fed with the same events up to each request
    for i, when in enumerate(requests["timestamp"]):
        store = InMemoryFeatureStore(HistoryFeatureUpdater(5))
        store.ingest([_to_event(r) for r in events.itertuples() if r.timestamp < when])
        assert store.get("U1") == states[i].model_copy(update={"user_id": "U1"})


def _to_event(r: Any) -> Event:
    return Event(
        event_id=r.event_id, user_id=r.user_id, session_id=r.session_id,
        event_type=EventType(r.event_type), product_id=r.product_id,
        position=None if pd.isna(r.position) else int(r.position), timestamp=r.timestamp,
    )  # fmt: skip


def test_build_frame_keeps_labels_and_positions_aligned() -> None:
    events = _events()
    samples = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U1"],
            "session_id": ["S1", "S1", "S1", "S1"],
            "product_id": ["P3", "P1", "P2", "P4"],
            "position": [2, 1, 1, 2],
            "timestamp": [T0, T0, T0 + timedelta(seconds=60), T0 + timedelta(seconds=60)],
            "clicked": [0, 1, 1, 0],
            "purchased": [0, 0, 0, 0],
        }
    )
    enc = encoder()
    frame = build_frame(samples, events, enc, CATALOG, USERS, HistoryFeatureUpdater(5))
    # ordered by request then position: (T0: P1, P3), (T0+60: P2, P4)
    assert frame.position.tolist() == [1, 2, 1, 2]
    assert frame.label.tolist() == [1, 0, 1, 0]
    assert frame.request.tolist() == [0, 0, 1, 1]
    p_index = enc.catalog(CATALOG).indices[:, 0]
    assert frame.single[:, 3].tolist() == [p_index[0], p_index[2], p_index[1], p_index[3]]
    assert (frame.history[0] == 0).all() and (frame.history[1][:, 0] != 0).all()


# ---- ranker ----------------------------------------------------------------------------


def _ranker(store: Store | None = None) -> tuple[HistoryDeepFMRanker, Store]:
    enc = encoder()
    s = store or Store({"U1": state(["P1", "P3"], ["P3"], 4)})
    return HistoryDeepFMRanker(enc, model(enc), CATALOG, USERS, cast(FeatureStore, s)), s


def test_ranker_keeps_order_duplicates_and_is_deterministic() -> None:
    ranker, store = _ranker()
    ids = ["P3", "P1", "P_MISSING", "P1", "P5"]
    scores = ranker.score("U1", ids, CONTEXT)
    assert len(scores) == len(ids) and scores[1] == scores[3]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert ranker.score("U1", ids, CONTEXT) == scores
    single = ranker.score("U1", ["P3"], CONTEXT)
    assert single[0] == pytest.approx(scores[0], abs=1e-6)  # batch-independent
    reversed_scores = ranker.score("U1", ids[::-1], CONTEXT)
    assert reversed_scores == pytest.approx(scores[::-1], abs=1e-6)
    assert store.calls and set(store.calls) == {"U1"}


def test_ranker_empty_candidates_and_unknown_user() -> None:
    ranker, store = _ranker()
    assert ranker.score("U1", [], CONTEXT) == []
    assert store.calls == []
    scores = ranker.score("U_NEW", ["P1", "P2"], CONTEXT)
    assert len(scores) == 2


def test_ranker_handles_300_candidates() -> None:
    catalog = CATALOG + [
        product(f"P{1000 + i}", "상의", "반팔", "검정", 1000 + i) for i in range(300)
    ]
    enc = encoder()
    ranker = HistoryDeepFMRanker(enc, model(enc), catalog, USERS, cast(FeatureStore, Store({})))
    ids = [p.product_id for p in catalog[:300]]
    assert len(ranker.score("U1", ids, CONTEXT)) == 300


# ---- artifacts and Part D loader -------------------------------------------------------


def meta(version: int = 1) -> ModelMeta:
    return ModelMeta(
        model="deepfm", version=version, created_at=VALID_END,
        data=TrainingData(train_end=TRAIN_END, valid_end=VALID_END, n_events=6),
        metrics={"auc": 0.6}, params={"format_version": 2},
    )  # fmt: skip


def _digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }  # fmt: skip


def test_artifact_round_trip_and_loader_never_activates(tmp_path: Path) -> None:
    enc = encoder()
    net = model(enc)
    target = tmp_path / "deepfm" / "v1"
    save_artifacts_v2(target, enc, net, meta())
    assert not (tmp_path / "deepfm" / CURRENT_FILE).exists()
    enc2, net2 = load_artifacts_v2(target, meta())
    store = Store({"U1": state(["P1"])})
    before = _digest(tmp_path)
    deps = ModelDeps(config={}, products=CATALOG, users=USERS,
                     feature_store=cast(FeatureStore, store))  # fmt: skip
    ranker: Ranker = loader_module.load(target, meta(), deps)
    expected = HistoryDeepFMRanker(enc, net, CATALOG, USERS, cast(FeatureStore, store))
    ids = ["P2", "P4", "P1"]
    assert ranker.score("U1", ids, CONTEXT) == expected.score("U1", ids, CONTEXT)
    assert _digest(tmp_path) == before
    assert enc2.to_state() == enc.to_state()
    assert all(
        torch.equal(a, b)
        for a, b in zip(net.state_dict().values(), net2.state_dict().values(), strict=True)
    )
    (target / "tensors.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        loader_module.load(target, meta(), deps)


class _Unused:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError("fallback must not be used when a DeepFM version is live")


def test_part_d_model_set_loads_v2(tmp_path: Path) -> None:
    enc = encoder()
    net = model(enc)
    models_dir = tmp_path / "models"
    save_artifacts_v2(models_dir / "deepfm" / "v2", enc, net, meta(2), activate=True)
    store = Store({"U1": state(["P1", "P3"])})
    deps = ModelDeps(config={}, products=CATALOG, users=USERS,
                     feature_store=cast(FeatureStore, store))  # fmt: skip
    fallbacks = Fallbacks(session_encoder=cast(Any, _Unused()), generator=cast(Any, _Unused()),
                          ranker=cast(Any, _Unused()))  # fmt: skip
    models = ModelSet(models_dir, deps, fallbacks)
    assert models.versions()["deepfm"] == 2
    expected = HistoryDeepFMRanker(enc, net, CATALOG, USERS, cast(FeatureStore, store))
    assert models.ranker.score("U1", ["P4", "P2"], CONTEXT) == expected.score(
        "U1", ["P4", "P2"], CONTEXT
    )
    with pytest.raises(ValueError, match="leakage"):
        ModelSet(models_dir, deps, fallbacks, as_of=VALID_END - timedelta(seconds=1))


def test_id_embeddings_disabled_maps_every_id_to_missing() -> None:
    enc = RankingEncoder.fit(
        FIT_ROWS, CATALOG, USERS, price_buckets=2, id_min_count=1,
        history_limit=5, new_item_days=7, id_embeddings=False,
    )  # fmt: skip
    assert enc.table_sizes["user_id"] == 1 and enc.table_sizes["product_id"] == 1
    single, _, _ = enc.raw_request(enc.catalog(CATALOG), USERS[0], state([]), ["P1"], T0)
    assert single[0, 0] == MISSING_INDEX and single[0, 3] == MISSING_INDEX
    assert single[0, 4] != MISSING_INDEX  # attributes still encoded

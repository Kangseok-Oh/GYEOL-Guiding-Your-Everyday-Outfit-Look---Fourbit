"""DeepFM item statistics (format 3): causality, snapshot parity, edge cases, model, artifacts."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from src.common.config import get_config
from src.contracts.features import FeatureStore
from src.contracts.model_registry import ModelDeps, ModelMeta, TrainingData
from src.contracts.recommendation import RankingContext, SessionState
from src.recommendation.ranking import loader as loader_module
from src.recommendation.ranking.artifacts import ARTIFACT_FILE
from src.recommendation.ranking.artifacts_v2 import artifact_format
from src.recommendation.ranking.artifacts_v3 import (
    SNAPSHOT_FILE,
    load_artifacts_v3,
    save_artifacts_v3,
)
from src.recommendation.ranking.item_stats import (
    ALL_FEATURES,
    ItemEventIndex,
    ItemFeatureEncoder,
    ItemStatsSettings,
    click_known_times,
    fit_prior,
    time_us,
    to_us,
)
from src.recommendation.ranking.model_item import DeepFMItemStats
from src.recommendation.ranking.model_v2 import DeepFMV2
from src.recommendation.ranking.ranker_v3 import ItemStatsDeepFMRanker
from src.serving.models import Fallbacks, ModelSet
from tests.test_deepfm_v2 import CATALOG, USERS, Store, _Unused, encoder, state

B = datetime(2019, 9, 1, 10, tzinfo=UTC)
K = datetime(2019, 9, 10, tzinfo=UTC)  # snapshot / knowledge cutoff
TRAIN_END = datetime(2019, 9, 10, tzinfo=UTC)
VALID_END = datetime(2019, 9, 20, tzinfo=UTC)
IDS = [p.product_id for p in CATALOG]
TO_K = int((K - B).total_seconds() // 60)  # minutes from B to K


def ev(
    eid: str, uid: str, sid: str, etype: str, pid: str, minutes: float, pos: int | None = None
) -> dict[str, Any]:
    return {"event_id": eid, "user_id": uid, "session_id": sid, "event_type": etype,
            "product_id": pid, "query": None, "position": pos,
            "timestamp": pd.Timestamp(B + timedelta(minutes=minutes))}  # fmt: skip


def events() -> pd.DataFrame:
    rows = [
        ev("e1", "U1", "S1", "impression", "P1", 0, 1),
        ev("e2", "U1", "S1", "impression", "P2", 0, 2),
        ev("e3", "U1", "S1", "view", "P1", 5),  # click of e1, known at +5 min
        ev("e4", "U1", "S1", "impression", "P1", 10, 1),  # second impression of P1, same session
        ev("e5", "U1", "S1", "view", "P1", 12),  # attributes to e4 (latest earlier impression)
        ev("e6", "U2", "S2", "view", "P3", 20),  # view before any impression: no click
        ev("e7", "U2", "S2", "impression", "P3", 30, 1),
        ev("e8", "U2", "S2", "view", "P3", 30),  # same timestamp: not after the impression
        ev("e9", "U3", "S3", "impression", "P2", TO_K - 1, 1),  # 1 minute before K
        ev("e10", "U3", "S3", "view", "P2", TO_K + 5),  # late click: known after K
    ]
    return pd.DataFrame(rows)


def settings(feature_set: str = "all", min_imps: int = 1) -> ItemStatsSettings:
    return ItemStatsSettings(feature_set, 7.0, min_imps, 1.0, 1000.0)


def index() -> ItemEventIndex:
    return ItemEventIndex(click_known_times(events()), IDS, 7.0)


def us(dt: datetime) -> int:
    return time_us(dt)


def test_click_known_time_follows_part_a_attribution() -> None:
    imp = click_known_times(events()).set_index("timestamp", append=True)
    table = click_known_times(events())
    p1 = table[table.product_id == "P1"].sort_values("timestamp")
    assert p1.clicked.tolist() == [1, 1]
    assert p1.click_ts.tolist() == [
        pd.Timestamp(B + timedelta(minutes=5)),
        pd.Timestamp(B + timedelta(minutes=12)),
    ]
    assert table[table.product_id == "P3"].clicked.tolist() == [
        0
    ]  # earlier view and same-time view
    assert table[table.product_id == "P2"].clicked.tolist() == [0, 1]
    assert len(imp) == 5


def test_counts_use_only_strictly_earlier_events_and_click_known_times() -> None:
    ix = index()
    t = np.array([us(B + timedelta(minutes=m)) for m in (0, 4, 5, 6, 11, 13)], dtype=np.int64)
    raw = ix.raw(["P1"] * 6, t, None)
    assert raw["n_imp"].tolist() == [0, 1, 1, 1, 2, 2]  # impression at t itself excluded
    assert raw["n_click"].tolist() == [0, 0, 0, 1, 1, 2]  # click counted only after its view
    assert (raw["n_click"] <= raw["n_imp"]).all()


def test_snapshot_boundary_and_late_click_are_excluded() -> None:
    snap = index().snapshot(us(K))
    row = {p: i for i, p in enumerate(snap.product_ids)}
    assert snap.n_imp[row["P2"]] == 2  # e2 and e9 (one minute before K)
    assert snap.n_click[row["P2"]] == 0  # e9's view happens after K
    at_k = index().raw(["P2"], np.array([us(K) + 10**9], dtype=np.int64), us(K))
    assert at_k["n_click"].tolist() == [0]
    on_boundary = ItemEventIndex(
        click_known_times(pd.DataFrame([ev("x", "U1", "S", "impression", "P1", 0, 1)])), IDS, 7.0
    ).snapshot(us(B))
    assert on_boundary.n_imp.sum() == 0  # event exactly at K is not known


def test_serving_snapshot_equals_event_path() -> None:
    ix = index()
    snap = ix.snapshot(us(K))
    for days in (0, 0.5, 3, 30):
        t = us(K + timedelta(days=days))
        served = snap.raw(IDS, t)
        ref = ix.raw(IDS, np.full(len(IDS), t, dtype=np.int64), us(K))
        for key in ("n_imp", "n_click"):
            assert np.array_equal(served[key], ref[key])
        for key in ("d_imp", "d_click"):
            np.testing.assert_allclose(served[key], ref[key], rtol=1e-12, atol=0)


def test_request_before_snapshot_is_rejected() -> None:
    snap = index().snapshot(us(K))
    with pytest.raises(ValueError, match="leakage"):
        snap.raw(["P1"], us(K) - 1)


def test_unknown_and_zero_impression_items_get_the_prior() -> None:
    ix = index()
    snap = ix.snapshot(us(K))
    items = ItemFeatureEncoder.fit(
        ix.raw(IDS, np.full(5, us(K), dtype=np.int64), None), snap, settings()
    )
    x = items.encode(["P5", "UNKNOWN"], K + timedelta(days=1))  # P5 never shown
    np.testing.assert_array_equal(x[0], x[1])
    raw = snap.raw(["P5", "UNKNOWN"], us(K))
    assert raw["n_imp"].tolist() == [0, 0] and raw["d_click"].tolist() == [0, 0]
    with pytest.raises(ValueError, match="Unknown product"):
        ix.raw(["UNKNOWN"], np.array([us(K)], dtype=np.int64), None)


def test_prior_is_clipped_and_falls_back_for_sparse_items() -> None:
    snap = index().snapshot(us(K))
    mu, a = fit_prior(snap, settings(min_imps=100))  # no item has 100 impressions
    assert a == 1000.0 and 0 < mu < 1
    mu2, a2 = fit_prior(snap, settings(min_imps=1))
    assert mu2 == mu and 1.0 <= a2 <= 1000.0


def test_decay_is_numerically_stable_over_long_gaps() -> None:
    snap = index().snapshot(us(K))
    far = snap.raw(IDS, us(K + timedelta(days=3650)))
    assert np.isfinite(far["d_imp"]).all() and far["d_imp"].max() < 1e-100
    items = ItemFeatureEncoder.fit(snap.raw(IDS, us(K)), snap, settings())
    assert np.isfinite(items.encode(IDS, K + timedelta(days=3650))).all()


def test_settings_from_shared_config() -> None:
    s = ItemStatsSettings.from_config(get_config())
    assert set(s.features) <= set(ALL_FEATURES) and s.half_life_days > 0
    with pytest.raises(ValueError):
        ItemStatsSettings("bogus", 7.0, 5, 1.0, 1000.0).validate()


# ---- model ---------------------------------------------------------------------------


def test_zero_item_fields_is_exactly_deepfm_v2() -> None:
    enc = encoder()
    torch.manual_seed(3)
    wrapped = DeepFMItemStats(enc.table_sizes, 4, (8,), 0, max_position=10, seed=3)
    torch.manual_seed(3)
    plain = DeepFMV2(enc.table_sizes, 4, (8,), max_position=10)
    single, hist, dense = enc.raw_request(enc.catalog(CATALOG), USERS[0], state(["P1"]), IDS, B)
    x = (torch.from_numpy(single), torch.from_numpy(hist).unsqueeze(0).expand(5, -1, -1),
         torch.from_numpy(enc.scale_dense(dense)))  # fmt: skip
    assert torch.equal(wrapped(*x, torch.zeros((5, 0))), plain(*x))


def test_item_fields_enter_linear_fm_and_dnn() -> None:
    enc = encoder()
    net = DeepFMItemStats(enc.table_sizes, 4, (8,), 2, seed=1)
    single, hist, dense = enc.raw_request(enc.catalog(CATALOG), USERS[0], state(["P1"]), IDS, B)
    out = net(torch.from_numpy(single), torch.from_numpy(hist).unsqueeze(0).expand(5, -1, -1),
              torch.from_numpy(enc.scale_dense(dense)), torch.randn(5, 2))  # fmt: skip
    out.sum().backward()
    assert net.item_first is not None
    for param in (net.item_weight, net.item_vectors, net.item_first.weight):
        assert param.grad is not None and torch.count_nonzero(param.grad) > 0
    with pytest.raises(ValueError):
        net(torch.from_numpy(single), torch.from_numpy(hist).unsqueeze(0).expand(5, -1, -1),
            torch.from_numpy(enc.scale_dense(dense)), torch.randn(5, 3))  # fmt: skip


# ---- ranker / artifacts / Part D --------------------------------------------------------


def built(feature_set: str = "all") -> tuple[Any, ItemFeatureEncoder, DeepFMItemStats]:
    enc = encoder()
    ix = index()
    snap = ix.snapshot(us(K))
    items = ItemFeatureEncoder.fit(ix.raw(IDS, np.full(5, us(K), dtype=np.int64), None), snap,
                                   settings(feature_set))  # fmt: skip
    torch.manual_seed(0)
    return enc, items, DeepFMItemStats(enc.table_sizes, 4, (8,), items.n_features, seed=0)


def meta(version: int, train_end: datetime = TRAIN_END) -> ModelMeta:
    return ModelMeta(
        model="deepfm", version=version, created_at=VALID_END,
        data=TrainingData(train_end=train_end, valid_end=VALID_END, n_events=10),
        metrics={"auc": 0.7}, params={"format_version": 3},
    )  # fmt: skip


CTX = RankingContext(request_time=K + timedelta(days=2), session=SessionState())


def test_ranker_keeps_order_duplicates_and_is_deterministic() -> None:
    enc, items, net = built()
    store = Store({"U1": state(["P1", "P3"])})
    ranker = ItemStatsDeepFMRanker(enc, items, net, CATALOG, USERS, cast(FeatureStore, store))
    a = ranker.score("U1", ["P2", "P1", "P2"], CTX)
    assert len(a) == 3 and a[0] == a[2] and a == ranker.score("U1", ["P2", "P1", "P2"], CTX)
    assert ranker.score("U1", ["P1", "P2"], CTX) == [a[1], a[0]]
    assert ranker.score("U1", [], CTX) == []
    assert len(ranker.score("U9", [IDS[i % 5] for i in range(300)], CTX)) == 300


def test_artifact_round_trip_loader_and_tamper_detection(tmp_path: Path) -> None:
    enc, items, net = built("ctr")
    vdir = tmp_path / "deepfm" / "v3"
    save_artifacts_v3(vdir, enc, items, net, meta(3))
    assert artifact_format(vdir) == 3 and not (vdir.parent / "CURRENT").exists()
    enc2, items2, net2 = load_artifacts_v3(vdir, meta(3))
    assert items2.state == items.state and items2.snapshot.product_ids == items.snapshot.product_ids
    store = cast(FeatureStore, Store({"U1": state(["P1"])}))
    deps = ModelDeps(config={}, products=CATALOG, users=USERS, feature_store=store)
    loaded = loader_module.load(vdir, meta(3), deps)
    direct = ItemStatsDeepFMRanker(enc, items, net, CATALOG, USERS, store)
    assert loaded.score("U1", IDS, CTX) == direct.score("U1", IDS, CTX)
    raw = (vdir / SNAPSHOT_FILE).read_bytes()
    (vdir / SNAPSHOT_FILE).write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        load_artifacts_v3(vdir, meta(3))
    with pytest.raises((ValueError, FileExistsError)):  # versions are immutable
        save_artifacts_v3(vdir, enc, items, net, meta(3))


def test_snapshot_after_train_end_is_rejected(tmp_path: Path) -> None:
    enc, items, net = built()
    with pytest.raises(ValueError, match="leakage"):
        save_artifacts_v3(
            tmp_path / "deepfm" / "v4", enc, items, net, meta(4, K - timedelta(days=1))
        )
    vdir = tmp_path / "deepfm" / "v5"
    save_artifacts_v3(vdir, enc, items, net, meta(5))
    info = json.loads((vdir / ARTIFACT_FILE).read_text(encoding="utf-8"))
    assert info["format_version"] == 3 and info["snapshot_time"].startswith("2019-09-10")


def test_part_d_model_set_loads_v3(tmp_path: Path) -> None:
    enc, items, net = built()
    models_dir = tmp_path / "models"
    save_artifacts_v3(models_dir / "deepfm" / "v6", enc, items, net, meta(6), activate=True)
    store = cast(FeatureStore, Store({"U1": state(["P1", "P3"])}))
    deps = ModelDeps(config={}, products=CATALOG, users=USERS, feature_store=store)
    fallbacks = Fallbacks(session_encoder=cast(Any, _Unused()), generator=cast(Any, _Unused()),
                          ranker=cast(Any, _Unused()))  # fmt: skip
    models = ModelSet(models_dir, deps, fallbacks)
    assert models.versions()["deepfm"] == 6
    direct = ItemStatsDeepFMRanker(enc, items, net, CATALOG, USERS, store)
    assert models.ranker.score("U1", ["P4", "P2"], CTX) == direct.score("U1", ["P4", "P2"], CTX)
    assert to_us(pd.DatetimeIndex([K])).tolist() == [us(K)]

"""Session GRU: vocab, ordering, padding/masking, empty sessions, no-future cases, loader."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts.features import FeatureStore
from src.contracts.model_registry import CURRENT_FILE, ModelDeps, ModelMeta, TrainingData
from src.contracts.recommendation import SessionEncoder
from src.contracts.schemas import Product
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.session import loader as loader_module
from src.recommendation.session.artifacts import load_artifacts, save_artifacts
from src.recommendation.session.dataset import build_cases, pad_batch
from src.recommendation.session.encoder import GRUSessionEncoder
from src.recommendation.session.features import PAD, ClickEncoder, SessionVocab, cell_key
from src.recommendation.session.model import SessionGRU
from src.serving.models import Fallbacks, ModelSet

T0 = datetime(2019, 10, 1, tzinfo=UTC)


def product(pid: str, l1: str, l3: str, color: str = "검정", price: int = 10000) -> Product:
    return Product(
        product_id=pid, name_ko="이름", name_en="name", desc_ko="설명", category_l1=l1,
        category_l2="중분류", category_l3=l3, color=color, price=price,
        image_path=f"raw/{pid}.jpg", registered_at=T0,
    )  # fmt: skip


# A-cell items P1..P5, B-cell items P11..P15, C-cell P21
CATALOG = (
    [product(f"P{i}", "상의", "반팔", price=10000 + i) for i in range(1, 6)]
    + [product(f"P{10 + i}", "하의", "청바지", "파랑", 40000 + i) for i in range(1, 6)]
    + [product("P21", "신발", "운동화", "흰색", 90000)]
)
A, B = "상의 / 반팔", "하의 / 청바지"


def vocab() -> SessionVocab:
    return SessionVocab.fit(CATALOG, price_buckets=3)


def model(v: SessionVocab, seed: int = 0) -> SessionGRU:
    torch.manual_seed(seed)
    return SessionGRU(v.table_sizes, v.n_targets, embedding_dim=4, hidden_dim=8)


def test_vocab_is_sorted_and_unknowns_map_to_pad() -> None:
    v = vocab()
    assert v.state.targets == sorted({A, B, "신발 / 운동화"})
    unknown = product("P99", "모자", "비니", "보라", 5000)
    l1, cell, color, bucket = v.attributes(unknown)
    assert (l1, cell, color) == (PAD, PAD, PAD) and bucket >= 1
    assert v.target_index(unknown) is None
    assert cell_key(CATALOG[0]) == A
    assert SessionVocab.from_state(v.to_state()).to_state() == v.to_state()


def test_click_encoder_keeps_order_drops_unknown_and_truncates() -> None:
    enc = ClickEncoder(vocab(), CATALOG)
    rows = enc.encode(["P1", "P_UNKNOWN", "P11", "P21"], max_len=2)
    assert rows.shape == (2, 4)
    assert rows[0, 1] == enc.vocab.attributes(CATALOG[5])[1]  # P11 (older) first
    assert rows[1, 1] == enc.vocab.attributes(CATALOG[10])[1]  # P21 newest last
    assert enc.encode([], 5).shape == (0, 4)
    assert enc.encode(["P_UNKNOWN"], 5).shape == (0, 4)


def test_padding_does_not_change_the_output_and_order_matters() -> None:
    v = vocab()
    net = model(v).eval()
    enc = ClickEncoder(v, CATALOG)
    short, long_ = enc.encode(["P1", "P11"], 20), enc.encode(["P2", "P12", "P21", "P3"], 20)
    x, lengths = pad_batch([short, long_])
    assert x.shape == (2, 4, 4) and (x[0, 2:] == 0).all()
    with torch.no_grad():
        batched = net(torch.from_numpy(x), torch.from_numpy(lengths))
        alone = net(torch.from_numpy(short[None]), torch.tensor([2]))
        reversed_ = net(torch.from_numpy(short[::-1].copy()[None]), torch.tensor([2]))
    assert batched.hidden.shape == (2, 8) and batched.logits.shape == (2, v.n_targets)
    assert torch.allclose(batched.hidden[0], alone.hidden[0], atol=1e-6)
    assert not torch.allclose(alone.hidden[0], reversed_.hidden[0])
    with pytest.raises(ValueError):
        net(torch.from_numpy(x), torch.tensor([0, 4]))


def test_encoder_empty_unknown_and_deterministic() -> None:
    v = vocab()
    enc: SessionEncoder = GRUSessionEncoder(v, model(v), CATALOG, max_len=20)
    assert enc.encode([]).shape == (8,) and not enc.encode([]).any()
    assert enc.interest([]) is None and enc.interest(["P_UNKNOWN"]) is None
    first = enc.encode(["P1", "P11"])
    assert first.dtype == np.float32 and first.shape == (8,)
    assert np.array_equal(first, enc.encode(["P1", "P11"]))
    assert enc.interest(["P1", "P11"]) in v.state.targets


def _events(rows: list[tuple[str, str, str, str | None, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (f"E{i}", "U1", s, t, p, T0 + timedelta(seconds=sec))
            for i, (s, t, p, _, sec) in enumerate((r[0], r[1], r[2], None, r[4]) for r in rows)
        ],  # fmt: skip
        columns=["event_id", "user_id", "session_id", "event_type", "product_id", "timestamp"],
    )


def test_cases_use_only_earlier_views_of_the_same_session() -> None:
    events = _events([
        ("S1", "impression", "P1", None, 0),
        ("S1", "view", "P1", None, 1),      # first view: no case
        ("S1", "cart", "P1", None, 2),
        ("S1", "view", "P11", None, 3),     # case: prefix (P1,) -> P11
        ("S1", "view", "P12", None, 4),     # case: prefix (P1, P11) -> P12
        ("S2", "impression", "P2", None, 5),
        ("S2", "view", "P2", None, 6),      # new session: reset, no case
        ("S2", "view", "P21", None, 7),     # case: prefix (P2,) -> P21
    ])  # fmt: skip
    cases = build_cases(events, HistoryFeatureUpdater(20))
    assert [(c.prefix, c.target) for c in cases] == [
        (("P1",), "P11"), (("P1", "P11"), "P12"), (("P2",), "P21"),
    ]  # fmt: skip
    for c in cases:
        assert c.target not in c.prefix
        later = events[events.timestamp >= c.timestamp]
        assert not set(c.prefix) & set(later[later.event_type == "view"].product_id)


def _meta(version: int = 1) -> ModelMeta:
    return ModelMeta(
        model="session_gru", version=version, created_at=T0,
        data=TrainingData(train_end=T0, valid_end=T0 + timedelta(days=10), n_events=3),
        metrics={"mrr_at_10": 0.5}, params={},
    )  # fmt: skip


class _Unused:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError("must not be used")


def _deps() -> ModelDeps:
    return ModelDeps(config={}, products=CATALOG, users=[],
                     feature_store=cast(FeatureStore, _Unused()))  # fmt: skip


def test_artifact_round_trip_loader_and_part_d_model_set(tmp_path: Path) -> None:
    v = vocab()
    net = model(v)
    target = tmp_path / "models" / "session_gru" / "v1"
    save_artifacts(target, v, net, 20, _meta())
    assert not (target.parent / CURRENT_FILE).exists()
    loaded = loader_module.load(target, _meta(), _deps())
    direct = GRUSessionEncoder(v, net, CATALOG, 20)
    assert np.array_equal(loaded.encode(["P1", "P11"]), direct.encode(["P1", "P11"]))
    assert loaded.interest(["P1"]) == direct.interest(["P1"])
    v2, net2, max_len = load_artifacts(target, _meta())
    assert max_len == 20 and v2.to_state() == v.to_state()
    # D's ModelSet on a temporary copy with CURRENT (the real models/ dir is untouched)
    (target.parent / CURRENT_FILE).write_text("v1\n", encoding="utf-8")
    fallbacks = Fallbacks(session_encoder=cast(Any, _Unused()), generator=cast(Any, _Unused()),
                          ranker=cast(Any, _Unused()))  # fmt: skip
    models = ModelSet(tmp_path / "models", _deps(), fallbacks)
    assert models.versions()["session_gru"] == 1
    assert np.array_equal(
        models.session_encoder.encode(["P1", "P11"]), direct.encode(["P1", "P11"])
    )
    (target / "tensors.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        loader_module.load(target, _meta(), _deps())


def test_gru_reacts_to_a_change_in_short_term_preference() -> None:
    """Train briefly on 'next view stays in the last cell'; the interest must follow a switch."""
    v = vocab()
    net = model(v, seed=42)
    enc = ClickEncoder(v, CATALOG)
    a_ids, b_ids = [f"P{i}" for i in range(1, 6)], [f"P{10 + i}" for i in range(1, 6)]
    rng = np.random.default_rng(42)
    rows, targets = [], []
    for _ in range(400):
        n_a, n_b = int(rng.integers(1, 5)), int(rng.integers(0, 4))
        seq = list(rng.choice(a_ids, n_a)) + list(rng.choice(b_ids, n_b))
        rows.append(enc.encode(seq, 20))
        targets.append(v.state.targets.index(B if n_b else A))
    x, lengths = pad_batch(rows)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(
            net(torch.from_numpy(x), torch.from_numpy(lengths)).logits, torch.tensor(targets)
        )
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    session = GRUSessionEncoder(v, net, CATALOG, 20)
    assert session.interest(["P1", "P2", "P3"]) == A
    assert session.interest(["P1", "P2", "P3", "P11", "P12"]) == B
    probs_a = session.next_cell_probabilities(["P1", "P2", "P3"])
    probs_ab = session.next_cell_probabilities(["P1", "P2", "P3", "P11", "P12"])
    assert probs_a is not None and probs_ab is not None
    b = v.state.targets.index(B)
    assert probs_ab[b] > probs_a[b] + 0.5

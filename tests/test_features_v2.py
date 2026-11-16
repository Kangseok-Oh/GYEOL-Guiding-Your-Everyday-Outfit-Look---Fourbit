"""Two-Tower v2 encoding, examples and settings (torch-free and faiss-free)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.common.config import get_config
from src.common.seed import get_seed
from src.contracts.schemas import Product, User
from src.recommendation.candidate import features_v2 as fv
from src.recommendation.candidate.settings import FaissSettings, TrainSettings

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUT = T0 + timedelta(days=10)
H = timedelta(hours=1)


def _p(i: int, l1: str, l3: str, color: str, price: int, days: float, l2: str = "x") -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko="n",
        name_en="n",
        desc_ko="d",
        category_l1=l1,
        category_l2=l2,
        category_l3=l3,
        color=color,
        price=price,
        image_path="i.jpg",
        registered_at=T0 + timedelta(days=days),
    )


PRODUCTS = [
    _p(1, "여성복", "티셔츠", "검정", 1000, 0),
    _p(2, "남성복", "티셔츠", "검정", 3000, 0),
    _p(3, "a b", "c", "흰색", 5000, 0),
    _p(4, "a", "b c", "흰색", 9000, 0),
    _p(5, "여성복", "모자", "빨강", 7000, 2),
    _p(6, "여성복", "모자", "보라", 2000, 11),
]
USERS = [
    User(user_id="U1", age_group="20s", gender="F", signup_at=T0, persona="trendsetter"),
    User(user_id="U2", age_group="30s", gender="M", signup_at=T0, persona="pragmatist"),
    User(user_id="U3", age_group="50s+", gender="M", signup_at=CUT + H, persona="pragmatist"),
]


@pytest.fixture
def vocab() -> fv.VocabV2:
    return fv.VocabV2.build(PRODUCTS, USERS, CUT, price_buckets=3)


def test_vocab_deterministic_collision_safe_and_round_trips(vocab: fv.VocabV2) -> None:
    assert fv.VocabV2.build(list(reversed(PRODUCTS)), list(reversed(USERS)), CUT, 3) == vocab
    assert ("a b", "c") in vocab.cells and ("a", "b c") in vocab.cells
    assert "보라" not in vocab.colors  # P6 registered after the cutoff
    assert "50s+" not in vocab.age_groups  # U3 signed up after the cutoff
    assert fv.VocabV2.from_json(vocab.to_json()) == vocab
    assert vocab.item_sizes == (5, 2, 6, 4, 4) and vocab.profile_sizes == (3, 3)


def test_price_bucket_and_normalization(vocab: fv.VocabV2) -> None:
    assert len(vocab.price_edges) == 2
    for i, edge in enumerate(vocab.price_edges):
        assert vocab.price_bucket(edge) == i + 2  # edge -> upper bucket
    assert vocab.price_bucket(-1) == vocab.price_bucket(float("nan")) == fv.UNKNOWN
    logs = np.log1p([1000, 3000, 5000, 9000, 7000])
    assert vocab.z_price(1000) == pytest.approx((np.log1p(1000) - logs.mean()) / logs.std())


def test_profile_and_unknowns(vocab: fv.VocabV2) -> None:
    assert vocab.encode_profile(None) == (fv.UNKNOWN, fv.UNKNOWN)
    assert vocab.encode_profile(USERS[2])[0] == fv.UNKNOWN  # unseen age group
    fields, _ = vocab.encode_item(PRODUCTS[5])
    assert fields[3] == fv.UNKNOWN and fields[0] != fv.UNKNOWN  # unseen color, known l1


def test_item_table_eligibility_and_history(vocab: fv.VocabV2) -> None:
    table = fv.ItemTable(vocab, PRODUCTS)
    assert table.ids == ["P1", "P2", "P3", "P4", "P5"]  # P6 after cutoff
    fields, z = table.encode_history(["P6", "P999", "P1"])
    assert fields.shape == (2, 5) and z.shape == (2,)  # P999 off-catalog dropped
    padded, zz, mask = fv.pad_histories(
        [table.encode_history(["P1"] * 25), (fields[:0], z[:0])], 20
    )
    assert padded.shape == (2, 20, 5) and mask[0].all() and not mask[1].any()


def _events(rows: list[tuple[int, str, str, str, datetime, int | None]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "event_id": f"E{i}",
                "user_id": u,
                "session_id": s,
                "event_type": t,
                "product_id": None if p is None else f"P{p}",
                "query": "q" if t == "search" else None,
                "position": 1.0 if t == "impression" else float("nan"),
                "timestamp": ts,
            }
            for i, u, s, t, ts, p in rows
        ]
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _samples(rows: list[tuple[str, int, int, datetime]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {"user_id": u, "product_id": f"P{p}", "label": lab, "timestamp": ts}
            for u, p, lab, ts in rows
        ]
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def test_sampled_examples_share_one_cutoff(vocab: fv.VocabV2) -> None:
    table = fv.ItemTable(vocab, PRODUCTS)
    reg5 = T0 + timedelta(days=2)
    start = reg5 - timedelta(minutes=30)
    events = _events(
        [
            (1, "U1", "S1", "view", T0 + H, 2),
            (2, "U1", "S2", "view", start, 1),  # session start, before P5 exists
            (3, "U1", "S2", "purchase", reg5 + H, 1),
        ]
    )
    buy = reg5 + H
    samples = _samples([("U1", 1, 1, buy), ("U1", 5, 0, buy), ("U1", 3, 0, buy), ("U1", 4, 0, buy)])
    examples, stats = fv.build_sampled_examples(
        events, samples, table, {u.user_id: u for u in USERS}, history_limit=20
    )
    (example,) = examples
    assert example.eligibility_time == example.query_time == start
    assert example.history == ("P2",)  # in-session view of P1 is not history
    assert example.candidates[0] == table.position["P1"]
    assert table.position["P5"] not in example.candidates  # registered after the cutoff
    assert stats["negatives_dropped"] == 1 and stats["negatives_kept"] == 2
    assert example.profile == vocab.encode_profile(USERS[0])


def test_sampled_examples_reject_leakage(vocab: fv.VocabV2) -> None:
    table = fv.ItemTable(vocab, PRODUCTS)
    late = _events([(1, "U1", "S1", "purchase", CUT, 1)])
    with pytest.raises(ValueError, match="leakage"):
        fv.build_sampled_examples(late, _samples([("U1", 1, 1, CUT)]), table, {}, history_limit=20)


def test_settings_from_config() -> None:
    config = get_config()
    config["two_tower"] = {
        "embedding_dim": 16,
        "price_buckets": 5,
        "history_limit": 20,
        "train": {
            "learning_rate": 0.01,
            "weight_decay": 1e-5,
            "batch_size": 1024,
            "max_epochs": 50,
            "patience": 2,
            "threads": 2,
        },
        "faiss": {
            "index_type": "hnsw",
            "hnsw_m": 32,
            "hnsw_ef_construction": 200,
            "hnsw_ef_search": 512,
            "search_k": 600,
        },
    }
    s = TrainSettings.from_config(config)
    assert (
        s.seed == get_seed()
        and s.negative_ratio == config["data"]["negative_sampling"]["two_tower_ratio"]
    )
    assert FaissSettings.from_config(config).search_k >= config["recommendation"]["candidate_n"]
    config["two_tower"]["faiss"]["search_k"] = 10
    with pytest.raises(ValueError):
        FaissSettings.from_config(config)


def test_uniform_negative_sampler_rules(vocab: fv.VocabV2) -> None:
    table = fv.ItemTable(vocab, PRODUCTS)
    early = T0 + timedelta(days=1)  # only P1-P4 registered; P5 arrives on day 2
    example = fv.SampledExample(
        user_id="U1",
        session_id="S1",
        query_time=early,
        eligibility_time=early,
        candidates=(table.position["P1"], table.position["P2"]),
        history=(),
        profile=(0, 0),
    )
    purchases = _events([(1, "U1", "S0", "purchase", T0 + H, 2)])  # bought P2 before cutoff
    sampler = fv.UniformNegativeSampler(table, [example], purchases)
    a = sampler.sample(seed=1, ratio=2)
    assert a.shape == (1, 2) and len(set(a[0])) == 2
    assert {table.ids[i] for i in a[0]} == {
        "P3",
        "P4",
    }  # not P1 (positive), P2 (bought), P5 (later)
    assert np.array_equal(a, sampler.sample(seed=1, ratio=2))
    with pytest.raises(ValueError, match="Too few"):
        sampler.sample(seed=1, ratio=3)
    wide = fv.SampledExample(
        user_id="U9",
        session_id="S2",
        query_time=CUT,
        eligibility_time=CUT,
        candidates=(table.position["P1"],),
        history=(),
        profile=(0, 0),
    )
    many = fv.UniformNegativeSampler(table, [wide], purchases.iloc[0:0])
    draws = {tuple(sorted(many.sample(seed=s, ratio=2)[0])) for s in range(30)}
    assert len(draws) > 1 and all(table.position["P1"] not in d for d in draws)


def test_training_mode_settings_validated() -> None:
    config = get_config()
    config["two_tower"] = {
        "embedding_dim": 16,
        "price_buckets": 5,
        "history_limit": 20,
        "train": {
            "learning_rate": 0.01,
            "weight_decay": 1e-5,
            "batch_size": 1024,
            "max_epochs": 50,
            "patience": 2,
            "threads": 2,
        },
        "faiss": {
            "index_type": "hnsw",
            "hnsw_m": 32,
            "hnsw_ef_construction": 200,
            "hnsw_ef_search": 512,
            "search_k": 600,
        },
    }
    default = TrainSettings.from_config(config)
    assert (default.negative_sampling, default.objective) == ("fixed", "sampled_softmax")
    config["two_tower"]["train"].update(negative_sampling="resample", objective="exact_softmax")
    chosen = TrainSettings.from_config(config)
    assert (chosen.negative_sampling, chosen.objective) == ("resample", "exact_softmax")
    for key, bad in (("negative_sampling", "hard"), ("objective", "bpr")):
        config["two_tower"]["train"][key] = bad
        with pytest.raises(ValueError):
            TrainSettings.from_config(config)
        config["two_tower"]["train"][key] = (
            "resample" if key == "negative_sampling" else "exact_softmax"
        )

"""Feature-aware Two-Tower: encoding, model, exact grouped softmax, generator (Step 3)."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import torch

from src.common.seed import set_seed
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Event, Product
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import features as ft
from src.recommendation.candidate.category import CatalogIndex
from src.recommendation.candidate.feature_model import (
    FeatureCandidateGenerator,
    FeatureTwoTowerModel,
    grouped_softmax_loss,
    parameter_count,
)

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUT = T0 + timedelta(days=10)
H = timedelta(hours=1)
S = SessionState()

# (id, l1, l3, price, registered offset days)
SPEC = [
    (1, "여성복", "티셔츠", 1000, 0),
    (2, "여성복", "티셔츠", 1000, 0),  # same group
    (3, "여성복", "티셔츠", 9000, 0),
    (4, "남성복", "티셔츠", 1000, 0),  # same l3, other l1
    (5, "a b", "c", 3000, 0),
    (6, "a", "b c", 5000, 0),  # joined-string collision
    (7, "여성복", "모자", 7000, 2),
    (8, "여성복", "모자", 2000, 10),  # registered AT cutoff
    (9, "여성복", "신규", 4000, 11),
    (10, "남성복", "모자", 6000, 12),  # after cutoff
]


def _product(i: int, l1: str, l3: str, price: int, days: int) -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko="n",
        name_en="n",
        desc_ko="d",
        category_l1=l1,
        category_l2="x",
        category_l3=l3,
        color="c",
        price=price,
        image_path="i.jpg",
        registered_at=T0 + timedelta(days=days),
    )


PRODUCTS = [_product(*s) for s in SPEC]


@pytest.fixture
def vocab() -> ft.FeatureVocab:
    return ft.FeatureVocab.build(PRODUCTS, CUT)


@pytest.fixture
def groups(vocab: ft.FeatureVocab) -> ft.ItemGroups:
    return ft.ItemGroups(vocab, PRODUCTS)


def _model(groups: ft.ItemGroups, seed: int = 42, dim: int = 4) -> FeatureTwoTowerModel:
    set_seed(seed)
    return FeatureTwoTowerModel(groups.vocab.sizes, dim)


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


def _store(user: str, pids: list[int]) -> InMemoryFeatureStore:
    store = InMemoryFeatureStore(HistoryFeatureUpdater())
    store.ingest(
        [
            Event(
                event_id=f"E{i}",
                user_id=user,
                session_id="S1",
                event_type="view",
                product_id=f"P{p}",
                timestamp=T0 + i * H,
            )
            for i, p in enumerate(pids)
        ]
    )
    return store


# 1. collisions and deterministic vocabulary -------------------------------------------


def test_vocab_deterministic_and_collision_safe(vocab: ft.FeatureVocab) -> None:
    again = ft.FeatureVocab.build(list(reversed(PRODUCTS)), CUT)
    assert again == vocab
    assert ("a b", "c") in vocab.cells and ("a", "b c") in vocab.cells
    assert ("여성복", "티셔츠") in vocab.cells and ("남성복", "티셔츠") in vocab.cells
    assert ("여성복", "신규") not in vocab.cells  # registered after cutoff
    triples = {p.product_id: vocab.encode(p) for p in PRODUCTS}
    assert triples["P5"][1] != triples["P6"][1] and triples["P1"][1] != triples["P4"][1]
    assert triples["P9"][0] != ft.UNKNOWN and triples["P9"][1] == ft.UNKNOWN  # unseen cell
    assert vocab.sizes == (len(vocab.l1) + 1, len(vocab.cells) + 1, ft.PRICE_BUCKETS + 1)


# 2. price buckets ---------------------------------------------------------------------


def test_price_bucket_boundaries(vocab: ft.FeatureVocab) -> None:
    edges = vocab.price_edges
    assert len(edges) == ft.PRICE_BUCKETS - 1 and list(edges) == sorted(edges)
    assert vocab.price_bucket(0) == 1
    assert vocab.price_bucket(10**9) == ft.PRICE_BUCKETS
    for i, edge in enumerate(edges):
        assert vocab.price_bucket(edge) == i + 2  # an edge belongs to the upper bucket
        assert vocab.price_bucket(edge - 1e-6) == i + 1
    assert vocab.price_bucket(float("nan")) == ft.UNKNOWN
    assert vocab.price_bucket(-1) == ft.UNKNOWN


# 3. empty and short histories ----------------------------------------------------------


def test_history_tensor_padding_and_truncation() -> None:
    long = [(1, 1, i % 5 + 1) for i in range(25)]
    batch, mask = ft.history_tensor([[], [(1, 2, 3)], long])
    assert batch.shape == (3, 20, 3) and mask.dtype == torch.bool
    assert not mask[0].any() and mask[1].sum() == 1 and mask[2].all()
    assert batch[2, -1].tolist() == list(long[-1]) and batch[2, 0].tolist() == list(long[5])


def test_empty_history_user_vector_is_defined(groups: ft.ItemGroups) -> None:
    model = _model(groups)
    batch, mask = ft.history_tensor([[], [(1, 2, 3)]])
    users = model.user_vectors(batch, mask)
    assert torch.isfinite(users).all()
    assert torch.equal(users[0], model.user_proj.bias)  # h = 0 -> u = c


# 4. unknown users and products ---------------------------------------------------------


def test_unknown_users_and_products(groups: ft.ItemGroups) -> None:
    model = _model(groups)
    catalog = CatalogIndex(PRODUCTS, CUT)
    gen = FeatureCandidateGenerator(model, groups, catalog, _store("U1", [1]))
    assert gen.generate("U404", 5, S) == []  # unknown user: empty history
    assert groups.encode_history(["P999"]) == []  # product absent from catalog: no evidence
    assert gen.group_scores(["P999"]) is None
    # A catalog product with an attribute unseen at the cutoff is still scoreable.
    vec, bias = model.item_vectors(torch.tensor([groups.product_triple["P9"]]))
    assert torch.isfinite(vec).all() and torch.isfinite(bias).all()
    known_only = model.item_emb[0](torch.tensor([groups.product_triple["P9"][0]]))
    known_only = known_only + model.item_emb[2](torch.tensor([groups.product_triple["P9"][2]]))
    assert torch.allclose(vec, known_only)  # UNKNOWN cell contributes exactly zero


# 5. identical features -> identical scores --------------------------------------------


def test_same_group_items_score_identically(groups: ft.ItemGroups) -> None:
    assert groups.product_triple["P1"] == groups.product_triple["P2"]
    gen = FeatureCandidateGenerator(
        _model(groups), groups, CatalogIndex(PRODUCTS, CUT), _store("U1", [3, 4])
    )
    scores = {c.product_id: c.score for c in gen.generate("U1", 100, S)}
    assert scores["P1"] == scores["P2"]
    assert len(groups) < len(groups.ids)  # scored once per group, not per product


# 6. no future-event leakage -------------------------------------------------------------


def test_build_examples_history_is_strictly_before_session_start(groups: ft.ItemGroups) -> None:
    rows = [
        _ev(1, "U1", "S1", "view", T0 + H, 4),
        _ev(2, "U1", "S2", "view", T0 + 5 * H, 1),  # same session as the purchase
        _ev(3, "U1", "S2", "purchase", T0 + 6 * H, 1),
        _ev(4, "U1", "S3", "view", T0 + 9 * H, 5),  # after the purchase
        _ev(5, "U1", "S3", "purchase", T0 + 10 * H, 5),
    ]
    examples, stats = ft.build_examples(_frame(rows), groups)
    assert stats["purchases"] == stats["examples"] == 2 and stats["examples_empty_history"] == 0
    first, second = examples
    assert first.history == (groups.product_triple["P4"],)  # not the in-session view of P1
    assert second.history == (groups.product_triple["P4"], groups.product_triple["P1"])
    # Later events never change an earlier example.
    only_first, _ = ft.build_examples(_frame(rows[:3]), groups)
    assert only_first[0] == first


def test_build_examples_rejects_events_at_cutoff(groups: ft.ItemGroups) -> None:
    with pytest.raises(ValueError, match="leakage"):
        ft.build_examples(_frame([_ev(1, "U1", "S1", "purchase", CUT, 1)]), groups)


# 7. registration cutoff ---------------------------------------------------------------


def test_registration_cutoff(groups: ft.ItemGroups) -> None:
    assert "P8" in groups.ids and "P9" not in groups.ids and "P10" not in groups.ids
    g7 = groups.group_index[groups.product_triple["P7"]]
    assert groups.counts_at(T0 + H)[g7] == 0 and groups.counts_at(T0 + timedelta(days=2))[g7] == 1
    assert int(groups.counts_at(CUT).sum()) == len(groups.ids)
    with pytest.raises(ValueError):
        groups.counts_at(CUT + H)
    rows = [_ev(1, "U1", "S1", "purchase", T0 + H, 7)]  # P7 registered on day 2
    examples, stats = ft.build_examples(_frame(rows), groups)
    assert examples == [] and stats["target_registered_after_query_time"] == 1
    gen = FeatureCandidateGenerator(
        _model(groups), groups, CatalogIndex(PRODUCTS, CUT), _store("U1", [1])
    )
    returned = {c.product_id for c in gen.generate("U1", 100, S)}
    assert returned == set(groups.ids) and "P9" not in returned


# 8. exact grouped softmax, gradients, updates -----------------------------------------


def test_grouped_softmax_equals_item_level_softmax() -> None:
    logits = torch.tensor([[0.5, -1.0, 2.0], [0.0, 0.3, -0.2]], dtype=torch.float64)
    counts = torch.tensor([[2, 1, 0], [1, 3, 2]])
    target = torch.tensor([0, 1])
    grouped = grouped_softmax_loss(logits, target, counts)
    expected = []
    for b in range(2):  # expand every group into its items and use a plain softmax
        items = torch.cat([logits[b, g].repeat(int(counts[b, g])) for g in range(3)])
        first = int(counts[b, : target[b]].sum())
        expected.append(-torch.log_softmax(items, 0)[first])
    assert torch.allclose(grouped, torch.stack(expected).mean())
    with pytest.raises(ValueError, match="no eligible"):
        grouped_softmax_loss(logits, torch.tensor([2, 0]), counts)


def test_finite_gradients_and_updates(groups: ft.ItemGroups) -> None:
    model = _model(groups)
    features = groups.features()
    batch, mask = ft.history_tensor([[groups.product_triple["P1"]], []])
    counts = torch.tensor(groups.counts_at(CUT)).repeat(2, 1)
    target = torch.tensor([groups.group_index[groups.product_triple["P3"]]] * 2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loss = grouped_softmax_loss(model.group_logits(batch, mask, features), target, counts)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for table in [*model.item_emb, *model.item_bias, *model.hist_emb]:
        assert torch.count_nonzero(table.weight.grad[0]) == 0  # UNKNOWN row: no gradient
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    after = model.state_dict()
    assert not torch.equal(after["user_proj.weight"], before["user_proj.weight"])
    assert not torch.equal(after["item_emb.1.weight"], before["item_emb.1.weight"])
    assert torch.equal(after["item_emb.1.weight"][0], before["item_emb.1.weight"][0])


# 9. deterministic CPU output -----------------------------------------------------------


def test_deterministic_cpu_output(groups: ft.ItemGroups) -> None:
    a, b = _model(groups), _model(groups)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert ka == kb and torch.equal(va, vb)
    catalog, store = CatalogIndex(PRODUCTS, CUT), _store("U1", [3, 5])
    out_a = FeatureCandidateGenerator(a, groups, catalog, store).generate("U1", 9, S)
    out_b = FeatureCandidateGenerator(b, groups, catalog, store).generate("U1", 9, S)
    assert (
        out_a == out_b == FeatureCandidateGenerator(a, groups, catalog, store).generate("U1", 9, S)
    )
    assert parameter_count(a) == sum(p.numel() for p in a.parameters())


# 10. backward compatibility --------------------------------------------------------------


def test_id_only_model_untouched() -> None:
    from src.recommendation.candidate.model import TwoTowerModel

    model = TwoTowerModel(2, 3, 4)
    assert set(model.state_dict()) == {"user_embedding.weight", "item_embedding.weight"}


def test_generator_rejects_mismatched_catalog(groups: ft.ItemGroups) -> None:
    with pytest.raises(ValueError, match="cutoffs"):
        FeatureCandidateGenerator(
            _model(groups), groups, CatalogIndex(PRODUCTS, CUT + H), _store("U1", [1])
        )


# Step 4 pre-training check: ONE recommendation cutoff per example ----------------------


def test_product_registered_mid_session_is_never_eligible(groups: ft.ItemGroups) -> None:
    """P7 is registered on day 2, between this session's start and the purchase."""
    reg7 = T0 + timedelta(days=2)
    start = reg7 - timedelta(minutes=30)
    rows = [
        _ev(1, "U1", "S1", "view", start, 1),  # session S1 starts before P7 exists
        _ev(2, "U1", "S1", "purchase", reg7 + timedelta(minutes=30), 7),  # buys P7 later
        _ev(3, "U2", "S2", "view", start, 1),  # another session, same cutoff
        _ev(4, "U2", "S2", "purchase", reg7 + timedelta(minutes=30), 1),
    ]
    examples, stats = ft.build_examples(_frame(rows), groups)
    assert stats["target_registered_after_query_time"] == 1  # P7 is not a target
    assert [e.target for e in examples] == ["P1"]
    (example,) = examples
    assert example.query_time == example.eligibility_time == start.astimezone(KST)
    g7 = groups.group_index[groups.product_triple["P7"]]
    denominators = groups.example_counts(examples)
    assert int(denominators[0, g7]) == 0  # P7 is absent from the earlier query's softmax
    assert int(denominators[0].sum()) == sum(
        1 for pid in groups.ids if groups.product_registered[pid] <= start
    )


def test_valid_window_examples(groups: ft.ItemGroups) -> None:
    late = CUT + timedelta(days=1)
    rows = [
        _ev(1, "U1", "S1", "view", T0 + H, 4),  # TRAIN-period history
        _ev(9, "U2", "S9", "purchase", T0 + 2 * H, 1),  # TRAIN purchase: not a window session
        _ev(2, "U1", "S1", "view", CUT - H, 1),  # session begun before the window ...
        _ev(3, "U1", "S1", "purchase", CUT + H, 1),  # ... its purchase is excluded
        _ev(4, "U1", "S2", "view", CUT + 2 * H, 3),  # observed VALID-period view
        _ev(5, "U1", "S3", "view", late, 5),
        _ev(6, "U1", "S3", "purchase", late + H, 9),  # P9 registered after the vocab cutoff
        _ev(7, "U1", "S4", "view", late + 3 * H, 6),
        _ev(8, "U1", "S4", "purchase", late + 4 * H, 4),
    ]
    examples, stats = ft.build_examples(_frame(rows), groups, window=(CUT, CUT + timedelta(days=3)))
    assert stats["sessions_started_before_window"] == 1  # S1 only, never TRAIN sessions
    assert stats["purchases_in_window"] == 3 and stats["purchases"] == 2
    assert stats["target_outside_model_catalog"] == 1  # eligible by date, not in the model
    (example,) = examples
    assert example.target == "P4" and example.eligibility_time == CUT  # frozen model catalog
    assert example.history[-1] == groups.product_triple["P5"]  # VALID view strictly before
    assert groups.product_triple["P6"] not in example.history  # the session's own view
    with pytest.raises(ValueError, match="window end"):
        ft.build_examples(_frame(rows), groups, window=(CUT, late))

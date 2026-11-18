"""Two-Tower v2 FAISS retrieval, artifact and loader (faiss process; never imports torch)."""

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src.contracts.model_registry import CURRENT_FILE, ModelDeps, ModelMeta, TrainingData
from src.contracts.recommendation import SessionState
from src.contracts.schemas import Event, Product, User
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.artifacts_v2 import write_v2
from src.recommendation.candidate.features_v2 import ItemTable, VocabV2
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.candidate.settings import FaissSettings
from src.recommendation.candidate.tower_np import WEIGHT_NAMES, TowerWeights

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUT = T0 + timedelta(days=10)
S = SessionState()
FS = FaissSettings(
    index_type="hnsw",
    hnsw_m=8,
    hnsw_ef_construction=40,
    hnsw_ef_search=64,
    search_k=40,
    candidate_n=10,
)
L1, L3, COLORS = (
    ["여성복", "남성복", "아동복"],
    ["티셔츠", "모자", "바지", "니트"],
    ["검정", "흰색", "빨강"],
)


def _products() -> list[Product]:
    out = []
    for i in range(60):
        out.append(
            Product(
                product_id=f"P{i:03d}",
                name_ko="n",
                name_en="n",
                desc_ko="d",
                category_l1=L1[i % 3],
                category_l2="x",
                category_l3=L3[i % 4],
                color=COLORS[i % 3],
                price=1000 + 500 * i,
                image_path="i.jpg",
                registered_at=T0 + timedelta(days=12 if i >= 55 else i % 5),
            )
        )
    return out


USERS = [User(user_id="U1", age_group="20s", gender="F", signup_at=T0, persona="trendsetter")]


def _tower(vocab: VocabV2, dim: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    w: dict[str, np.ndarray] = {}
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


def _store(views: list[str]) -> InMemoryFeatureStore:
    store = InMemoryFeatureStore(HistoryFeatureUpdater())
    store.ingest(
        [
            Event(
                event_id=f"E{i}",
                user_id="U1",
                session_id="S1",
                event_type="view",
                product_id=p,
                timestamp=T0 + timedelta(hours=i),
            )
            for i, p in enumerate(views)
        ]
    )
    return store


@pytest.fixture
def parts() -> tuple[VocabV2, ItemTable, TowerWeights, np.ndarray, dict[str, np.ndarray]]:
    products = _products()
    vocab = VocabV2.build(products, USERS, CUT, price_buckets=3)
    table = ItemTable(vocab, products)
    weights = _tower(vocab)
    tower = TowerWeights(weights)
    return vocab, table, tower, tower.faiss_vectors(table.fields, table.z), weights


def test_flat_equals_brute_force_and_hnsw_is_deterministic(parts: Any) -> None:
    _, table, tower, vectors, _ = parts
    q = tower.faiss_query(*table.encode_history(["P001", "P007"]), (1, 1))
    rows, scores = faiss_v2.search(faiss_v2.build_index(vectors, "flat", FS), q, 10)
    brute = vectors @ q[0]
    assert np.allclose(scores, np.sort(brute)[::-1][:10], atol=1e-5)
    assert set(rows) == set(np.argsort(-brute)[:10])
    h1 = faiss_v2.search(faiss_v2.build_index(vectors, "hnsw", FS), q, 20)
    h2 = faiss_v2.search(faiss_v2.build_index(vectors, "hnsw", FS), q, 20)
    assert np.array_equal(h1[0], h2[0])
    assert faiss_v2.index_kind(faiss_v2.build_index(vectors, "hnsw", FS)) == "hnsw"


def test_generator_rules(parts: Any) -> None:
    vocab, table, tower, vectors, _ = parts
    index = faiss_v2.build_index(vectors, "hnsw", FS)
    gen = FaissCandidateGenerator(
        tower,
        table,
        vectors,
        index,
        _store(["P001", "P058"]),
        {u.user_id: u for u in USERS},
        history_limit=20,
        search_k=40,
    )
    out = gen.generate("U1", 10, S)
    assert len(out) == 10 and out == gen.generate("U1", 10, S)
    assert all(c.product_id in table.position for c in out)  # never P055+ (after cutoff)
    keys = [(-c.score, c.product_id) for c in out]
    assert keys == sorted(keys)
    assert gen.generate("U404", 10, S) == []  # no history
    assert gen.data_cutoff == vocab.cutoff


class _Partial:
    """Duck-typed index returning fewer rows than requested (FAISS -1 padding)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.d, self.ntotal = inner, inner.d, inner.ntotal

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, rows = self.inner.search(q, k)
        rows[:, 3:] = -1
        return scores, rows


def test_exact_fallback_when_faiss_returns_too_few(parts: Any) -> None:
    _, table, tower, vectors, _ = parts
    flat = faiss_v2.build_index(vectors, "flat", FS)
    store = _store(["P002"])
    exact = FaissCandidateGenerator(
        tower, table, vectors, flat, store, {}, history_limit=20, search_k=40
    )
    partial = FaissCandidateGenerator(
        tower,
        table,
        vectors,
        _Partial(flat),
        store,
        {},  # type: ignore[arg-type]
        history_limit=20,
        search_k=40,
    )
    assert partial.generate("U1", 10, S) == exact.generate("U1", 10, S)
    assert partial.exact_fallbacks == 1


def _meta(version: int = 1) -> ModelMeta:
    return ModelMeta(
        model="two_tower",
        version=version,
        created_at=datetime(2026, 11, 16, tzinfo=UTC),
        data=TrainingData(train_end=CUT, valid_end=CUT + timedelta(days=5), n_events=10),
        metrics={"x": 1.0},
        params={},
    )


def _write(root: Path, parts: Any) -> tuple[Path, ModelMeta]:
    vocab, table, _, vectors, weights = parts
    version_dir = root / "two_tower" / "v1"
    meta = _meta()
    write_v2(
        version_dir,
        meta,
        vocab,
        weights,
        table,
        vectors,
        faiss_v2.build_index(vectors, "hnsw", FS),
        FS,
        20,
        {"test": True},
    )
    return version_dir, meta


def _deps(products: list[Product], store: InMemoryFeatureStore) -> ModelDeps:
    return ModelDeps(config={}, products=products, users=USERS, feature_store=store)


def test_artifact_round_trip_and_validation(tmp_path: Path, parts: Any) -> None:
    version_dir, meta = _write(tmp_path, parts)
    assert not (version_dir.parent / CURRENT_FILE).exists()
    store = _store(["P001", "P010"])
    gen = load(version_dir, meta, _deps(_products(), store))
    _, table, tower, vectors, _ = parts
    direct = FaissCandidateGenerator(
        tower,
        table,
        vectors,
        faiss_v2.read_index(version_dir / "index.faiss"),
        store,
        {u.user_id: u for u in USERS},
        history_limit=20,
        search_k=40,
    )
    faiss_v2.configure(direct.index, FS)
    assert gen.generate("U1", 10, S) == direct.generate("U1", 10, S)
    with pytest.raises(ValueError, match="meta"):
        load(
            version_dir,
            _meta().model_copy(update={"metrics": {"x": 2.0}}),
            _deps(_products(), store),
        )
    drift = [
        p.model_copy(update={"color": "보라"}) if p.product_id == "P001" else p for p in _products()
    ]
    with pytest.raises(ValueError, match="drift"):
        load(version_dir, meta, _deps(drift, store))
    with pytest.raises(FileExistsError):
        _write(tmp_path, parts)  # versions are immutable
    (version_dir / "item_ids.json").write_text(json.dumps(["P000"]))
    with pytest.raises(ValueError, match="Checksum"):
        load(version_dir, meta, _deps(_products(), store))


def test_real_part_d_modelset_loads_v2(tmp_path: Path, parts: Any) -> None:
    from src.serving.catalog import Catalog, sample_products
    from src.serving.models import Fallbacks, ModelSet
    from src.serving.stubs import StubRanker, StubSessionEncoder

    version_dir, meta = _write(tmp_path / "models", parts)
    (version_dir.parent / CURRENT_FILE).write_text("v1\n")  # temporary test directory only
    store = _store(["P003"])

    class _Empty:
        def generate(self, user_id: str, n: int, session: SessionState) -> list[Any]:
            return []

    catalog = Catalog(sample_products(5))
    fallbacks = Fallbacks(StubSessionEncoder(catalog), _Empty(), StubRanker())
    models = ModelSet(
        tmp_path / "models",
        _deps(_products(), store),
        fallbacks,
        loaders={"two_tower": load, "session_gru": None, "deepfm": None},
    )
    assert models.versions()["two_tower"] == 1
    assert models.generator.generate("U1", 10, S) == load(
        version_dir, meta, _deps(_products(), store)
    ).generate("U1", 10, S)


def test_serving_modules_never_import_torch() -> None:
    code = (
        "import sys; import src.recommendation.candidate.artifacts_v2, "
        "src.recommendation.candidate.retrieval_v2, src.recommendation.candidate.loader, "
        "src.recommendation.candidate.build_v2, src.recommendation.candidate.package_v2; "
        "print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"

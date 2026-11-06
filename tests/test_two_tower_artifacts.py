"""Artifact round trips and real Part D integration, using fixed toy weights."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.contracts.features import OnlineUserFeatures
from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    ModelDeps,
    ModelMeta,
    TrainingData,
    TwoTowerLoader,
)
from src.contracts.recommendation import Candidate, SessionState
from src.contracts.schemas import Event
from src.recommendation.candidate.artifacts import ARTIFACT_FILE, TENSORS_FILE, save_artifacts
from src.recommendation.candidate.loader import load
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.retrieval import InMemoryCandidateGenerator
from src.serving.catalog import Catalog, sample_products
from src.serving.models import Fallbacks, ModelSet, import_loader
from src.serving.stubs import StubCandidateGenerator, StubRanker, StubSessionEncoder

USERS = {"U42": 1, "U7": 0}
ITEMS = {"P000003": 0, "P000001": 2, "P000002": 1}
NOW = datetime(2026, 11, 1, tzinfo=UTC)


class UnusedFeatureStore:
    def get(self, user_id: str) -> OnlineUserFeatures:
        raise AssertionError("ID-only retrieval must not read live features")

    def ingest(self, events: list[Event]) -> None:
        raise AssertionError("Loading must not ingest events")


@pytest.fixture
def model() -> TwoTowerModel:
    model = TwoTowerModel(2, 3, 2)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[-1.0, 0.0], [1.0, 2.0]]))
        model.item_embedding.weight.copy_(torch.tensor([[-2.0, 0.0], [0.0, 2.0], [0.0, 2.0]]))
    return model


@pytest.fixture
def meta() -> ModelMeta:
    return ModelMeta(
        model="two_tower",
        version=1,
        created_at=NOW,
        data=TrainingData(train_end=NOW - timedelta(days=1), valid_end=NOW, n_events=0),
        metrics={},
        params={},
    )


@pytest.fixture
def deps() -> ModelDeps:
    return ModelDeps(
        config={}, products=sample_products(4), users=[], feature_store=UnusedFeatureStore()
    )


@pytest.fixture
def saved(tmp_path: Path, model: TwoTowerModel, meta: ModelMeta) -> Path:
    path = tmp_path / "models" / "two_tower" / "v1"
    save_artifacts(path, model, USERS, ITEMS, meta)
    return path


def rewrite_info(path: Path, **changes: object) -> None:
    info = json.loads((path / ARTIFACT_FILE).read_text(encoding="utf-8"))
    info.update(changes)
    (path / ARTIFACT_FILE).write_text(json.dumps(info), encoding="utf-8")


def rewrite_tensors(path: Path, **changes: Any) -> None:
    with np.load(path / TENSORS_FILE, allow_pickle=False) as arrays:
        values = {key: arrays[key].copy() for key in arrays.files}
    values.update(changes)
    np.savez(path / TENSORS_FILE, **values)
    rewrite_info(
        path, tensors_sha256=hashlib.sha256((path / TENSORS_FILE).read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_round_trip_exact_scores_ids_order_and_cpu(
    tmp_path: Path, model: TwoTowerModel, meta: ModelMeta, deps: ModelDeps, dtype: torch.dtype
) -> None:
    model = model.to(dtype=dtype)
    path = tmp_path / "two_tower" / "v1"
    before = InMemoryCandidateGenerator(model, USERS, ITEMS, deps.products)
    rng_before = torch.get_rng_state().clone()
    save_artifacts(path, model, USERS, ITEMS, meta)
    loader: TwoTowerLoader = load
    after = loader(path, meta, deps)

    assert isinstance(after, InMemoryCandidateGenerator)
    assert torch.equal(torch.get_rng_state(), rng_before)
    for user in USERS:
        for n in (0, 1, 2, 20):
            assert after.generate(user, n, SessionState()) == before.generate(
                user, n, SessionState()
            )
    assert [c.product_id for c in after.generate("U42", 3, SessionState())] == [
        "P000001",
        "P000002",
        "P000003",
    ]
    assert after.generate("U7", 1, SessionState()) == [Candidate(product_id="P000003", score=2)]
    assert after.generate("U999", 3, SessionState(recent_clicks=["P000001"])) == []
    assert model.training and all(p.grad is None for p in model.parameters())
    info = json.loads((path / ARTIFACT_FILE).read_text(encoding="utf-8"))
    assert info["user_id_to_index"] == USERS and info["product_id_to_index"] == ITEMS
    assert ModelMeta.model_validate_json((path / META_FILE).read_text()) == meta
    with np.load(path / TENSORS_FILE, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["item_vectors"], model.item_embedding.weight.detach())
    assert not (path.parent / CURRENT_FILE).exists()


@pytest.mark.parametrize("catalog_indices", [[], [3], [2, 0, 0, 3]])
def test_loaded_candidates_use_only_runtime_catalog(
    saved: Path, meta: ModelMeta, deps: ModelDeps, catalog_indices: list[int]
) -> None:
    catalog = [deps.products[i] for i in catalog_indices]
    generator = load(saved, meta, replace(deps, products=catalog))
    results = generator.generate("U42", 10, SessionState())
    ids = [candidate.product_id for candidate in results]
    assert set(ids) == {p.product_id for p in catalog}.intersection(ITEMS)
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("filename", [META_FILE, ARTIFACT_FILE, TENSORS_FILE])
def test_missing_files_fail(saved: Path, meta: ModelMeta, deps: ModelDeps, filename: str) -> None:
    (saved / filename).unlink()
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta, deps)


@pytest.mark.parametrize("filename", [META_FILE, ARTIFACT_FILE, TENSORS_FILE])
def test_corrupt_files_fail(saved: Path, meta: ModelMeta, deps: ModelDeps, filename: str) -> None:
    (saved / filename).write_bytes(b"corrupt\x00\xff")
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta, deps)


@pytest.mark.parametrize(
    "changes",
    [
        {"format_version": 2},
        {"num_users": 3},
        {"embedding_dim": 3},
        {"user_id_to_index": {"U42": 2}},
        {"product_id_to_index": {"P000001": -1}},
        {"product_id_to_index": {"P000001": True}},
        {"product_id_to_index": {"P000001": "1"}},
        {"product_id_to_index": {"bad": 0}},
        {"user_id_to_index": {"bad": 0}},
    ],
)
def test_incompatible_manifest_fails(
    saved: Path, meta: ModelMeta, deps: ModelDeps, changes: dict[str, object]
) -> None:
    rewrite_info(saved, **changes)
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta, deps)


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "stale", "object", "extra"])
def test_incompatible_tensors_fail(
    saved: Path, meta: ModelMeta, deps: ModelDeps, kind: str
) -> None:
    changes = {
        "shape": {"user_embedding": np.ones((2, 3), dtype=np.float32)},
        "dtype": {"user_embedding": np.ones((2, 2), dtype=np.int64)},
        "nan": {"user_embedding": np.full((2, 2), np.nan, dtype=np.float32)},
        "stale": {"item_vectors": np.zeros((3, 2), dtype=np.float32)},
        "object": {"item_vectors": np.array([object()], dtype=object)},
        "extra": {"unexpected": np.ones(1)},
    }
    rewrite_tensors(saved, **changes[kind])
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta, deps)


def test_invalid_archive_with_matching_checksum_fails(
    saved: Path, meta: ModelMeta, deps: ModelDeps
) -> None:
    (saved / TENSORS_FILE).write_bytes(b"not an npz archive")
    rewrite_info(
        saved, tensors_sha256=hashlib.sha256((saved / TENSORS_FILE).read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta, deps)


@pytest.mark.parametrize("changes", [{"version": 2}, {"model": "deepfm"}, {"params": {"x": 1}}])
def test_metadata_mismatch_fails(
    saved: Path, meta: ModelMeta, deps: ModelDeps, changes: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="Invalid Two-Tower artifacts"):
        load(saved, meta.model_copy(update=changes), deps)


def test_existing_version_is_immutable(saved: Path, model: TwoTowerModel, meta: ModelMeta) -> None:
    original = {p.name: p.read_bytes() for p in saved.iterdir()}
    with pytest.raises(FileExistsError):
        save_artifacts(saved, model, USERS, ITEMS, meta, activate=True)
    assert {p.name: p.read_bytes() for p in saved.iterdir()} == original
    assert not (saved.parent / CURRENT_FILE).exists()


@pytest.mark.parametrize("kind", ["user_id", "item_index", "nan", "dtype", "version"])
def test_invalid_writer_inputs_fail_before_creating_version(
    tmp_path: Path, model: TwoTowerModel, meta: ModelMeta, kind: str
) -> None:
    path = tmp_path / "two_tower" / "v1"
    users = USERS if kind != "user_id" else {"invalid": 0}
    items = ITEMS if kind != "item_index" else {"P000001": 3}
    if kind == "nan":
        with torch.no_grad():
            model.item_embedding.weight[0, 0] = float("nan")
    if kind == "dtype":
        model = model.half()
    if kind == "version":
        meta = meta.model_copy(update={"version": 2})
    with pytest.raises(ValueError):
        save_artifacts(path, model, users, items, meta, activate=True)
    assert not path.exists()
    assert not (path.parent / CURRENT_FILE).exists()


@pytest.mark.parametrize("kind", ["shape", "dtype", "stale"])
def test_retrieval_rejects_incompatible_precomputed_vectors(
    model: TwoTowerModel, deps: ModelDeps, kind: str
) -> None:
    vectors = model.item_embedding.weight.detach().clone()
    if kind == "shape":
        vectors = vectors[:1]
    elif kind == "dtype":
        vectors = vectors.double()
    else:
        vectors.zero_()
    with pytest.raises(ValueError, match="Precomputed item vectors"):
        InMemoryCandidateGenerator(model, USERS, ITEMS, deps.products, item_vectors=vectors)


def test_write_failure_does_not_complete_or_activate(
    tmp_path: Path, model: TwoTowerModel, meta: ModelMeta, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "two_tower" / "v1"

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk failure"):
        save_artifacts(path, model, USERS, ITEMS, meta, activate=True)
    assert not (path / META_FILE).exists()
    assert not (path.parent / CURRENT_FILE).exists()


def test_real_serving_import_activation_reload_and_rollback(
    tmp_path: Path, model: TwoTowerModel, meta: ModelMeta, deps: ModelDeps
) -> None:
    root = tmp_path / "models"
    catalog = Catalog(deps.products)
    fallbacks = Fallbacks(
        StubSessionEncoder(catalog), StubCandidateGenerator(catalog), StubRanker()
    )
    assert import_loader("two_tower") is load
    save_artifacts(root / "two_tower" / "v1", model, USERS, ITEMS, meta, activate=True)
    models = ModelSet(root, deps, fallbacks)
    first = models.generator.generate("U42", 3, SessionState())
    assert models.versions()["two_tower"] == 1
    assert models.ranker is fallbacks.ranker

    with torch.no_grad():
        model.user_embedding.weight[1].neg_()
    meta2 = meta.model_copy(update={"version": 2})
    save_artifacts(root / "two_tower" / "v2", model, USERS, ITEMS, meta2, activate=True)
    assert models.refresh() == ["two_tower"]
    assert models.versions()["two_tower"] == 2
    assert models.generator.generate("U42", 1, SessionState())[0].product_id == "P000003"
    (root / "two_tower" / CURRENT_FILE).write_text("v1\n", encoding="utf-8")
    assert models.generator.generate("U42", 3, SessionState()) == first


def test_real_serving_rejects_initial_corruption_and_keeps_previous_on_reload(
    tmp_path: Path, model: TwoTowerModel, meta: ModelMeta, deps: ModelDeps
) -> None:
    root = tmp_path / "models"
    catalog = Catalog(deps.products)
    fallbacks = Fallbacks(
        StubSessionEncoder(catalog), StubCandidateGenerator(catalog), StubRanker()
    )
    save_artifacts(root / "two_tower" / "v1", model, USERS, ITEMS, meta, activate=True)
    models = ModelSet(root, deps, fallbacks)
    original = models.generator
    path2 = root / "two_tower" / "v2"
    save_artifacts(
        path2, model, USERS, ITEMS, meta.model_copy(update={"version": 2}), activate=True
    )
    (path2 / TENSORS_FILE).write_bytes(b"broken")
    assert models.refresh() == []
    assert models.generator is original and models.versions()["two_tower"] == 1
    with pytest.raises(ValueError, match="checksum"):
        ModelSet(root, deps, fallbacks)


def test_real_serving_enforces_offline_cutoff(
    saved: Path, meta: ModelMeta, deps: ModelDeps
) -> None:
    (saved.parent / CURRENT_FILE).write_text("v1\n", encoding="utf-8")
    catalog = Catalog(deps.products)
    fallbacks = Fallbacks(
        StubSessionEncoder(catalog), StubCandidateGenerator(catalog), StubRanker()
    )
    models = ModelSet(saved.parent.parent, deps, fallbacks, as_of=meta.data.valid_end)
    assert models.versions()["two_tower"] == 1
    with pytest.raises(ValueError, match="leakage"):
        ModelSet(
            saved.parent.parent, deps, fallbacks, as_of=meta.data.valid_end - timedelta(seconds=1)
        )

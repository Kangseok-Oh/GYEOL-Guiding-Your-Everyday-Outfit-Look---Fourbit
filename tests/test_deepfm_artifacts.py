"""DeepFM artifact format: round trip, publication, integrity and rejection of bad versions."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from src.common.seed import set_seed
from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta, TrainingData
from src.contracts.schemas import Product, User
from src.recommendation.ranking import artifacts
from src.recommendation.ranking.artifacts import (
    ARTIFACT_FILE,
    TENSORS_FILE,
    load_artifacts,
    save_artifacts,
)
from src.recommendation.ranking.features import MISSING_INDEX, AttributeEncoder
from src.recommendation.ranking.model import DeepFM

NOW = datetime(2026, 11, 1, tzinfo=UTC)
TRAIN_END = datetime(2019, 10, 11, 2, 32, tzinfo=UTC)
VALID_END = datetime(2019, 10, 23, 7, 10, tzinfo=UTC)


def product(pid: str, l1: str, l2: str, l3: str, color: str, price: int) -> Product:
    return Product(
        product_id=pid, name_ko="이름", name_en="name", desc_ko="설명",
        category_l1=l1, category_l2=l2, category_l3=l3, color=color, price=price,
        image_path=f"raw/images/{pid}.jpg", registered_at=NOW,
    )  # fmt: skip


def user(uid: str, age: str, gender: str) -> User:
    return User(user_id=uid, age_group=age, gender=gender, signup_at=NOW, persona="pragmatist")  # type: ignore[arg-type]


TRAIN = [
    (user("U1", "20s", "F"), product("P1", "상의", "티셔츠", "반팔", "검정", 10000)),
    (user("U2", "30s", "M"), product("P2", "하의", "바지", "청바지", "파랑", 40000)),
    (user("U3", "20s", "M"), product("P3", "상의", "셔츠", "긴팔", "흰색", 25000)),
]


def meta(version: int = 1, **overrides: Any) -> ModelMeta:
    data = TrainingData(
        train_end=overrides.pop("train_end", TRAIN_END),
        valid_end=overrides.pop("valid_end", VALID_END),
        n_events=1234,
    )
    fields: dict[str, Any] = {
        "model": "deepfm", "version": version, "created_at": NOW, "data": data,
        "metrics": {}, "params": {"embedding_dim": 4, "hidden_layers": [8]},
    }  # fmt: skip
    fields.update(overrides)
    return ModelMeta(**fields)


def fitted() -> tuple[AttributeEncoder, DeepFM]:
    """Seeded synthetic 'fitted' encoder + model with non-trivial, finite weights."""
    encoder = AttributeEncoder.fit(TRAIN)
    set_seed(42)
    model = DeepFM(encoder.field_sizes, embedding_dim=4, hidden_layers=(8,))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)
        for table in [*model.linear_tables, *model.vector_tables]:
            cast(torch.nn.Embedding, table).weight[MISSING_INDEX].zero_()
    model.eval()
    return encoder, model


def vdir(tmp_path: Path, version: int = 1, model: str = "deepfm") -> Path:
    return tmp_path / "models" / model / f"v{version}"


def _edit_artifact(path: Path, **changes: Any) -> None:
    info = json.loads((path / ARTIFACT_FILE).read_text(encoding="utf-8"))
    info.update(changes)
    (path / ARTIFACT_FILE).write_text(json.dumps(info), encoding="utf-8")


def _rehash(path: Path) -> None:
    _edit_artifact(path, tensors_sha256=artifacts._sha256(path / TENSORS_FILE))


def test_round_trip_restores_encoder_architecture_and_weights(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    assert sorted(p.name for p in path.iterdir()) == [ARTIFACT_FILE, META_FILE, TENSORS_FILE]
    restored_encoder, restored = load_artifacts(path, meta())
    assert restored_encoder.to_state() == encoder.to_state()
    assert restored.field_sizes == model.field_sizes
    assert (restored.embedding_dim, restored.hidden_layers) == (4, (8,))
    for name, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor)
    assert not restored.training
    info = json.loads((path / ARTIFACT_FILE).read_text(encoding="utf-8"))
    assert info["tensors_sha256"] == artifacts._sha256(path / TENSORS_FILE)
    assert ModelMeta.model_validate_json((path / META_FILE).read_text(encoding="utf-8")) == meta()


def test_restored_model_is_deterministic_and_preserves_caller_rng(tmp_path: Path) -> None:
    encoder, model = fitted()
    save_artifacts(vdir(tmp_path), encoder, model, meta())
    rng_before = torch.get_rng_state()
    _, restored = load_artifacts(vdir(tmp_path), meta())
    assert torch.equal(torch.get_rng_state(), rng_before)
    batch = encoder.encode(TRAIN)
    args = (torch.from_numpy(batch.indices), torch.from_numpy(batch.price))
    with torch.inference_mode():
        assert torch.equal(restored(*args), restored(*args))
        assert torch.equal(restored(*args), model(*args))


def test_current_is_written_only_when_requested(tmp_path: Path) -> None:
    encoder, model = fitted()
    current = tmp_path / "models" / "deepfm" / CURRENT_FILE
    save_artifacts(vdir(tmp_path, 1), encoder, model, meta(1))
    assert not current.exists()
    save_artifacts(vdir(tmp_path, 2), encoder, model, meta(2), activate=True)
    assert current.read_text(encoding="utf-8") == "v2\n"
    save_artifacts(vdir(tmp_path, 3), encoder, model, meta(3))
    assert current.read_text(encoding="utf-8") == "v2\n"


def test_failed_write_leaves_incomplete_version_without_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder, model = fitted()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        save_artifacts(vdir(tmp_path), encoder, model, meta(), activate=True)
    assert vdir(tmp_path).is_dir() and not (vdir(tmp_path) / META_FILE).exists()
    assert not (tmp_path / "models" / "deepfm" / CURRENT_FILE).exists()
    monkeypatch.undo()
    with pytest.raises(ValueError, match="incomplete version"):
        load_artifacts(vdir(tmp_path), meta())


def test_existing_version_is_never_overwritten(tmp_path: Path) -> None:
    encoder, model = fitted()
    save_artifacts(vdir(tmp_path), encoder, model, meta())
    before = (vdir(tmp_path) / TENSORS_FILE).read_bytes()
    with pytest.raises(FileExistsError):
        save_artifacts(vdir(tmp_path), encoder, model, meta())
    assert (vdir(tmp_path) / TENSORS_FILE).read_bytes() == before


@pytest.mark.parametrize(
    ("path_args", "meta_kwargs", "message"),
    [
        ({"model": "two_tower"}, {}, "deepfm/v<N>"),
        ({}, {"model": "two_tower"}, "deepfm/v<N>"),
        ({"version": 2}, {}, "deepfm/v<N>"),
        ({}, {"train_end": VALID_END + timedelta(seconds=1)}, "train_end"),
    ],
)
def test_wrong_identity_or_time_order_is_rejected_before_writing(
    tmp_path: Path, path_args: dict[str, Any], meta_kwargs: dict[str, Any], message: str
) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path, **path_args)
    with pytest.raises(ValueError, match=message):
        save_artifacts(path, encoder, model, meta(**meta_kwargs))
    assert not path.exists()


def test_invalid_model_state_is_rejected_on_save(tmp_path: Path) -> None:
    encoder, model = fitted()
    larger = AttributeEncoder.fit([*TRAIN, (user("U4", "40s", "F"), TRAIN[0][1])])
    with pytest.raises(ValueError, match="field sizes"):
        save_artifacts(vdir(tmp_path), larger, model, meta())
    with torch.no_grad():
        model.price_vector[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        save_artifacts(vdir(tmp_path), encoder, model, meta())
    _, model = fitted()
    with torch.no_grad():
        cast(torch.nn.Embedding, model.vector_tables[0]).weight[MISSING_INDEX, 0] = 1.0
    with pytest.raises(ValueError, match="padding rows"):
        save_artifacts(vdir(tmp_path), encoder, model, meta())
    assert not vdir(tmp_path).exists()


def test_meta_mismatch_and_missing_files_are_rejected(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    with pytest.raises(ValueError, match="does not match supplied ModelMeta"):
        load_artifacts(path, meta(metrics={"auc": 0.9}))
    (path / ARTIFACT_FILE).unlink()
    with pytest.raises(ValueError, match="Invalid DeepFM artifacts"):
        load_artifacts(path, meta())


def test_tampered_tensors_fail_checksum(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    with (path / TENSORS_FILE).open("ab") as file:
        file.write(b"\0")
    with pytest.raises(ValueError, match="checksum"):
        load_artifacts(path, meta())
    (path / TENSORS_FILE).write_bytes(b"not a zip archive")
    _rehash(path)
    with pytest.raises(ValueError, match="Invalid DeepFM artifacts|pickle|zip"):
        load_artifacts(path, meta())


def test_malformed_encoder_state_is_rejected(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    state = encoder.to_state()
    state["fields"] = list(reversed(state["fields"]))
    _edit_artifact(path, encoder_state=state)
    with pytest.raises(ValueError, match="fields must be exactly"):
        load_artifacts(path, meta())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"embedding_dim": 5}, "expected"),
        ({"hidden_layers": [8, 4]}, "do not match the DeepFM architecture"),
        ({"field_sizes": {"category_l1": 99}}, "field sizes do not match"),
    ],
)
def test_incompatible_dimensions_are_rejected(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    if "field_sizes" in changes:
        sizes = dict(encoder.field_sizes)
        sizes.update(changes["field_sizes"])
        changes = {"field_sizes": sizes}
    _edit_artifact(path, **changes)
    with pytest.raises(ValueError, match=message):
        load_artifacts(path, meta())


def test_unexpected_tensor_entries_are_rejected(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    with np.load(path / TENSORS_FILE, allow_pickle=False) as arrays:
        entries = {name: arrays[name] for name in arrays.files}
    entries["extra"] = np.zeros(1, dtype=np.float32)
    with (path / TENSORS_FILE).open("wb") as file:
        np.savez(file, **entries)
    _rehash(path)
    with pytest.raises(ValueError, match="Unexpected tensor archive entries"):
        load_artifacts(path, meta())


def test_tampered_size_limit_buffer_is_rejected(tmp_path: Path) -> None:
    encoder, model = fitted()
    path = vdir(tmp_path)
    save_artifacts(path, encoder, model, meta())
    with np.load(path / TENSORS_FILE, allow_pickle=False) as arrays:
        entries = {name: arrays[name] for name in arrays.files}
    entries["_size_limits"] = entries["_size_limits"] + 1  # would widen index bounds checks
    with (path / TENSORS_FILE).open("wb") as file:
        np.savez(file, **entries)
    _rehash(path)
    with pytest.raises(ValueError, match="size-limit buffer"):
        load_artifacts(path, meta())


def test_current_is_not_published_if_written_version_fails_to_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder, model = fitted()

    def reject(*_args: object, **_kwargs: object) -> None:
        raise ValueError("verification failed")

    monkeypatch.setattr(artifacts, "load_artifacts", reject)
    with pytest.raises(ValueError, match="verification failed"):
        save_artifacts(vdir(tmp_path), encoder, model, meta(), activate=True)
    assert (vdir(tmp_path) / META_FILE).exists()
    assert not (tmp_path / "models" / "deepfm" / CURRENT_FILE).exists()

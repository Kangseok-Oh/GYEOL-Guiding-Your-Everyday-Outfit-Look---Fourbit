"""Experimental checkpoint integrity, restoration and catalog-ID demonstration."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot_checkpoint import (
    rank_ids,
    restore_experiment,
    save_experiment,
    verify_demo,
)


def test_checkpoint_roundtrip_and_conflicts_not_resolved(tmp_path: Path) -> None:
    directory = tmp_path / "models" / "_pilots" / "experiment"
    model = TwoTowerModel(1, 3, 2)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[1.0, 0.0]]))
        model.item_embedding.weight.copy_(torch.tensor([[2.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]))
    save_experiment(
        directory, model, {"U1": 0}, {"P1": 1, "P2": 0, "P3": 2}, {"demo_user_id": "U1"}
    )
    rng_before = torch.get_rng_state().clone()
    restored, info = restore_experiment(directory)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert not restored.training
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    path = tmp_path / "catalog.zip"
    rows = pa.table(
        {
            "product_id": ["P1", "P1", "P2", "P3"],
            "price": [1, 999, 1, 2],
            "registered_at": pa.array([0, 0, 0, 0], type=pa.timestamp("us")),
        }
    )
    buffer = io.BytesIO()
    pq.write_table(rows, buffer, row_group_size=1)
    with ZipFile(path, "w") as archive:
        archive.writestr("Twotower/products.parquet", buffer.getvalue())
        archive.writestr("Twotower/two_tower_test.parquet", b"DO NOT READ")
    before = path.read_bytes()
    demo = verify_demo(
        directory, settings_archive=str(path), user_id="U1", batch_size=2, original_model=model
    )
    assert path.read_bytes() == before
    assert demo["two_independent_reloads_equal"] and demo["matches_pre_save"]
    assert demo["catalog"]["conflicting_price_ids"] == 1
    assert demo["catalog"]["duplicate_ids"] == 1
    assert demo["top_10"] == [
        {"product_id": "P1", "score": 2.0},
        {"product_id": "P2", "score": 2.0},
        {"product_id": "P3", "score": -1.0},
    ]
    assert demo["top_300"] == demo["top_10"]
    assert demo["verified_cutoffs"] == [10, 300]
    assert rank_ids(restored, info, "U1", ["P999", "P2", "P1", "P1"], 10) == (
        rank_ids(restored, info, "U1", ["P1", "P2"], 10)
    )
    with pytest.raises(ValueError, match="training-known"):
        rank_ids(restored, info, "U999", ["P1"], 10)
    assert not list(tmp_path.rglob("CURRENT"))
    assert not list(tmp_path.rglob("meta.json"))
    with pytest.raises(FileExistsError):
        save_experiment(directory, model, {"U1": 0}, info.item_mapping, {})
    with (directory / "checkpoint.pt").open("ab") as file:
        file.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        restore_experiment(directory)


def test_checkpoint_rejects_invalid_mappings_and_official_location(tmp_path: Path) -> None:
    model = TwoTowerModel(1, 2, 2)
    directory = tmp_path / "models" / "_pilots" / "invalid"
    with pytest.raises(ValueError, match="bijections"):
        save_experiment(directory, model, {"U1": 0}, {"P1": 0, "P2": 0}, {})
    assert not directory.exists()
    with pytest.raises(ValueError, match="_pilots"):
        save_experiment(
            tmp_path / "models" / "two_tower" / "v1", model, {"U1": 0}, {"P1": 0, "P2": 1}, {}
        )
    with torch.no_grad():
        model.item_embedding.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        save_experiment(directory, model, {"U1": 0}, {"P1": 0, "P2": 1}, {})


def test_manifest_dimensions_are_checked(tmp_path: Path) -> None:
    directory = tmp_path / "models" / "_pilots" / "experiment"
    save_experiment(directory, TwoTowerModel(1, 1, 2), {"U1": 0}, {"P1": 0}, {})
    path = directory / "experiment.json"
    data = json.loads(path.read_text("utf-8"))
    data["embedding_dim"] = 3
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="dimensions"):
        restore_experiment(directory)


def test_full_top300_scores_survive_two_restorations(tmp_path: Path) -> None:
    directory = tmp_path / "models" / "_pilots" / "top300"
    model = TwoTowerModel(1, 350, 2)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[1.0, 0.0]]))
        model.item_embedding.weight.copy_(
            torch.stack((torch.arange(350, dtype=torch.float32), torch.zeros(350)), dim=1)
        )
    items = {f"P{i}": i for i in range(350)}
    save_experiment(directory, model, {"U1": 0}, items, {})
    first, info = restore_experiment(directory)
    second, other = restore_experiment(directory)
    for cutoff in (10, 300):
        expected = rank_ids(model, info, "U1", list(items), cutoff)
        assert len(expected) == cutoff
        assert expected == rank_ids(first, info, "U1", list(reversed(items)), cutoff)
        assert expected == rank_ids(second, other, "U1", list(items), cutoff)
        assert [c.score for c in expected] == list(range(349, 349 - cutoff, -1))

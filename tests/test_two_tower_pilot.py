"""Tiny Parquet fixtures exercise the real pilot; never open the real archive."""

import io
import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot import PilotSettings, run_pilot, sample_archive


def archive_fixture(
    path: Path, *, flip_valid: bool = False, naive: bool = False, one_class: bool = False
) -> Path:
    with ZipFile(path, "w") as archive:
        for split, count, day in [("train", 200, 1), ("valid", 40, 2)]:
            timestamp = datetime(2020, 1, day, tzinfo=None if naive else ZoneInfo("Asia/Seoul"))
            rows = [
                {
                    "user_id": f"U{i % 6}" if split == "train" or i % 3 else "U999",
                    "product_id": f"P{i % 17}" if split == "train" or i % 7 else "P999",
                    "label": 0
                    if one_class
                    else int((i % 5 == 0) != (flip_valid and split == "valid")),
                    "timestamp": timestamp + timedelta(seconds=i),
                }
                for i in range(count)
            ]
            buffer = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(rows), buffer, row_group_size=13)
            archive.writestr(f"Twotower/two_tower_{split}.parquet", buffer.getvalue())
        archive.writestr("Twotower/meta.json", json.dumps({"seed": 42}))
        # These would fail immediately if the pilot tried reading forbidden members.
        archive.writestr("Twotower/two_tower_test.parquet", b"DO NOT READ TEST")
        archive.writestr("Twotower/products.parquet", b"NO CATALOG REPAIR")
    return path


def settings(path: Path) -> PilotSettings:
    return PilotSettings(
        archive=path,
        train_rows=200,
        valid_rows=40,
        read_batch_size=16,
        embedding_dim=4,
        learning_rate=0.03,
        batch_size=24,
        epochs=2,
        threads=1,
        seed=42,
        max_steps=18,
    )


def test_bounded_deterministic_sampling(tmp_path: Path) -> None:
    path = archive_fixture(tmp_path / "tiny.zip")
    with ZipFile(path) as archive:
        kwargs = {"limit": 45, "read_batch_size": 11, "seed": 42}
        first = sample_archive(archive, "train", **kwargs)
        again = sample_archive(archive, "train", **kwargs)
        other = sample_archive(archive, "train", **{**kwargs, "seed": 43})
    assert first.rows == again.rows
    assert first.provenance["offset_sha256"] == again.provenance["offset_sha256"]
    assert first.provenance["offset_sha256"] != other.provenance["offset_sha256"]
    assert len(first.rows) == 45
    assert len(set(first.rows)) == 45
    assert first.provenance["decoded_rows"] <= 200
    assert first.provenance["sampling_population_rows"] == 200
    assert first.provenance["max_selected_offset"] > 170
    assert sum(first.provenance["selected_rows_per_group"]) == 45
    assert sum(n > 0 for n in first.provenance["selected_rows_per_group"]) >= 10


def test_fit_reproducible_and_never_opens_test_or_catalog(tmp_path: Path) -> None:
    path = archive_fixture(tmp_path / "tiny.zip")
    opened: list[str] = []
    original = ZipFile.open

    def tracked(self: ZipFile, name: object, *args: object, **kwargs: object) -> object:
        member = name if isinstance(name, str) else name.filename
        opened.append(member)
        assert member in {
            "Twotower/meta.json",
            "Twotower/two_tower_train.parquet",
            "Twotower/two_tower_valid.parquet",
        }
        return original(self, name, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(ZipFile, "open", tracked):
        first = run_pilot(settings(path))
        again = run_pilot(settings(path))
    assert len(opened) == 6
    assert first.user_mapping == {f"U{i}": i for i in range(6)}
    assert "U999" not in first.user_mapping and "P999" not in first.item_mapping
    for key, value in first.model.state_dict().items():
        assert torch.equal(value, again.model.state_dict()[key])
    history = first.report["history"]
    assert history[-1]["train_bce"] < history[0]["train_bce"]
    assert [r["train_bce"] for r in history] == [r["train_bce"] for r in again.report["history"]]
    valid = first.report["valid"]
    assert 0 < valid["known_both_rows"] < valid["rows"] == 40
    assert valid["unseen_unique_users"] == valid["unseen_unique_items"] == 1
    assert valid["known_both_positives"] + valid["known_both_negatives"] == valid["known_both_rows"]
    assert first.report["artifact_save"]["status"] == "official_model_save_blocked"
    assert first.report["optimizer_steps"] == 18
    ordering = first.report["sampled_validation_ordering"]
    assert ordering["compared_users_and_pairs"] == (
        ordering["wins"] + ordering["ties"] + ordering["losses"]
    )
    assert not first.report["registration_filter"]["applied"]
    assert not list(tmp_path.rglob("CURRENT"))
    assert not list(tmp_path.rglob("meta.json"))


def test_validation_labels_cannot_change_training_trajectory_or_mappings(tmp_path: Path) -> None:
    normal = run_pilot(settings(archive_fixture(tmp_path / "a.zip")))
    flipped = run_pilot(settings(archive_fixture(tmp_path / "b.zip", flip_valid=True)))
    assert normal.user_mapping == flipped.user_mapping
    assert normal.item_mapping == flipped.item_mapping
    assert [r["train_bce"] for r in normal.report["history"]] == [
        r["train_bce"] for r in flipped.report["history"]
    ]
    assert (
        normal.report["history"][-1]["valid_known_ids_bce"]
        != (flipped.report["history"][-1]["valid_known_ids_bce"])
    )


@pytest.mark.parametrize("kind", ["naive", "one_class"])
def test_rejects_ambiguous_time_or_one_label(tmp_path: Path, kind: str) -> None:
    path = archive_fixture(tmp_path / "tiny.zip", **{kind: True})
    with pytest.raises(ValueError):
        run_pilot(settings(path))


def test_unknown_ids_have_no_validation_loss(tmp_path: Path) -> None:
    from src.recommendation.candidate.pilot import _loss, encode_pairs

    path = archive_fixture(tmp_path / "tiny.zip")
    with ZipFile(path) as archive:
        rows = sample_archive(archive, "valid", limit=20, read_batch_size=8, seed=42).rows
    pairs, summary = encode_pairs(rows, {}, {})
    model = run_pilot(settings(path)).model
    assert summary["known_both_rows"] == 0
    assert _loss(model, pairs, 8) is None


def test_settings_fail_before_archive_read(tmp_path: Path) -> None:
    config = settings(tmp_path / "missing.zip")
    for invalid in [
        replace(config, epochs=0),
        replace(config, learning_rate=float("nan")),
        replace(config, train_rows=217),
        replace(config, weight_decay=-1),
        replace(config, embedding_l2=float("nan")),
        replace(config, seed=43),
    ]:
        with pytest.raises(ValueError):
            run_pilot(invalid)


def test_full_split_required_and_mapping_order(tmp_path: Path) -> None:
    path = archive_fixture(tmp_path / "tiny.zip")
    with pytest.raises(ValueError, match="exact full-split"):
        run_pilot(replace(settings(path), train_rows=100))
    result = run_pilot(settings(path))
    assert list(result.item_mapping) == sorted(result.item_mapping)
    assert len(result.item_mapping) == 17
    assert result.report["train"]["rows"] == 200


def test_best_checkpoint_restored_instead_of_final(tmp_path: Path) -> None:
    path = archive_fixture(tmp_path / "tiny.zip")
    # _loss is called TRAIN then VALID for initialization and each epoch.
    with patch(
        "src.recommendation.candidate.pilot._loss", side_effect=[3.0, 1.0, 2.0, 0.5, 1.0, 0.8]
    ):
        best = run_pilot(settings(path))
    with patch("src.recommendation.candidate.pilot._loss", side_effect=[3.0, 1.0, 2.0, 0.5]):
        epoch_one = run_pilot(replace(settings(path), epochs=1))
    assert best.report["best_validation_epoch"] == 1
    for key, value in best.model.state_dict().items():
        assert torch.equal(value, epoch_one.model.state_dict()[key])


def test_exact_validation_coverage_and_bce(tmp_path: Path) -> None:
    from src.recommendation.candidate.pilot import _loss, encode_pairs

    path = archive_fixture(tmp_path / "tiny.zip")
    with ZipFile(path) as archive:
        rows = sample_archive(archive, "valid", limit=40, read_batch_size=8, seed=42).rows
    pairs, summary = encode_pairs(
        rows, {f"U{i}": i for i in range(6)}, {f"P{i}": i for i in range(17)}
    )
    assert summary["known_user_coverage"]["numerator"] == 26
    assert summary["known_item_coverage"]["numerator"] == 34
    assert summary["known_both_coverage"]["numerator"] == 22
    for kind in ("user", "item", "both"):
        assert summary[f"known_{kind}_coverage"]["denominator"] == 40
    assert summary["bce_denominator"] == 22
    model = TwoTowerModel(6, 17, 4)
    with torch.no_grad():
        model.user_embedding.weight.zero_()
    assert _loss(model, pairs, 7) == pytest.approx(0.69314718056)

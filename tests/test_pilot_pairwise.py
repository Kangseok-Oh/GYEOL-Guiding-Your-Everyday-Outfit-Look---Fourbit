"""Tiny grouped fixtures only; no real archive or production activation."""

import io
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

from src.common.seed import set_seed
from src.contracts.schemas import TwoTowerSample
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot import PilotSettings
from src.recommendation.candidate.pilot_pairwise import (
    encode_triplets,
    evaluate_triplets,
    group_batches,
    group_samples,
    pairwise_logistic,
    run_pairwise,
)


def rows(split: str, swapped: bool = False) -> list[TwoTowerSample]:
    result = []
    for group in range(12 if split == "train" else 6):
        user = f"U{group % 4}" if split == "train" or group != 5 else "U999"
        products = [f"P{group % 6}"] + [f"P{6 + (group * 4 + j) % 12}" for j in range(4)]
        if split == "valid" and group == 0:
            products[4] = "P999"
        if swapped and split == "valid":
            products[0], products[1] = products[1], products[0]
        for j, product in enumerate(products):
            result.append(
                TwoTowerSample(
                    user_id=user,
                    product_id=product,
                    label=int(j == 0),
                    timestamp=datetime(
                        2020, 1, 1 if split == "train" else 2, tzinfo=ZoneInfo("Asia/Seoul")
                    )
                    + timedelta(seconds=group),
                )
            )
    return result


def archive_fixture(path: Path, swapped: bool = False) -> Path:
    with ZipFile(path, "w") as zipped:
        for split in ("train", "valid"):
            buffer = io.BytesIO()
            pq.write_table(
                pa.Table.from_pylist([r.model_dump() for r in rows(split, swapped)]), buffer
            )
            zipped.writestr(f"Twotower/two_tower_{split}.parquet", buffer.getvalue())
        zipped.writestr("Twotower/two_tower_test.parquet", b"NEVER OPEN")
    return path


def settings(path: Path) -> PilotSettings:
    return PilotSettings(
        archive=path,
        train_rows=60,
        valid_rows=30,
        read_batch_size=13,
        embedding_dim=4,
        learning_rate=0.01,
        batch_size=10,
        epochs=3,
        threads=1,
        seed=42,
        max_steps=18,
        weight_decay=1e-5,
        embedding_l2=0,
    )


def test_grouping_matches_user_timestamp_and_keeps_all_rows() -> None:
    source = rows("train")
    grouped = group_samples(list(reversed(source)))
    assert len(grouped) == 12
    assert sum(1 + len(n) for p, n in grouped) == len(source)
    for p, n in grouped:
        assert p.label == 1 and len(n) == 4
        assert all(
            r.label == 0 and r.user_id == p.user_id and r.timestamp == p.timestamp for r in n
        )
    for field in ("timestamp", "user_id", "label"):
        malformed = source.copy()
        value = {
            "timestamp": source[1].timestamp + timedelta(days=1),
            "user_id": "U999",
            "label": 1,
        }[field]
        malformed[1] = malformed[1].model_copy(update={field: value})
        with pytest.raises(ValueError, match="1 positive and 4 negatives"):
            group_samples(malformed)


def test_stable_loss_direction_and_gradients() -> None:
    positive = torch.tensor([0.0, 1000.0, -1000.0], requires_grad=True)
    negative = torch.tensor([0.0, -1000.0, 1000.0], requires_grad=True)
    loss = pairwise_logistic(positive, negative)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(positive.grad).all() and torch.isfinite(negative.grad).all()
    assert positive.grad[0] < 0 and negative.grad[0] > 0
    assert pairwise_logistic(torch.tensor([2.0]), torch.tensor([-2.0])) < pairwise_logistic(
        torch.tensor([-2.0]), torch.tensor([2.0])
    )
    model = TwoTowerModel(1, 2, 2)
    model.user_embedding.weight.data.fill_(1)
    model.item_embedding.weight.data.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    objective = pairwise_logistic(
        model(torch.tensor([0]), torch.tensor([0])), model(torch.tensor([0]), torch.tensor([1]))
    )
    objective.backward()
    assert model.user_embedding.weight.grad.norm() > 0
    assert (model.item_embedding.weight.grad.abs().sum(1) > 0).all()


def test_budget_visits_every_group_once_without_splitting() -> None:
    set_seed(42)
    batches = group_batches(34492, 43)
    indices = torch.cat(batches)
    assert len(batches) == 43
    assert torch.equal(indices.sort().values, torch.arange(137968))
    assert min(len(b) for b in batches) == 3208 and max(len(b) for b in batches) == 3212
    for batch in batches:
        assert torch.equal(batch.reshape(-1, 4) % 4, torch.arange(4).expand(len(batch) // 4, 4))
    set_seed(42)
    assert all(torch.equal(a, b) for a, b in zip(batches, group_batches(34492, 43), strict=True))


def test_corrected_budget_and_live_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import sys

    from src.recommendation.candidate.pilot_compare import configure_live_logging

    with patch.object(logging, "basicConfig") as configure:
        configure_live_logging("WARNING")
        assert configure.call_args.kwargs["stream"] is sys.stdout
        assert configure.call_args.kwargs["level"] == "WARNING"
        assert "%(asctime)s" in configure.call_args.kwargs["format"]
    batches = group_batches(34498, 43)
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(137992))
    assert {len(b) // 4 for b in batches} == {802, 803}
    with caplog.at_level(logging.INFO):
        result = run_pairwise(settings(archive_fixture(tmp_path / "logs.zip")))
    text = caplog.text
    assert "data loading started" in text and "mapping creation complete" in text
    assert "training started" in text and "training/validation complete" in text
    assert "NOT Recall@300" in text and "coverage" in text and "elapsed" in text
    assert "U999" not in text and "P999" not in text
    assert result.report["optimizer_steps"] == 18


def test_validation_exact_denominators_and_direction() -> None:
    users = {f"U{i}": i for i in range(4)}
    items = {f"P{i}": i for i in range(18)}
    triples = encode_triplets(rows("valid"), users, items)
    assert triples.summary["source_rows"] == 30
    assert triples.summary["source_groups"] == 6
    assert triples.summary["pairs"] == 19
    assert triples.summary["excluded_source_pairs"] == 5
    assert triples.summary["participating_positive_rows"] == 5
    assert triples.summary["participating_negative_rows"] == 19
    model = TwoTowerModel(4, 18, 2)
    with torch.no_grad():
        model.user_embedding.weight.fill_(1)
        model.item_embedding.weight[:6].fill_(1)
        model.item_embedding.weight[6:].fill_(-1)
    result = evaluate_triplets(model, triples, 7)
    assert result["wins"] == 19 and result["losses"] == result["ties"] == 0


def test_grouped_bce_diagnostics_preserve_training(tmp_path: Path) -> None:
    from src.recommendation.candidate.pilot import run_pilot
    from src.recommendation.candidate.pilot_compare import score_diagnostics

    archive = archive_fixture(tmp_path / "grouped.zip")
    with ZipFile(archive, "a") as zipped:
        zipped.writestr("Twotower/meta.json", '{"seed":42}')
    config = settings(archive)
    plain = run_pilot(config)
    grouped = run_pilot(config, grouped_diagnostics=True)
    assert plain.report["initial_state_sha256"] == grouped.report["initial_state_sha256"]
    assert [h["train_bce"] for h in plain.report["history"]] == [
        h["train_bce"] for h in grouped.report["history"]
    ]
    assert all(
        torch.equal(plain.model.state_dict()[k], v) for k, v in grouped.model.state_dict().items()
    )
    grouped.report["experiment_mode"] = "BCE"
    diagnostic = score_diagnostics(grouped, config)["valid"]
    assert diagnostic["constant_train_prior_bce"]["probability"] == 0.2
    assert diagnostic["constant_train_prior_bce"]["denominator"] == 24
    assert diagnostic["logit_distributions"]["positive"]["count"] == 5
    assert diagnostic["excluded_cold_start_positives"] == 1


def test_corrected_preflight_rejects_old_archive_before_opening(tmp_path: Path) -> None:
    from src.recommendation.candidate.pilot_compare import archive_preflight

    with pytest.raises(ValueError, match="November 12"):
        archive_preflight(settings(tmp_path / "Twotower-20261111T141840Z-1-001.zip"))


def test_reproducible_and_validation_cannot_change_training(tmp_path: Path) -> None:
    config = settings(archive_fixture(tmp_path / "one.zip"))
    original = ZipFile.open
    opened = []

    def tracked(self, name, *args, **kwargs):
        member = name if isinstance(name, str) else name.filename
        assert member in {"Twotower/two_tower_train.parquet", "Twotower/two_tower_valid.parquet"}
        opened.append(member)
        return original(self, name, *args, **kwargs)

    with patch.object(ZipFile, "open", tracked):
        first = run_pairwise(config)
        again = run_pairwise(config)
    other = run_pairwise(replace(config, archive=archive_fixture(tmp_path / "other.zip", True)))
    assert len(opened) == 4
    assert first.user_mapping == again.user_mapping == other.user_mapping
    assert first.item_mapping == again.item_mapping == other.item_mapping
    assert "U999" not in first.user_mapping and "P999" not in first.item_mapping
    for key in ("initial_state_sha256", "final_state_sha256_before_selection"):
        assert first.report[key] == again.report[key] == other.report[key]
    assert first.report["selected_state_sha256"] == again.report["selected_state_sha256"]
    assert first.report["optimizer_steps"] == 18
    assert first.report["train_grouping"]["source_rows"] == 60
    assert first.report["valid"]["known_both_rows"] == 24
    assert first.report["valid_grouping"]["pairs"] == 19
    assert (
        first.report["history"][-1]["train_ordering"]["pairwise_logistic_loss"]
        < first.report["history"][0]["train_ordering"]["pairwise_logistic_loss"]
    )
    assert [h["train_bce"] for h in first.report["history"]] == [
        h["train_bce"] for h in other.report["history"]
    ]
    assert (
        first.report["history"][0]["valid_ordering"]["pairwise_logistic_loss"]
        != other.report["history"][0]["valid_ordering"]["pairwise_logistic_loss"]
    )

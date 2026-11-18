"""package_v2: frozen-run verification and metric bookkeeping (faiss process, never torch)."""

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from src.recommendation.candidate.package_v2 import (
    _read,
    frozen_valid_metrics,
    training_aux_weight,
    verify_frozen,
)


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    for name, body in (("weights.npz", b"w"), ("vocab.json", b"{}"), ("report.json", b"{}")):
        (run / name).write_bytes(body)
    return run


def _sha_file(run: Path, path: Path, tamper: str | None = None, skip: str | None = None) -> Path:
    lines = []
    for name in ("weights.npz", "vocab.json", "report.json", "checkpoint.pt"):
        if name == skip or not (run / name).exists():
            continue
        digest = hashlib.sha256((run / name).read_bytes()).hexdigest()
        lines.append(f"{'0' * 64 if name == tamper else digest} *{name}")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_verify_frozen_accepts_matching_hashes(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = verify_frozen(run, _sha_file(run, tmp_path / "ok.sha256"))
    assert set(out) == {"weights.npz", "vocab.json", "report.json"}


def test_verify_frozen_rejects_mismatch_and_missing(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with pytest.raises(ValueError, match="mismatch for weights.npz"):
        verify_frozen(run, _sha_file(run, tmp_path / "bad.sha256", tamper="weights.npz"))
    with pytest.raises(ValueError, match="vocab.json is not listed"):
        verify_frozen(run, _sha_file(run, tmp_path / "miss.sha256", skip="vocab.json"))


def test_frozen_valid_metrics_copied_verbatim() -> None:
    def run(recall: float, ci: tuple[float, float] = (0.0, 1.0)) -> dict[str, object]:
        return {"recall": recall, "ci95": list(ci)}

    report = {
        "groups": {
            "PM_warm_vcp_ge5": {"runs": {
                "TT_ef2048_generator_only": run(0.3148, (0.29, 0.341)),
                "TT_generator_only": run(0.3035, (0.279, 0.329)),
                "TT_exact_flat_generator_only": run(0.3187)}},
            "all": {"runs": {"TT_ef2048_generator_only": run(0.2026),
                             "TT_ef2048_plus_cellpop_fallback": run(0.2333)}},
        }
    }  # fmt: skip
    m = frozen_valid_metrics(report)
    assert m["frozen_valid_recall_at_300_pm_warm_hnsw2048"] == 0.3148
    assert m["frozen_valid_recall_at_300_pm_warm_hnsw512"] == 0.3035
    assert m["frozen_valid_recall_at_300_pm_warm_exact"] == 0.3187
    assert m["frozen_valid_recall_at_300_pm_warm_hnsw2048_ci95_low"] == 0.29
    assert m["frozen_valid_recall_at_300_all_hnsw2048_cellpop_fallback"] == 0.2333
    assert m["frozen_valid_recall_at_300_pm_warm_hnsw512_ci95_low"] == 0.279
    assert m["frozen_valid_recall_at_300_pm_warm_hnsw512_ci95_high"] == 0.329


@pytest.mark.parametrize(
    ("training", "expected"),
    [
        ({"settings": {"aux_cell_weight": 0.5}, "aux_weight": 9.0}, 0.5),  # repo trainers
        ({"settings": {"seed": 42}, "aux_weight": 1.0}, 1.0),  # experiment trainer (v4)
        ({"settings": {"aux_cell_weight": 0.0}}, 0.0),
        ({"settings": {}}, None),
    ],
)
def test_training_aux_weight_reads_both_report_layouts(
    training: dict[str, object], expected: float | None
) -> None:
    assert training_aux_weight(training) == expected


@pytest.mark.parametrize("name", ["valid.parquet", "test.parquet", "two_tower_valid.parquet"])
def test_never_reads_valid_or_test_members(name: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(f"Twotower/{name}", b"x")
    with zipfile.ZipFile(buffer) as z, pytest.raises(ValueError, match="never reads"):
        _read(z, name)

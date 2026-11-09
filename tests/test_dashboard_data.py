import json
from pathlib import Path

from dashboard.data import SAMPLE, eval_dir, load_result


def test_eval_dir_defaults_to_data_eval() -> None:
    assert eval_dir().name == "eval"
    assert eval_dir().parent.name == "data"


def test_eval_dir_env_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    assert eval_dir() == tmp_path


def test_load_result_missing_returns_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    data, path = load_result("search")
    assert data is None and path.name == "search_eval.json"


def test_load_result_sample_when_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    data, _ = load_result("search", use_sample=True)
    assert data == SAMPLE["search"]


def test_load_result_reads_valid_json(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    (tmp_path / "search_eval.json").write_text(
        json.dumps({"mrr": 0.7, "ndcg_at_10": 0.6, "p95_ms": 150.0}), encoding="utf-8"
    )
    data, _ = load_result("search")
    assert data is not None and data["mrr"] == 0.7


def test_load_result_broken_json_returns_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    (tmp_path / "recommend_eval.json").write_text("{broken", encoding="utf-8")
    data, _ = load_result("recommend")
    assert data is None

import json
from pathlib import Path

from dashboard.data import SAMPLE, eval_dir, load_result, reports_dir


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
    (tmp_path / "search_eval.json").write_text("{broken", encoding="utf-8")
    data, _ = load_result("search")
    assert data is None


# ── 추천 성능: 오프라인 평가 보고서 ─────────────────────────


def _report(split: str) -> dict:
    return {"split": split, "strategies": {"popular": {"hitrate_at_50": 0.1}}}


def _dirs(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    ev, rep = tmp_path / "eval", tmp_path / "docs"
    ev.mkdir()
    rep.mkdir()
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(ev))
    monkeypatch.setenv("GYEOL_REPORTS_DIR", str(rep))
    return ev, rep


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_reports_dir_defaults_to_docs(monkeypatch) -> None:
    monkeypatch.delenv("GYEOL_REPORTS_DIR", raising=False)
    assert reports_dir().name == "docs"


def test_recommend_reads_offline_report_from_reports_dir(tmp_path: Path, monkeypatch) -> None:
    _, rep = _dirs(tmp_path, monkeypatch)
    _write(rep / "offline_evaluation_valid.json", _report("valid"))
    data, path = load_result("recommend")
    assert data is not None and data["split"] == "valid"
    assert path == rep / "offline_evaluation_valid.json"


def test_recommend_prefers_test_over_valid(tmp_path: Path, monkeypatch) -> None:
    ev, rep = _dirs(tmp_path, monkeypatch)
    _write(ev / "offline_evaluation_valid.json", _report("valid"))
    _write(rep / "offline_evaluation_test.json", _report("test"))
    data, _ = load_result("recommend")
    assert data is not None and data["split"] == "test"


def test_recommend_prefers_eval_dir_for_same_split(tmp_path: Path, monkeypatch) -> None:
    ev, rep = _dirs(tmp_path, monkeypatch)
    _write(ev / "offline_evaluation_test.json", _report("test") | {"where": "eval"})
    _write(rep / "offline_evaluation_test.json", _report("test") | {"where": "docs"})
    data, _ = load_result("recommend")
    assert data is not None and data["where"] == "eval"


def test_recommend_skips_broken_or_wrong_format(tmp_path: Path, monkeypatch) -> None:
    ev, rep = _dirs(tmp_path, monkeypatch)
    (ev / "offline_evaluation_test.json").write_text("{broken", encoding="utf-8")
    _write(rep / "offline_evaluation_test.json", {"hitrate_at_50": 0.1})  # strategies 없음
    _write(rep / "offline_evaluation_valid.json", _report("valid"))
    data, _ = load_result("recommend")
    assert data is not None and data["split"] == "valid"


def test_recommend_missing_returns_none_or_sample(tmp_path: Path, monkeypatch) -> None:
    ev, _ = _dirs(tmp_path, monkeypatch)
    data, path = load_result("recommend")
    assert data is None and path == ev / "offline_evaluation_test.json"
    sample, _ = load_result("recommend", use_sample=True)
    assert sample == SAMPLE["recommend"]
    assert {"popular", "two_tower_only", "full_pipeline"} <= set(sample["strategies"])

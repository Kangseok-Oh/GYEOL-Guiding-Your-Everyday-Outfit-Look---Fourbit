import json
from pathlib import Path

from dashboard.data import (
    SAMPLE,
    api_search,
    eval_dir,
    load_result,
    load_search_api_latency,
    product_image_file,
    reports_dir,
)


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


# ── 수정형 검색 ───────────────────────────────────────────


def test_composed_prefers_test_then_valid(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    _write(tmp_path / "composed_eval_valid.json", {"split": "valid", "rows": []})
    data, _ = load_result("composed")
    assert data is not None and data["split"] == "valid"
    _write(tmp_path / "composed_eval_test.json", {"split": "test", "rows": []})
    data, path = load_result("composed")
    assert data is not None and data["split"] == "test" and path.name == "composed_eval_test.json"


def test_composed_missing_uses_sample(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_EVAL_DIR", str(tmp_path))
    assert load_result("composed")[0] is None
    sample, _ = load_result("composed", use_sample=True)
    assert sample == SAMPLE["composed"]
    assert {"image_only", "hybrid/text"} <= {r["method"] for r in sample["rows"]}


def test_product_image_file_handles_windows_paths() -> None:
    a = product_image_file(".\\images\\010\\0108775015.jpg")
    b = product_image_file("images/010/0108775015.jpg")
    assert a == b and a is not None and a.parts[-4:] == ("data", "images", "010", "0108775015.jpg")
    assert product_image_file("..\\secret.jpg") is None
    assert product_image_file("C:\\x.jpg") is None


def test_api_search_reports_unreachable_api(monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_API_URL", "http://127.0.0.1:9")
    response, error = api_search("빨간색으로", None, timeout=1.0)
    assert response is None and error is not None and "127.0.0.1:9" in error


def test_search_api_latency_reads_benchmark(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GYEOL_REPORTS_DIR", str(tmp_path))
    assert load_search_api_latency() is None  # 측정 파일이 없으면 None
    (tmp_path / "latency.json").write_text(
        json.dumps(
            {
                "measured_at": "2026-11-29T12:30:00+09:00",
                "hardware": {"cpu_count": 16},
                "results": [
                    {"name": "search_text", "p95_ms": 79.1},
                    {"name": "search_image", "p95_ms": 124.7},
                    {"name": "search_hybrid", "p95_ms": 123.0},
                    {"name": "recommend_warm", "p95_ms": 9.8},
                ],
            }
        ),
        encoding="utf-8",
    )
    lat = load_search_api_latency()
    assert lat is not None
    assert lat["p95_ms"] == 124.7  # 검색 세 종류 중 최댓값, 추천은 빼고
    assert set(lat["by_type"]) == {"search_text", "search_image", "search_hybrid"}
    assert lat["cpu_count"] == 16

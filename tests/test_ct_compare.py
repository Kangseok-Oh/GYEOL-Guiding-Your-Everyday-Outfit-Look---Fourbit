"""CT 재학습 버전 비교 평가 (src/pipeline/monitor/compare.py)."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import get_config
from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    ModelMeta,
    ModelName,
    TrainingData,
    version_dir,
)
from src.pipeline.monitor import compare as ct
from src.pipeline.monitor.compare import (
    SideResult,
    default_as_of,
    paired_diff,
    parse_versions,
    stage_models,
    to_markdown,
    versions_from_result,
)

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 11, 1, tzinfo=KST)


def _version(models_dir: Path, model: ModelName, version: int, cutoff: datetime | None = None,
             current: bool = False) -> Path:  # fmt: skip
    path = version_dir(models_dir, model, version)
    path.mkdir(parents=True)
    params: dict[str, object] = {"retrain": {"cutoff": str(cutoff)}} if cutoff else {}
    meta = ModelMeta(
        model=model, version=version, created_at=T0,
        data=TrainingData(train_end=T0 - timedelta(days=20), valid_end=T0 - timedelta(days=10),
                          n_events=1),
        metrics={}, params=params,
    )  # fmt: skip
    (path / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    (path / "weights.bin").write_bytes(b"x")
    if current:
        (models_dir / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")
    return path


def test_paired_diff_verdicts() -> None:
    assert paired_diff([1, 1, 1, 1], [0, 0, 0, 0], 0.95).verdict == "better"
    assert paired_diff([0, 0, 0, 0], [1, 1, 1, 1], 0.95).verdict == "worse"
    mixed = paired_diff([1, 0, 1, 0], [0, 1, 0, 1], 0.95)
    assert mixed.mean == 0 and mixed.low < 0 < mixed.high and mixed.verdict == "no_difference"
    with pytest.raises(ValueError):
        paired_diff([], [], 0.95)


def test_parse_versions() -> None:
    assert parse_versions("two_tower=7, deepfm=v4") == {"two_tower": 7, "deepfm": 4}
    for bad in ("two_tower7", "ranker=3"):
        with pytest.raises(ValueError, match="형식"):
            parse_versions(bad)


def test_versions_from_result_skips_missing(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    combo = {"two_tower": 7, "deepfm": None, "session_gru": 3}
    path.write_text(json.dumps({"validated_combination": combo}), encoding="utf-8")
    assert versions_from_result(path) == {"two_tower": 7, "session_gru": 3}


def test_stage_models_links_versions_without_touching_source(tmp_path: Path) -> None:
    models = tmp_path / "models"
    _version(models, "two_tower", 6, current=True)
    _version(models, "two_tower", 7)
    staged = stage_models(models, {"two_tower": 7}, tmp_path / "staged")
    assert (staged / "two_tower" / CURRENT_FILE).read_text() == "v7\n"
    assert (version_dir(staged, "two_tower", 7) / "weights.bin").read_bytes() == b"x"
    assert (models / "two_tower" / CURRENT_FILE).read_text() == "v6\n"  # 원래 CURRENT 그대로
    with pytest.raises(FileNotFoundError):
        stage_models(models, {"deepfm": 9}, tmp_path / "other")


def test_default_as_of_is_latest_retrain_cutoff(tmp_path: Path) -> None:
    models = tmp_path / "models"
    _version(models, "two_tower", 7, cutoff=T0)
    _version(models, "deepfm", 4, cutoff=T0 + timedelta(hours=1))
    _version(models, "session_gru", 3)  # 재학습 버전이 아니면 valid_end
    assert default_as_of(models, {"two_tower": 7, "deepfm": 4, "session_gru": 3}) == T0 + timedelta(
        hours=1
    )


def _events(rows: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    """(user, event_type, product, as_of 기준 분) → Event 컬럼 DataFrame."""
    return pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(len(rows))],
            "user_id": [r[0] for r in rows],
            "session_id": "S1",
            "event_type": [r[1] for r in rows],
            "product_id": [r[2] for r in rows],
            "query": None,
            "position": pd.Series([None] * len(rows), dtype="Int64"),
            "timestamp": pd.Series(
                [T0 + timedelta(minutes=r[3]) for r in rows], dtype="datetime64[ns, Asia/Seoul]"
            ),  # fmt: skip
        }
    )


def _config(tmp_path: Path) -> dict[str, Any]:
    config = get_config()
    config["paths"]["models_dir"] = str(tmp_path / "models")
    config["paths"]["events"] = str(tmp_path / "events.parquet")
    config["paths"]["live_events"] = str(tmp_path / "live.jsonl")
    config["paths"]["users"] = str(tmp_path / "users.parquet")
    return config


def test_compare_uses_only_window_after_as_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    models = tmp_path / "models"
    _version(models, "two_tower", 6, current=True)
    _version(models, "two_tower", 7, cutoff=T0)
    _events([
        ("U1", "purchase", "P1", -5),  # as_of 전: 평가에 쓰지 않는다
        ("U2", "purchase", "P2", 3),
        ("U3", "purchase", "P3", 4),
        ("U4", "purchase", "P4", 90),  # until 뒤
        ("U9", "purchase", "P9", 5),  # users 파일에 없는 사용자
    ]).to_parquet(config["paths"]["events"])  # fmt: skip
    pd.DataFrame({"user_id": ["U1", "U2", "U3", "U4"]}).to_parquet(config["paths"]["users"])
    seen: list[tuple[str, dict[str, int], datetime, list[str]]] = []

    def fake_side(config: dict[str, Any], name: str, versions: dict[str, int],
                  events: pd.DataFrame, as_of: datetime, users: list[str],
                  truth: dict[str, set[str]]) -> SideResult:  # fmt: skip
        seen.append((name, dict(versions), as_of, list(users)))
        hits = [1.0, 1.0] if name == "challenger" else [0.0, 0.0]
        metrics = {"hitrate_at_50": sum(hits) / 2, "ndcg_at_50": 0.1, "coverage": 0.2,
                   "recall_at_50": 0.3}  # fmt: skip
        return SideResult(name, dict(versions), metrics, hits, [0.1, 0.1])  # type: ignore[arg-type]

    monkeypatch.setattr(ct, "evaluate_side", fake_side)
    report = ct.compare(config, {"two_tower": 7}, until=T0 + timedelta(hours=1))

    assert report["as_of"] == T0.isoformat() and report["n_users"] == 2
    assert [s[0] for s in seen] == ["champion", "challenger"]
    assert seen[0][1] == {"two_tower": 6} and seen[1][1] == {"two_tower": 7}
    assert seen[0][3] == ["U2", "U3"]
    assert report["paired_diff"]["hitrate_at_50"]["verdict"] == "better"
    assert report["paired_diff"]["ndcg_at_50"]["verdict"] == "no_difference"
    assert "| hitrate_at_50 | 0.0000 | 1.0000 | +1.0000 |" in to_markdown(report)


def test_compare_rejects_same_versions_and_empty_window(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _version(tmp_path / "models", "two_tower", 6, current=True)
    _version(tmp_path / "models", "two_tower", 7, cutoff=T0)
    _events([("U1", "purchase", "P1", -5)]).to_parquet(config["paths"]["events"])
    with pytest.raises(ValueError, match="같다"):
        ct.compare(config, {"two_tower": 6})
    with pytest.raises(ValueError, match="구매한 사용자가 없다"):
        ct.compare(config, {"two_tower": 7})
    with pytest.raises(ValueError, match="CURRENT가 없는"):
        ct.compare(config, {"deepfm": 2})

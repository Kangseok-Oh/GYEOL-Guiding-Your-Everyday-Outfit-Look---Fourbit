from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import DEFAULT_CONFIG_PATH, get_config
from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    RETRAIN_REQUEST_DIR,
    ModelMeta,
    ModelName,
    RetrainRequest,
    TrainingData,
    version_dir,
)
from src.pipeline.monitor.__main__ import main
from src.pipeline.monitor.registry import read_current
from src.pipeline.monitor.trigger import RetrainTrigger, parse_metrics

KST = ZoneInfo("Asia/Seoul")
TRAINED_UNTIL = datetime(2026, 11, 1, tzinfo=KST)
NOW = datetime(2026, 11, 4, 12, tzinfo=KST)


def _publish(models_dir: Path, model: ModelName, version: int, with_meta: bool = True) -> None:
    path = version_dir(models_dir, model, version)
    path.mkdir(parents=True)
    if with_meta:
        meta = ModelMeta(
            model=model,
            version=version,
            created_at=TRAINED_UNTIL + timedelta(hours=1),
            data=TrainingData(train_end=TRAINED_UNTIL, valid_end=TRAINED_UNTIL, n_events=100),
            metrics={},
            params={},
        )
        (path / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    (models_dir / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")


def _events(path: Path, n_before: int, n_after: int) -> Path:
    stamps = [TRAINED_UNTIL - timedelta(minutes=i + 1) for i in range(n_before)]
    stamps += [TRAINED_UNTIL + timedelta(minutes=i) for i in range(n_after)]
    pd.DataFrame({"timestamp": pd.Series(stamps, dtype="datetime64[ns, Asia/Seoul]")}).to_parquet(
        path
    )
    return path


def _trigger(tmp_path: Path, n_after: int, threshold: int = 10) -> RetrainTrigger:
    return RetrainTrigger(
        models_dir=tmp_path / "models",
        events_path=_events(tmp_path / "events.parquet", n_before=50, n_after=n_after),
        new_log_threshold=threshold,
        metric_thresholds={"hitrate_at_50": 0.20},
    )


def _requests(tmp_path: Path) -> list[RetrainRequest]:
    directory = tmp_path / "models" / RETRAIN_REQUEST_DIR
    return [
        RetrainRequest.model_validate_json(p.read_text()) for p in sorted(directory.glob("*.json"))
    ]


def test_read_current_skips_missing_or_incomplete_versions(tmp_path: Path) -> None:
    models = tmp_path / "models"
    assert read_current(models, "two_tower") is None
    _publish(models, "deepfm", 2, with_meta=False)
    assert read_current(models, "deepfm") is None
    _publish(models, "two_tower", 3)
    current = read_current(models, "two_tower")
    assert current is not None and current.meta.version == 3 and current.path.name == "v3"


def test_new_logs_over_threshold_write_request(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    _publish(tmp_path / "models", "deepfm", 1)
    report = _trigger(tmp_path, n_after=12).check(NOW)

    assert report.new_log_counts == {
        "two_tower": 12,
        "deepfm": 12,
    }  # 학습 기간 이벤트 50건은 빼고 센다
    assert report.request is not None and report.request_path is not None
    assert report.request_path.parent == tmp_path / "models" / RETRAIN_REQUEST_DIR
    [request] = _requests(tmp_path)
    assert request.reason == "new_logs" and request.new_log_count == 12
    assert set(request.models) == {"two_tower", "deepfm"}


def test_below_threshold_writes_nothing(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    report = _trigger(tmp_path, n_after=9).check(NOW)
    assert report.request is None and _requests(tmp_path) == []


def test_pending_request_is_not_duplicated_until_new_version(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    trigger = _trigger(tmp_path, n_after=12)
    assert trigger.check(NOW).request is not None
    assert trigger.check(NOW + timedelta(minutes=10)).request is None
    assert len(_requests(tmp_path)) == 1


def test_metric_drop_triggers_even_with_few_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    report = _trigger(tmp_path, n_after=0).check(NOW, {"hitrate_at_50": 0.18, "ctr": 0.05})
    assert report.degraded == ["hitrate_at_50"]
    assert report.request is not None and report.request.reason == "metric_drop"
    assert report.request.metrics == {"hitrate_at_50": 0.18, "ctr": 0.05}
    assert "성능 저하 감지" in caplog.text


def test_metric_at_threshold_is_not_degraded(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    report = _trigger(tmp_path, n_after=0).check(NOW, {"hitrate_at_50": 0.20})
    assert report.degraded == [] and report.request is None


def test_no_model_versions_skips_trigger(tmp_path: Path) -> None:
    report = _trigger(tmp_path, n_after=100).check(NOW)
    assert report.new_log_counts == {} and report.request is None


def test_from_config_uses_configured_thresholds(tmp_path: Path) -> None:
    config = get_config()
    config["paths"]["models_dir"] = str(tmp_path / "models")
    config["paths"]["events"] = str(tmp_path / "events.parquet")
    threshold = int(config["continuous_training"]["retrain_new_log_threshold"])
    _publish(tmp_path / "models", "two_tower", 1)
    _events(tmp_path / "events.parquet", n_before=0, n_after=threshold - 1)
    trigger = RetrainTrigger.from_config(config)
    assert trigger.check(NOW).request is None
    assert trigger.check(NOW, {"hitrate_at_50": 0.0}).request is not None


def test_parse_metrics() -> None:
    assert parse_metrics(["hitrate_at_50=0.18", "ctr = 0.05"]) == {
        "hitrate_at_50": 0.18,
        "ctr": 0.05,
    }
    with pytest.raises(ValueError, match="이름=값"):
        parse_metrics(["hitrate_at_50"])


def test_cli_runs_once_without_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    text = text.replace("models_dir: models", f"models_dir: {tmp_path / 'models'}")
    config_path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("GYEOL_CONFIG_PATH", str(config_path))
    assert main([]) == 0

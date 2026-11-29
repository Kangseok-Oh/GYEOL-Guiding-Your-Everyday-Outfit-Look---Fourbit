import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml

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
from src.pipeline.monitor.trigger import RetrainTrigger, data_end, parse_metrics
from src.pipeline.retrain.job import RESULT_DIR

KST = ZoneInfo("Asia/Seoul")
TRAINED_UNTIL = datetime(2026, 11, 1, tzinfo=KST)
NOW = datetime(2026, 11, 4, 12, tzinfo=KST)


def _publish(
    models_dir: Path,
    model: ModelName,
    version: int,
    with_meta: bool = True,
    created_at: datetime = TRAINED_UNTIL + timedelta(hours=1),
    params: dict[str, object] | None = None,
) -> None:
    path = version_dir(models_dir, model, version)
    path.mkdir(parents=True)
    if with_meta:
        meta = ModelMeta(
            model=model,
            version=version,
            created_at=created_at,
            data=TrainingData(train_end=TRAINED_UNTIL, valid_end=TRAINED_UNTIL, n_events=100),
            metrics={},
            params=params or {},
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


def _result(tmp_path: Path, request_path: Path, models: list[dict[str, object]]) -> None:
    """재학습 job 결과 파일 (src/pipeline/retrain/job.py JobResult 형식 중 트리거가 읽는 부분)."""
    path = tmp_path / "models" / RESULT_DIR / request_path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "succeeded", "models": models}), encoding="utf-8")


def test_unprocessed_request_stays_pending_even_if_older_than_model(tmp_path: Path) -> None:
    # 시뮬레이션 시각(2019)으로 요청하고 모델은 실제 시각(2026)에 만들어져도 중복 요청하지 않는다
    _publish(tmp_path / "models", "two_tower", 1, created_at=datetime(2026, 11, 28, tzinfo=KST))
    trigger = _trigger(tmp_path, n_after=12)
    assert trigger.check(NOW).request is not None  # NOW(2026-11-04) < created_at
    assert trigger.check(NOW + timedelta(minutes=10)).request is None
    assert len(_requests(tmp_path)) == 1


def test_published_version_waits_for_activation(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    trigger = _trigger(tmp_path, n_after=12)
    report = trigger.check(NOW)
    assert report.request_path is not None
    _result(tmp_path, report.request_path,
            [{"model": "two_tower", "status": "published", "version": 2}])  # fmt: skip
    _publish(tmp_path / "models", "two_tower", 2)
    (tmp_path / "models" / "two_tower" / CURRENT_FILE).write_text("v1\n", encoding="utf-8")
    assert trigger.check(NOW + timedelta(minutes=10)).request is None  # v2 활성화 대기


def test_rejected_version_releases_pending(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    trigger = _trigger(tmp_path, n_after=12)
    report = trigger.check(NOW)
    assert report.request_path is not None
    _result(tmp_path, report.request_path,
            [{"model": "two_tower", "status": "published", "version": 2}])  # fmt: skip
    v2 = version_dir(tmp_path / "models", "two_tower", 2)
    v2.mkdir(parents=True)
    (v2 / META_FILE).write_text("{}", encoding="utf-8")
    assert trigger.check(NOW + timedelta(minutes=10)).request is None  # 활성화 대기
    v2.rename(tmp_path / "rejected_v2")  # D가 쓰지 않기로 함
    assert trigger.check(NOW + timedelta(minutes=20)).request is not None


def test_failed_or_activated_result_is_not_pending(tmp_path: Path) -> None:
    _publish(tmp_path / "models", "two_tower", 1)
    _publish(tmp_path / "models", "deepfm", 1)
    trigger = _trigger(tmp_path, n_after=12)
    report = trigger.check(NOW)
    assert report.request_path is not None
    _result(tmp_path, report.request_path, [
        {"model": "two_tower", "status": "failed", "version": None},
        {"model": "deepfm", "status": "published", "version": 1},  # 이미 CURRENT
    ])  # fmt: skip
    again = trigger.check(NOW + timedelta(minutes=10)).request
    assert again is not None and set(again.models) == {"two_tower", "deepfm"}


def test_new_logs_are_counted_from_retrain_cutoff(tmp_path: Path) -> None:
    cutoff = TRAINED_UNTIL + timedelta(minutes=8)  # 그 전 이벤트는 재학습 구간에 들어갔다
    _publish(tmp_path / "models", "two_tower", 1)
    _publish(tmp_path / "models", "deepfm", 1)
    (tmp_path / "models" / "two_tower" / "v1").rename(tmp_path / "models" / "two_tower" / "old")
    _publish(tmp_path / "models", "two_tower", 2,
             params={"retrain": {"cutoff": str(cutoff), "parent_version": 1}})  # fmt: skip
    report = _trigger(tmp_path, n_after=12).check(NOW)
    assert report.new_log_counts == {"two_tower": 4, "deepfm": 12}
    assert report.request is not None and report.request.models == ["deepfm"]


def test_data_end_rejects_naive_cutoff() -> None:
    meta = ModelMeta(
        model="two_tower", version=2, created_at=NOW,
        data=TrainingData(train_end=TRAINED_UNTIL, valid_end=TRAINED_UNTIL, n_events=1),
        metrics={}, params={"retrain": {"cutoff": "2019-10-01 00:00:00"}},
    )  # fmt: skip
    with pytest.raises(ValueError, match="시간대"):
        data_end(meta)


def test_log_now_is_capped_at_last_event(tmp_path: Path) -> None:
    trigger = _trigger(tmp_path, n_after=3)
    last = TRAINED_UNTIL + timedelta(minutes=2)
    assert trigger.log_now(NOW) == last + timedelta(microseconds=1)
    assert trigger.log_now(TRAINED_UNTIL) == TRAINED_UNTIL
    empty = RetrainTrigger(tmp_path / "models", tmp_path / "missing.parquet", 10, {})
    assert empty.log_now(NOW) == NOW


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


def test_cli_requests_at_log_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = get_config()
    config["paths"]["models_dir"] = str(tmp_path / "models")
    config["paths"]["events"] = str(tmp_path / "events.parquet")
    config["paths"]["live_events"] = str(tmp_path / "live.jsonl")
    _publish(tmp_path / "models", "two_tower", 1)
    threshold = int(config["continuous_training"]["retrain_new_log_threshold"])
    _events(tmp_path / "events.parquet", n_before=0, n_after=threshold)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("GYEOL_CONFIG_PATH", str(config_path))
    assert main([]) == 0
    [request] = _requests(tmp_path)
    last = TRAINED_UNTIL + timedelta(minutes=threshold - 1)
    assert request.triggered_at == last + timedelta(microseconds=1)  # 실제 시각이 아니다


def test_cli_every_survives_a_failed_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """반복 실행 중 한 번 실패해도 멈추지 않고 다음 주기에 다시 확인한다 (compose monitor)."""
    config_path = tmp_path / "config.yaml"
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    config_path.write_text(text.replace("models_dir: models", f"models_dir: {tmp_path / 'models'}"),
                           encoding="utf-8")  # fmt: skip
    monkeypatch.setenv("GYEOL_CONFIG_PATH", str(config_path))
    calls: list[int] = []

    def flaky_check(self: RetrainTrigger, now: datetime, metrics: object = None) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("로그를 읽는 중 실패")
        if len(calls) == 2:
            raise KeyboardInterrupt  # 두 번째 주기까지 돌았으면 테스트를 끝낸다

    monkeypatch.setattr(RetrainTrigger, "check", flaky_check)
    monkeypatch.setattr("src.pipeline.monitor.__main__.time.sleep", lambda s: None)
    with pytest.raises(KeyboardInterrupt):
        main(["--every", "1"])
    assert len(calls) == 2

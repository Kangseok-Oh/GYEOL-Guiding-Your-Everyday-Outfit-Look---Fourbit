"""CT retrain job control logic (src/pipeline/retrain/job.py) with a fake step runner.

The real trainers / Part A scripts / validation are exercised by the isolated smoke test
(docs: decisions.md "CT 재학습 job"); here every subprocess step is simulated. The CT split
itself (ct_split.py) runs for real on synthetic events (decisions.md "CT 학습 구간").
"""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml

from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    RETRAIN_REQUEST_DIR,
    ModelMeta,
    ModelName,
    RetrainRequest,
    TrainingData,
)
from src.pipeline.retrain.job import (
    QUALITY_NOTE,
    JobBusyError,
    JobOptions,
    RequestConflictError,
    RetrainJob,
    fingerprint,
    next_version,
    publish_dir,
    training_window,
)

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, tzinfo=KST)
CUTOFF = T0 + timedelta(days=30)
EVENT_COLUMNS = [
    "event_id",
    "user_id",
    "session_id",
    "event_type",
    "product_id",
    "query",
    "position",
    "timestamp",
]


def _meta(model: ModelName, version: int, end: datetime) -> ModelMeta:
    return ModelMeta(
        model=model,
        version=version,
        created_at=end + timedelta(hours=1),
        data=TrainingData(train_end=end, valid_end=end, n_events=10),
        metrics={},
        params={
            "epochs": 3,
            "train": {"embedding_dim": 32},
            "aux_cell_weight": 1.0,
            "item_stats": {"feature_set": "ctr"},
        },
    )


def _publish(models: Path, model: ModelName, version: int, current: bool = True) -> None:
    vdir = models / model / f"v{version}"
    vdir.mkdir(parents=True)
    (vdir / "weights.bin").write_bytes(b"parent")
    (vdir / META_FILE).write_text(_meta(model, version, T0).model_dump_json(), encoding="utf-8")
    if current:
        (models / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")


TYPES = ("impression", "view", "purchase")
THRESHOLD = 1000  # continuous_training.retrain_new_log_threshold in the fixture config


def _events(n: int, start: datetime, prefix: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [f"E{prefix}{i:06d}" for i in range(n)],
            "user_id": "U1",
            "session_id": "S1",
            "event_type": [TYPES[i % 3] for i in range(n)],
            "product_id": "P1",
            "query": None,
            "position": float("nan"),
            "timestamp": pd.Series(
                [start + timedelta(hours=i) for i in range(n)], dtype="datetime64[ns, Asia/Seoul]"
            ),
        }
    )[EVENT_COLUMNS]


class FakeSteps:
    """Simulates Part A scripts, the trainers and validation; records every call."""

    def __init__(self, fail: Sequence[str] = (), invalid: Sequence[str] = ()) -> None:
        self.calls: list[str] = []
        self.fail, self.invalid = set(fail), set(invalid)

    def __call__(self, argv: Sequence[str], config_path: Path, log_path: Path) -> None:
        self.calls.append(argv[0])
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data = Path(cfg["paths"]["splits_dir"])
        split = json.loads((data / "meta.json").read_text(encoding="utf-8"))  # job's CT split
        if argv[0] == "scripts.build_ranking_samples" and "ranking" in self.fail:
            raise RuntimeError("train 구간에 노출이 없습니다")
        if argv[0] == "scripts.generate_two_tower_data":
            (data / "two_tower_train.parquet").write_bytes(b"tt")
            return
        model = {
            "src.recommendation.session.train": "session_gru",
            "src.recommendation.ranking.train_v3": "deepfm",
            "src.recommendation.candidate.package_v2": "two_tower",
        }.get(argv[0])
        if model is not None:
            if model in self.fail:
                raise RuntimeError(f"{model} trainer crashed")
            staging = (
                Path(cfg["paths"]["models_dir"])
                if model == "two_tower"
                else Path(argv[argv.index("--models-dir") + 1])
            )
            version = int(argv[argv.index("--version") + 1])
            vdir = staging / model / f"v{version}"
            vdir.mkdir(parents=True)
            (vdir / "weights.bin").write_bytes(b"new")
            meta = _meta(model, version, T0).model_copy(  # type: ignore[arg-type]
                update={
                    "data": TrainingData(
                        train_end=split["train_end"], valid_end=split["valid_end"], n_events=1
                    )
                }
            )
            (vdir / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
        if argv[0] == "src.pipeline.retrain.validate":
            report_path = Path(argv[argv.index("--report") + 1])
            new = [a.split("=")[0] for a in argv[argv.index("--new") :] if "=" in a]
            report = {
                "models": {
                    m: {
                        "ok": m not in self.invalid,
                        "summary": "ok",
                        "error": "loader: broken" if m in self.invalid else None,
                    }
                    for m in new
                }
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    models = tmp_path / "models"
    for model, version in (("two_tower", 6), ("deepfm", 3), ("session_gru", 2)):
        _publish(models, model, version)  # type: ignore[arg-type]
    (models / "deepfm" / "v5").mkdir()  # an incomplete / reserved number is never reused
    events = pd.concat(
        [_events(50, T0 - timedelta(days=5)), _events(40, T0 + timedelta(days=1), 2)]
    )
    events.to_parquet(tmp_path / "events.parquet", index=False)
    live = tmp_path / "live.jsonl"
    rows = _events(5, CUTOFF - timedelta(hours=10), 3).to_dict("records")
    rows += [{**rows[0]}]  # duplicate event_id
    rows += _events(3, CUTOFF + timedelta(hours=1), 4).to_dict("records")  # after the cutoff
    live.write_text(
        "".join(
            json.dumps({**r, "timestamp": r["timestamp"].isoformat(), "position": None}) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"product_id": ["P1"]}).to_parquet(tmp_path / "products.parquet")
    pd.DataFrame({"user_id": ["U1"]}).to_parquet(tmp_path / "users.parquet")
    config = {
        "seed": 42,
        "data": {"split": {"train": 0.8, "valid": 0.1, "test": 0.1}},
        "continuous_training": {"retrain_new_log_threshold": THRESHOLD},
        "paths": {
            "models_dir": str(models),
            "events": str(tmp_path / "events.parquet"),
            "live_events": str(live),
            "products": str(tmp_path / "products.parquet"),
            "users": str(tmp_path / "users.parquet"),
        },
    }
    request = RetrainRequest(
        models=["two_tower", "deepfm", "session_gru"],
        reason="new_logs",
        triggered_at=CUTOFF,
        new_log_count=45,
    )
    path = models / RETRAIN_REQUEST_DIR / "20191031T000000000000.json"
    path.parent.mkdir(parents=True)
    path.write_text(request.model_dump_json(), encoding="utf-8")
    return {"config": config, "models": models, "request": path}


def _current(models: Path) -> dict[str, str]:
    return {
        m: (models / m / CURRENT_FILE).read_text() for m in ("two_tower", "deepfm", "session_gru")
    }


def test_window_cutoff_dedupe_and_fingerprint(env: dict[str, Any]) -> None:
    window = training_window(env["config"], CUTOFF)
    assert len(window) == 50 + 40 + 5  # live duplicate and post-cutoff events dropped
    assert window["timestamp"].is_monotonic_increasing and window["event_id"].is_unique
    assert (window["timestamp"] < CUTOFF).all()
    assert fingerprint(window) == fingerprint(training_window(env["config"], CUTOFF))
    assert fingerprint(window) != fingerprint(
        training_window(env["config"], CUTOFF - timedelta(days=1))
    )


def test_success_publishes_new_versions_and_never_touches_current(env: dict[str, Any]) -> None:
    before = _current(env["models"])
    steps = FakeSteps()
    result = RetrainJob(env["config"], JobOptions(), run=steps).run_request(env["request"])
    assert result.status == "succeeded"
    versions = {m.model: m.version for m in result.models}
    assert versions == {"two_tower": 7, "deepfm": 6, "session_gru": 3}
    assert _current(env["models"]) == before
    assert (env["models"] / "deepfm" / "v3" / "weights.bin").read_bytes() == b"parent"
    meta = ModelMeta.model_validate_json(
        (env["models"] / "deepfm" / "v6" / META_FILE).read_text(encoding="utf-8")
    )
    assert meta.parent_version == 3
    retrain = meta.params["retrain"]
    assert isinstance(retrain, dict)
    assert retrain["data_fingerprint_sha256"] == result.data["fingerprint_sha256"]
    assert retrain["new_events_since_parent"] == 40 + 5 and retrain["epochs"] == 3
    assert all(m.sha256 for m in result.models)
    assert steps.calls[:2] == [  # the CT split replaces scripts.build_splits
        "scripts.build_ranking_samples",
        "scripts.generate_two_tower_data",
    ]
    saved = json.loads(
        (env["models"] / "_retrain/results" / f"{env['request'].stem}.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved["status"] == "succeeded"
    assert not (env["models"] / "_retrain/work" / env["request"].stem / "staging").exists()


def test_failed_model_is_not_published_others_are(env: dict[str, Any]) -> None:
    before = _current(env["models"])
    result = RetrainJob(env["config"], JobOptions(), run=FakeSteps(fail=["deepfm"])).run_request(
        env["request"]
    )
    status = {m.model: m.status for m in result.models}
    assert result.status == "partial" and status["deepfm"] == "failed"
    assert not (env["models"] / "deepfm" / "v6").exists()
    assert (env["models"] / "session_gru" / "v3").exists()
    assert _current(env["models"]) == before
    # duplicate request is skipped; --retry re-runs only the failed model
    again = RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(env["request"])
    assert again.status == "skipped"
    retry = RetrainJob(env["config"], JobOptions(retry=True), run=FakeSteps()).run_request(
        env["request"]
    )
    published = {m.model: m.version for m in retry.models if m.status == "published"}
    assert published == {"deepfm": 6, "two_tower": 7, "session_gru": 3}
    carried = {m.model for m in retry.models if m.reason == "published in an earlier attempt"}
    assert carried == {"two_tower", "session_gru"}  # earlier record (version, hashes) kept
    assert all(m.sha256 for m in retry.models)
    assert retry.status == "succeeded" and _current(env["models"]) == before


def test_validation_failure_publishes_nothing(env: dict[str, Any]) -> None:
    result = RetrainJob(
        env["config"], JobOptions(), run=FakeSteps(invalid=["two_tower"])
    ).run_request(env["request"])
    status = {m.model: m.status for m in result.models}
    assert status["two_tower"] == "failed" and "loader: broken" in str(
        next(m.reason for m in result.models if m.model == "two_tower")
    )
    assert not (env["models"] / "two_tower" / "v7").exists()
    assert status["deepfm"] == "published"


def test_data_preparation_failure_and_lock(env: dict[str, Any]) -> None:
    before = _current(env["models"])
    result = RetrainJob(env["config"], JobOptions(), run=FakeSteps(fail=["ranking"])).run_request(
        env["request"]
    )
    assert result.status == "failed" and "노출이 없습니다" in str(result.reason)
    assert next_version(env["models"], "deepfm") == 6  # nothing published
    assert _current(env["models"]) == before
    lock = env["models"] / "_retrain" / "job.lock"
    lock.write_text("pid=1 request=other\n", encoding="utf-8")
    with pytest.raises(JobBusyError):
        RetrainJob(env["config"], JobOptions(retry=True), run=FakeSteps()).run_request(
            env["request"]
        )
    assert lock.exists()  # the other job's lock is left alone


def test_models_without_current_are_skipped(env: dict[str, Any]) -> None:
    for model in ("two_tower", "deepfm", "session_gru"):
        (env["models"] / model / CURRENT_FILE).unlink()
    steps = FakeSteps()
    result = RetrainJob(env["config"], JobOptions(), run=steps).run_request(env["request"])
    assert result.status == "skipped" and steps.calls == []


def test_pending_lists_requests_without_results(env: dict[str, Any]) -> None:
    job = RetrainJob(env["config"], JobOptions(), run=FakeSteps())
    assert job.pending_requests() == [env["request"]]
    job.run_request(env["request"])
    assert job.pending_requests() == []


def test_fingerprint_covers_every_column_and_ignores_datetime_unit(env: dict[str, Any]) -> None:
    window = training_window(env["config"], CUTOFF)
    base = fingerprint(window)
    changed = window.copy()
    changed.loc[3, "product_id"] = "P2"  # same event_id and timestamp, different content
    assert fingerprint(changed) != base
    as_us = window.copy()
    as_us["timestamp"] = as_us["timestamp"].dt.as_unit("us").dt.tz_convert("UTC")
    assert fingerprint(as_us) == base


def test_changed_request_file_is_refused(env: dict[str, Any]) -> None:
    RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(env["request"])
    result_path = env["models"] / "_retrain/results" / f"{env['request'].stem}.json"
    saved = result_path.read_text(encoding="utf-8")
    edited = RetrainRequest(models=["deepfm"], reason="manual", triggered_at=CUTOFF)
    env["request"].write_text(edited.model_dump_json(), encoding="utf-8")
    with pytest.raises(RequestConflictError):
        RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(env["request"])
    assert result_path.read_text(encoding="utf-8") == saved


def test_retry_refuses_a_changed_training_window(env: dict[str, Any]) -> None:
    first = RetrainJob(env["config"], JobOptions(), run=FakeSteps(fail=["deepfm"]))
    assert first.run_request(env["request"]).status == "partial"
    late = _events(1, CUTOFF - timedelta(minutes=5), 7)  # arrives after the first attempt
    with Path(env["config"]["paths"]["live_events"]).open("a", encoding="utf-8") as f:
        row = late.to_dict("records")[0]
        f.write(json.dumps({**row, "timestamp": row["timestamp"].isoformat(), "position": None}))
        f.write("\n")
    retry = RetrainJob(env["config"], JobOptions(retry=True), run=FakeSteps()).run_request(
        env["request"]
    )
    assert "window changed" in str(retry.reason)
    assert not (env["models"] / "deepfm" / "v6").exists()
    kept = {m.model: m.version for m in retry.models if m.status == "published"}
    assert kept == {"two_tower": 7, "session_gru": 3}  # earlier publications still recorded


def test_publish_reserves_the_number_atomically_and_writes_meta_last(tmp_path: Path) -> None:
    source = tmp_path / "staging" / "deepfm" / "v6"
    source.mkdir(parents=True)
    (source / "tensors.npz").write_bytes(b"t")
    (source / META_FILE).write_text("{}", encoding="utf-8")
    taken = tmp_path / "models" / "deepfm" / "v6"
    taken.mkdir(parents=True)  # another writer reserved v6 first
    with pytest.raises(FileExistsError):
        publish_dir(source, taken)
    assert (source / META_FILE).exists() and not any(taken.iterdir())
    target = tmp_path / "models" / "deepfm" / "v7"
    publish_dir(source, target)
    assert sorted(p.name for p in target.iterdir()) == [META_FILE, "tensors.npz"]
    assert not source.exists()


def test_result_records_combination_smoke_flag_and_quality_note(env: dict[str, Any]) -> None:
    class Combo(FakeSteps):
        def __call__(self, argv: Sequence[str], config_path: Path, log_path: Path) -> None:
            super().__call__(argv, config_path, log_path)
            if argv[0] == "src.pipeline.retrain.validate":
                path = Path(argv[argv.index("--report") + 1])
                report = json.loads(path.read_text(encoding="utf-8"))
                report["modelset_versions"] = {"session_gru": 3, "two_tower": 7, "deepfm": 6}
                path.write_text(json.dumps(report), encoding="utf-8")

    result = RetrainJob(env["config"], JobOptions(epochs={"deepfm": 1}), run=Combo()).run_request(
        env["request"]
    )
    assert result.validated_combination == {"session_gru": 3, "two_tower": 7, "deepfm": 6}
    assert result.smoke_test and QUALITY_NOTE in result.notes
    meta = ModelMeta.model_validate_json(
        (env["models"] / "deepfm" / "v6" / META_FILE).read_text(encoding="utf-8")
    )
    retrain = meta.params["retrain"]
    assert isinstance(retrain, dict) and retrain["smoke_test"] is True


# --------------------------------------------------------------------------- CT window
# decisions.md "CT 학습 구간": new logs since the parents' data end (T0) are 40 batch + 5
# live events; threshold 1000 > 45, so the CT split is 8:1:1 of the new logs: 36 new
# events train, 4 valid, 5 test. All 50 older events train.


def _new_meta(env: dict[str, Any], model: ModelName, version: int) -> ModelMeta:
    path = env["models"] / model / f"v{version}" / META_FILE
    return ModelMeta.model_validate_json(path.read_text(encoding="utf-8"))


def test_ct_window_trains_on_new_logs_and_records_data_ends(env: dict[str, Any]) -> None:
    before = _current(env["models"])
    steps = FakeSteps()
    result = RetrainJob(env["config"], JobOptions(keep_work=True), run=steps).run_request(
        env["request"]
    )
    assert result.status == "succeeded" and _current(env["models"]) == before
    ct = result.data["ct_split"]
    assert ct["new_events"] == {"train": 36, "valid": 4, "test": 5}
    assert ct["n"] == {"train": 86, "valid": 4, "test": 5}
    assert ct["new_events_untrained"] == 9
    window = training_window(env["config"], CUTOFF)
    train_end = pd.Timestamp(ct["train_data_end"])
    assert train_end == window["timestamp"].iloc[50 + 36]  # first event not trained on
    assert pd.Timestamp(ct["observed_watermark"]) == window["timestamp"].max() < CUTOFF
    data = env["models"] / "_retrain/work" / env["request"].stem / "data"
    train = pd.read_parquet(data / "train.parquet")
    valid = pd.read_parquet(data / "valid.parquet")
    assert (train["timestamp"] >= T0).sum() == 36 and train["timestamp"].max() < train_end
    assert valid["timestamp"].min() >= train_end
    assert valid["timestamp"].max() < pd.Timestamp(ct["valid_data_end"])
    for model, version in (("two_tower", 7), ("deepfm", 6), ("session_gru", 3)):
        meta = _new_meta(env, model, version)  # type: ignore[arg-type]
        retrain = meta.params["retrain"]
        assert isinstance(retrain, dict)
        assert pd.Timestamp(meta.data.train_end) == train_end
        assert retrain["request_cutoff"] == CUTOFF.isoformat()
        assert retrain["triggered_at"] == str(CUTOFF)
        assert pd.Timestamp(retrain["cutoff"]) == pd.Timestamp(retrain["train_data_end"])
        assert pd.Timestamp(retrain["cutoff"]) == train_end < CUTOFF
        assert retrain["valid_data_end"] == ct["valid_data_end"]
        assert retrain["observed_watermark"] == ct["observed_watermark"]
        assert retrain["new_events_trained"] == 36 and retrain["new_events_untrained"] == 9


def test_next_trigger_counts_the_untrained_tail(env: dict[str, Any]) -> None:
    """After D activates the new versions, the valid/test tail is new logs again."""
    from src.pipeline.monitor.trigger import RetrainTrigger, data_end

    RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(env["request"])
    for model, version in (("two_tower", 7), ("deepfm", 6), ("session_gru", 3)):
        (env["models"] / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")
    meta = _new_meta(env, "deepfm", 6)
    assert data_end(meta) == meta.data.train_end
    paths = env["config"]["paths"]
    trigger = RetrainTrigger(
        models_dir=env["models"],
        events_path=Path(paths["events"]),
        live_events_path=Path(paths["live_events"]),
        new_log_threshold=THRESHOLD,
        metric_thresholds={},
    )
    report = trigger.check(CUTOFF + timedelta(hours=5))
    # 9 untrained tail events + 3 live events after the request cutoff (the old rule,
    # counting from the request time, gave 3). D counts rows: +1 for the fixture's
    # duplicated live event_id, which the job itself de-duplicates.
    assert report.new_log_counts == {"two_tower": 13, "deepfm": 13, "session_gru": 13}
    assert report.request is None  # tail (< threshold) does not re-trigger by itself


def test_insufficient_new_logs_fails_without_publishing(env: dict[str, Any]) -> None:
    before = _current(env["models"])
    request = RetrainRequest(
        models=["deepfm"], reason="manual", triggered_at=T0 + timedelta(days=1, hours=2)
    )  # only 2 new events before this cutoff
    path = env["models"] / RETRAIN_REQUEST_DIR / "20191002T020000000000.json"
    path.write_text(request.model_dump_json(), encoding="utf-8")
    steps = FakeSteps()
    result = RetrainJob(env["config"], JobOptions(), run=steps).run_request(path)
    assert result.status == "failed" and "insufficient new logs" in str(result.reason)
    assert [m.status for m in result.models] == ["failed"] and steps.calls == []
    assert next_version(env["models"], "deepfm") == 6 and _current(env["models"]) == before


def test_model_without_required_events_fails_alone(env: dict[str, Any]) -> None:
    live = Path(env["config"]["paths"]["live_events"])
    rows = [json.loads(line) for line in live.read_text(encoding="utf-8").splitlines()]
    rows = [{**r, "event_type": "view"} for r in rows]  # the test part loses its purchase
    live.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = _current(env["models"])
    steps = FakeSteps()
    result = RetrainJob(env["config"], JobOptions(), run=steps).run_request(env["request"])
    status = {m.model: (m.status, m.reason) for m in result.models}
    assert result.status == "partial"
    assert status["two_tower"] == ("failed", "insufficient CT data: no purchase in test")
    assert status["deepfm"][0] == "published" and status["session_gru"][0] == "published"
    assert "scripts.generate_two_tower_data" not in steps.calls
    assert not (env["models"] / "two_tower" / "v7").exists()
    assert _current(env["models"]) == before


def test_ct_parent_new_logs_start_at_its_recorded_cutoff(env: dict[str, Any]) -> None:
    """A parent made by the CT job: new logs start at params.retrain.cutoff (D's rule)."""
    vdir = env["models"] / "deepfm" / "v3"
    meta = ModelMeta.model_validate_json((vdir / META_FILE).read_text(encoding="utf-8"))
    end = T0 + timedelta(days=1, hours=9)  # 9 of the 40 batch new events are older
    params = {**meta.params, "retrain": {"cutoff": end.isoformat()}}
    (vdir / META_FILE).write_text(
        meta.model_copy(update={"params": params}).model_dump_json(), encoding="utf-8"
    )
    request = RetrainRequest(models=["deepfm"], reason="new_logs", triggered_at=CUTOFF)
    path = env["models"] / RETRAIN_REQUEST_DIR / "20191031T000000000001.json"
    path.write_text(request.model_dump_json(), encoding="utf-8")
    result = RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(path)
    assert result.status == "succeeded"
    assert result.data["new_events_since_parent"] == 31 + 5
    assert result.data["ct_split"]["new_events"] == {"train": 28, "valid": 4, "test": 4}


def _append_live(env: dict[str, Any], events: pd.DataFrame) -> None:
    with Path(env["config"]["paths"]["live_events"]).open("a", encoding="utf-8") as f:
        for r in events.to_dict("records"):
            f.write(json.dumps({**r, "timestamp": r["timestamp"].isoformat(), "position": None}))
            f.write("\n")


def _activate(env: dict[str, Any], versions: dict[str, int]) -> None:
    for model, version in versions.items():
        (env["models"] / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")


def test_second_cycle_trains_the_held_back_tail(env: dict[str, Any]) -> None:
    first = RetrainJob(env["config"], JobOptions(), run=FakeSteps()).run_request(env["request"])
    end1 = pd.Timestamp(first.data["ct_split"]["train_data_end"])
    window1 = training_window(env["config"], CUTOFF)
    held_back = set(window1.loc[window1["timestamp"] >= end1, "event_id"])
    assert len(held_back) == 9
    _activate(env, {"two_tower": 7, "deepfm": 6, "session_gru": 3})
    _append_live(env, _events(20, CUTOFF + timedelta(hours=5), 5))
    cutoff2 = CUTOFF + timedelta(days=2)
    request = RetrainRequest(
        models=["two_tower", "deepfm", "session_gru"], reason="new_logs", triggered_at=cutoff2
    )
    path = env["models"] / RETRAIN_REQUEST_DIR / "20191102T000000000000.json"
    path.write_text(request.model_dump_json(), encoding="utf-8")
    second = RetrainJob(env["config"], JobOptions(keep_work=True), run=FakeSteps()).run_request(
        path
    )
    assert second.status == "succeeded"
    assert pd.Timestamp(second.data["parent_data_end"]) == end1  # parents' cutoff = train_end
    assert second.data["new_events_since_parent"] == 9 + 3 + 20
    train = pd.read_parquet(env["models"] / "_retrain/work" / path.stem / "data/train.parquet")
    assert held_back <= set(train["event_id"])  # the first cycle's tail is trained now
    end2 = pd.Timestamp(second.data["ct_split"]["train_data_end"])
    assert end1 < end2 < cutoff2 and train["timestamp"].max() < end2
    assert {m.model: m.version for m in second.models} == {
        "two_tower": 8,
        "deepfm": 7,
        "session_gru": 4,
    }
    assert _new_meta(env, "deepfm", 7).parent_version == 6


def test_failed_model_keeps_its_data_end(env: dict[str, Any]) -> None:
    from src.pipeline.monitor.trigger import RetrainTrigger, data_end

    result = RetrainJob(env["config"], JobOptions(), run=FakeSteps(fail=["deepfm"])).run_request(
        env["request"]
    )
    assert result.status == "partial"
    assert not (env["models"] / "deepfm" / "v6").exists()
    _activate(env, result.validated_combination or {"two_tower": 7, "session_gru": 3})
    deepfm = ModelMeta.model_validate_json(
        (env["models"] / "deepfm" / "v3" / META_FILE).read_text(encoding="utf-8")
    )
    assert data_end(deepfm) == T0  # failed model: CURRENT and its data end unchanged
    paths = env["config"]["paths"]
    report = RetrainTrigger(
        models_dir=env["models"],
        events_path=Path(paths["events"]),
        live_events_path=Path(paths["live_events"]),
        new_log_threshold=THRESHOLD,
        metric_thresholds={},
    ).check(CUTOFF + timedelta(hours=5))
    # deepfm still counts every event since T0 (40 + 5 + 1 duplicate + 3 later); the
    # published models count only their untrained tail + later events
    assert report.new_log_counts == {"two_tower": 13, "deepfm": 49, "session_gru": 13}

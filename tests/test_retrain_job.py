"""CT retrain job control logic (src/pipeline/retrain/job.py) with a fake step runner.

The real trainers / Part A scripts / validation are exercised by the isolated smoke test
(docs: decisions.md "CT 재학습 job"); here every subprocess step is simulated.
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
    JobBusyError,
    JobOptions,
    RetrainJob,
    fingerprint,
    next_version,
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


def _events(n: int, start: datetime, prefix: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [f"E{prefix}{i:06d}" for i in range(n)],
            "user_id": "U1",
            "session_id": "S1",
            "event_type": "view",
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
        if argv[0] == "scripts.build_splits":
            if "split" in self.fail:
                raise RuntimeError("시간순 분할 중 빈 구간")
            end = CUTOFF - timedelta(days=2)
            meta = {
                "seed": 42,
                "train_end": end.isoformat(),
                "valid_end": end.isoformat(),
                "n_train": 1,
                "n_valid": 1,
                "n_test": 1,
            }
            (data / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (data / "train.parquet").write_bytes(b"train")
            return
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
            meta = _meta(model, version, CUTOFF - timedelta(days=2))  # type: ignore[arg-type]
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
        "paths": {
            "models_dir": str(models),
            "events": str(tmp_path / "events.parquet"),
            "live_events": str(live),
            "products": str(tmp_path / "products.parquet"),
            "users": str(tmp_path / "users.parquet"),
        }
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
    assert steps.calls[:3] == [
        "scripts.build_splits",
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
    assert published == {"deepfm": 6}
    assert _current(env["models"]) == before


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
    result = RetrainJob(env["config"], JobOptions(), run=FakeSteps(fail=["split"])).run_request(
        env["request"]
    )
    assert result.status == "failed" and "빈 구간" in str(result.reason)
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

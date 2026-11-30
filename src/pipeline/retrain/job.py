"""Continuous Training retrain job (Part C). Contract: src/contracts/model_registry.py.

D's CT trigger (src/pipeline/monitor/trigger.py) writes a RetrainRequest to
models/_retrain/requests/<time>.json. This job turns one request into NEW immutable model
versions; it never writes CURRENT (activation stays with D, decisions.md "모델 교체 방식").

Per request:
 1. Duplicate / concurrency guard: a result file models/_retrain/results/<request>.json
    means the request was handled (skip; --retry re-runs failed models). One job at a
    time via an exclusive lock file models/_retrain/job.lock.
 2. Training window = batch log + live log (read_events, the same reader as the trigger),
    events with timestamp < request.triggered_at only, de-duplicated by event_id, stable
    time order. Content fingerprint = sha256 over (event_id, timestamp).
 3. CT split (ct_split.py, decisions.md "CT 학습 구간"): NOT the offline 8:1:1 of the
    whole window (that kept every new event out of training). Part A's 8:1:1 rule is
    applied to the latest min(new logs, retrain_new_log_threshold) events since the
    parents' data end; everything before train_end - all older history and most new
    logs - is trained on, valid is a short later window for the one-time evaluation, the
    test part is unused. The split files (train/valid/test.parquet, SplitMeta meta.json)
    have build_splits' format; then Part A's scripts run unchanged in a job-local config
    (paths.events = the window, paths.splits_dir = the job's data dir):
    scripts.build_ranking_samples (DeepFM), scripts.generate_two_tower_data (Two-Tower).
    Too few new logs fail the job; a model whose event types are missing from a part
    (e.g. no purchase in valid) fails alone.
 4. Training with the existing trainers, unchanged, as subprocesses, with the recipe of
    the model's CURRENT version (epoch count, Two-Tower dim / aux weight, DeepFM item
    feature set) - no re-selection, no tuning:
      session_gru  src.recommendation.session.train final
      deepfm       src.recommendation.ranking.train_v3 final (item CTR snapshot recomputed
                   from the CT train events, frozen at its train_end)
      two_tower    src.recommendation.candidate.train_v2_holdout full + package_v2
    Output goes to a staging models dir; version = 1 + the highest existing version
    (never reuses a number, never overwrites).
 5. meta.json gets parent_version and params.retrain (request, request_cutoff,
    train_data_end, valid_data_end, observed_watermark, data fingerprint, split, source
    commit, config sha256, recipe). params.retrain.cutoff - the data end D's trigger
    counts new logs from and D's comparison uses as as_of - is train_data_end: events in
    the untrained valid / test tail stay new logs for the next round. Then every staged
    version is loaded through Part D's ModelSet with the production loaders (other
    models at their CURRENT version) and an end-to-end recommendation is run; only
    versions that pass are moved (os.replace) into models/<model>/v<N>. Checksums go
    to the result file.
 6. A failing model is not published and does not stop the others; CURRENT is untouched.

Which models: the ones listed in the request (D's trigger lists every model with a
CURRENT version whose new-log count reached the threshold, or all on metric_drop).
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from src.common.config import PROJECT_ROOT, get_path
from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    RETRAIN_REQUEST_DIR,
    ModelMeta,
    ModelName,
    RetrainRequest,
    parse_version,
)
from src.contracts.schemas import Event
from src.feature_store.event_log import read_events
from src.pipeline.monitor.registry import CurrentVersion, read_current

logger = logging.getLogger(__name__)

RETRAIN_DIR = "_retrain"
RESULT_DIR = f"{RETRAIN_DIR}/results"
WORK_DIR = f"{RETRAIN_DIR}/work"
LOCK_FILE = f"{RETRAIN_DIR}/job.lock"
EVENT_COLUMNS = list(Event.model_fields)
ModelStatus = Literal["published", "failed", "skipped"]
JobStatus = Literal["succeeded", "partial", "failed", "skipped"]


QUALITY_NOTE = (
    "Published means the version passed integrity, production-loader (ModelSet) and "
    "end-to-end serving checks. It is NOT evidence of better recommendation quality: "
    "meta.metrics come from the CT split's short valid window and are not compared "
    "with the CURRENT version. Activation is D's decision."
)
ACTIVATION_NOTE = (
    "CURRENT was not changed. If activating, activate the models of validated_combination "
    "together (that exact set was loaded and served end to end); a partial result was "
    "validated with the failed models at their CURRENT version."
)


class JobBusyError(RuntimeError):
    """Another retrain job holds the lock."""


class RequestConflictError(RuntimeError):
    """A request file with this name was already handled but its content changed."""


@dataclass
class ModelOutcome:
    model: ModelName
    status: ModelStatus
    parent_version: int | None = None
    version: int | None = None
    reason: str | None = None
    sha256: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class JobResult:
    request: str
    status: JobStatus
    reason: str | None = None
    request_sha256: str = ""
    smoke_test: bool = False  # epochs overridden: never a release candidate
    validated_combination: dict[str, int | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=lambda: [QUALITY_NOTE, ACTIVATION_NOTE])
    cutoff: str | None = None  # the request's cutoff (triggered_at); data ends: data.ct_split
    data: dict[str, Any] = field(default_factory=dict)
    models: list[ModelOutcome] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""

    def to_json(self) -> str:
        payload = {**self.__dict__, "models": [m.__dict__ for m in self.models]}
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class JobOptions:
    retry: bool = False  # re-run models that failed in a previous attempt
    epochs: Mapping[str, int] = field(default_factory=dict)  # smoke tests only (recorded)
    keep_work: bool = False
    timeout_seconds: float | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _git_commit() -> str | None:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def existing_versions(models_dir: Path, model: ModelName) -> list[int]:
    root = models_dir / model
    out = []
    for p in root.glob("v*") if root.exists() else []:
        try:
            out.append(parse_version(p.name))
        except ValueError:
            continue
    return sorted(out)


def next_version(models_dir: Path, model: ModelName) -> int:
    """1 + highest existing version directory (complete or not): numbers are never reused."""
    return max(existing_versions(models_dir, model), default=0) + 1


# --------------------------------------------------------------------------- data window


def training_window(config: dict[str, Any], cutoff: datetime) -> pd.DataFrame:
    """Batch + live events strictly before cutoff, de-duplicated, stable time order."""
    events = read_events(get_path("events", config), get_path("live_events", config))
    if events is None:
        raise ValueError("No event log (paths.events / paths.live_events) to train on.")
    window = events.loc[events["timestamp"] < cutoff, EVENT_COLUMNS]
    window = window.drop_duplicates("event_id", keep="first")
    window = window.sort_values("timestamp", kind="stable").reset_index(drop=True)
    window["position"] = pd.to_numeric(window["position"]).astype("float64")
    return window


def fingerprint(window: pd.DataFrame) -> str:
    """sha256 of every Event column in window order (timestamps as UTC nanoseconds, so the
    value does not depend on the datetime unit or timezone the log was read with)."""
    canonical = window[EVENT_COLUMNS].copy()
    canonical["timestamp"] = canonical["timestamp"].dt.as_unit("ns").astype("int64")
    canonical["position"] = pd.to_numeric(canonical["position"]).astype("float64")
    text = canonical.to_csv(index=False, lineterminator="\n", na_rep="", float_format="%.17g")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- the job


class RetrainJob:
    def __init__(
        self,
        config: dict[str, Any],
        options: JobOptions | None = None,
        run: Callable[[Sequence[str], Path, Path], None] | None = None,
    ) -> None:
        self.config = config
        self.options = options or JobOptions()
        self.models_dir = get_path("models_dir", config)
        self._run = run or self._subprocess

    # ---- public entry points
    def run_request(self, request_path: Path) -> JobResult:
        raw = request_path.read_bytes()
        request = RetrainRequest.model_validate_json(raw)
        request_sha = hashlib.sha256(raw).hexdigest()
        name = request_path.stem
        result_path = self.models_dir / RESULT_DIR / f"{name}.json"
        # The duplicate check and the result write both happen under the lock, so two jobs
        # can never both decide that the same request is new.
        with self._lock(name):
            previous = self._previous(result_path)
            if previous is not None:
                if previous.get("request_sha256", request_sha) != request_sha:
                    raise RequestConflictError(
                        f"{request_path} differs from the request handled as {name}; "
                        "write a new request instead of editing an old one"
                    )
                if not (self.options.retry and previous["status"] in ("failed", "partial")):
                    logger.info(
                        "[CT Job] %s: already handled (%s), skipping", name, previous["status"]
                    )
                    return JobResult(
                        request=name,
                        status="skipped",
                        reason="duplicate request",
                        request_sha256=request_sha,
                    )
            result = self._handle(name, request, previous)
            result.request_sha256 = request_sha
            result.smoke_test = bool(self.options.epochs)
            _atomic_write(result_path, result.to_json())
        logger.info("[CT Job] %s: %s -> %s", name, result.status, result_path)
        return result

    def pending_requests(self) -> list[Path]:
        directory = self.models_dir / RETRAIN_REQUEST_DIR
        done = self.models_dir / RESULT_DIR
        return [p for p in sorted(directory.glob("*.json")) if not (done / p.name).exists()]

    # ---- helpers
    @staticmethod
    def _previous(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data

    def _lock(self, name: str) -> "_Lock":
        return _Lock(self.models_dir / LOCK_FILE, name)

    def _subprocess(self, argv: Sequence[str], config_path: Path, log_path: Path) -> None:
        env = {**os.environ, "GYEOL_CONFIG_PATH": str(config_path), "PYTHONIOENCODING": "utf-8"}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            done = subprocess.run(
                [sys.executable, "-m", *argv],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=self.options.timeout_seconds,
            )
        if done.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
            raise RuntimeError(f"{argv[0]} exited {done.returncode}: {' | '.join(tail)}")

    def _handle(
        self, name: str, request: RetrainRequest, previous: dict[str, Any] | None
    ) -> JobResult:
        started = datetime.now(UTC)
        result = JobResult(
            request=name,
            status="failed",
            cutoff=str(request.triggered_at),
            started_at=started.isoformat(),
        )
        done_before = {
            m["model"]: m for m in (previous or {}).get("models", []) if m["status"] == "published"
        }
        parents: dict[ModelName, CurrentVersion] = {}
        for model in request.models:
            if model in done_before:  # keep the earlier attempt's record (version, hashes)
                old = done_before[model]
                result.models.append(
                    ModelOutcome(
                        model,
                        "published",
                        old.get("parent_version"),
                        old.get("version"),
                        "published in an earlier attempt",
                        dict(old.get("sha256", {})),
                    )
                )
                continue
            current = read_current(self.models_dir, model)
            if current is None:
                result.models.append(
                    ModelOutcome(
                        model, "skipped", reason="no CURRENT version (first training is not CT)"
                    )
                )
                continue
            parents[model] = current
        work = self.models_dir / WORK_DIR / name
        try:
            if not parents:
                result.status, result.reason = "skipped", "nothing to retrain"
                return result
            if work.exists():
                shutil.rmtree(work)  # leftovers of an earlier failed attempt of this request
            window = training_window(self.config, request.triggered_at)
            result.data = self._describe(window, parents, request)
            first = (previous or {}).get("data", {}).get("fingerprint_sha256")
            if first is not None and first != result.data["fingerprint_sha256"]:
                raise ValueError(
                    "the training window changed since the first attempt (late events?); "
                    "--retry would train on different data than the models already "
                    "published - issue a new request instead"
                )
            if result.data["new_events_since_parent"] <= 0:
                raise ValueError(
                    "No events after the CURRENT versions' data; nothing new to learn from."
                )
            # Host-only import: scripts/ is not in the Docker image that runs D's monitor
            # (which imports this module for RESULT_DIR).
            from src.pipeline.retrain.ct_split import ct_split, missing_events, write_split

            threshold = int(self.config["continuous_training"]["retrain_new_log_threshold"])
            since = datetime.fromisoformat(result.data["parent_data_end"])
            split = ct_split(window, since, threshold, self.config)
            result.data["ct_split"] = split.describe(request.triggered_at, threshold)
            for model, reason in missing_events(split, list(parents)).items():
                result.models.append(ModelOutcome(model, "failed", parents[model].meta.version,
                                                  reason=reason))  # fmt: skip
                del parents[model]
            if not parents:
                raise ValueError("no model has the data it needs in the CT split")
            data_dir = work / "data"
            write_split(split, data_dir, int(self.config["seed"]))
            config_path = self._prepare(work, window, data_dir, list(parents))
            result.data["split"] = json.loads((data_dir / "meta.json").read_text("utf-8"))
        except Exception as error:  # noqa: BLE001 - recorded in the result, CURRENT untouched
            logger.exception("[CT Job] %s: data preparation failed", name)
            result.reason = f"data preparation failed: {error}"
            result.models += [
                ModelOutcome(m, "failed", p.meta.version, reason=result.reason)
                for m, p in parents.items()
            ]
            result.finished_at = datetime.now(UTC).isoformat()
            return result

        staging = work / "staging"
        trained: dict[ModelName, ModelOutcome] = {}
        for model, parent in parents.items():
            outcome = ModelOutcome(model, "failed", parent.meta.version)
            tick = time.perf_counter()
            try:
                version = max(next_version(self.models_dir, model), next_version(staging, model))
                outcome.version = version
                self._train(model, parent, version, data_dir, config_path, staging, work)
                self._stamp(staging / model / f"v{version}", parent, request, name, result.data)
                trained[model] = outcome
            except Exception as error:  # noqa: BLE001
                logger.exception("[CT Job] %s: %s training failed", name, model)
                outcome.reason = f"training failed: {error}"
                result.models.append(outcome)
            outcome.seconds = round(time.perf_counter() - tick, 1)

        if trained:
            self._validate_and_publish(trained, staging, config_path, data_dir, work, result)
        published = [m for m in result.models if m.status == "published"]
        failed = [m for m in result.models if m.status == "failed"]
        result.status = (
            "succeeded" if published and not failed else "partial" if published else "failed"
        )
        if not failed and not self.options.keep_work:
            shutil.rmtree(work / "data", ignore_errors=True)
            shutil.rmtree(staging, ignore_errors=True)
        result.finished_at = datetime.now(UTC).isoformat()
        return result

    def _describe(
        self,
        window: pd.DataFrame,
        parents: Mapping[ModelName, CurrentVersion],
        request: RetrainRequest,
    ) -> dict[str, Any]:
        # Same data-end rule as D's trigger counts new logs with (lazy: trigger imports us).
        from src.pipeline.monitor.trigger import data_end

        since = min(data_end(p.meta) for p in parents.values())
        return {
            "n_events": len(window),
            "first_event": str(window["timestamp"].min()) if len(window) else None,
            "last_event": str(window["timestamp"].max()) if len(window) else None,
            "fingerprint_sha256": fingerprint(window),
            "new_events_since_parent": int((window["timestamp"] >= since).sum()),
            "parent_data_end": str(since),
            "request_reason": request.reason,
            "request_new_log_count": request.new_log_count,
        }

    def _prepare(
        self, work: Path, window: pd.DataFrame, data_dir: Path, models: Sequence[ModelName]
    ) -> Path:
        """Job-local config + Part A's sample builders on the CT split already in data_dir."""
        window_path = work / "window_events.parquet"
        window.to_parquet(window_path, index=False)
        cfg = json.loads(json.dumps(self.config, default=str))
        cfg["paths"].update(
            events=str(window_path),
            splits_dir=str(data_dir),
            models_dir=str(work / "staging"),
            live_events=str(work / "no_live_events.jsonl"),
            processed_dir=str(data_dir),
            products=str(get_path("products", self.config)),
            users=str(get_path("users", self.config)),
        )
        config_path = work / "config.yaml"
        config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        logs = work / "logs"
        if "deepfm" in models:
            self._run(["scripts.build_ranking_samples"], config_path, logs / "ranking.log")
        if "two_tower" in models:
            self._run(["scripts.generate_two_tower_data"], config_path, logs / "two_tower.log")
        for key in ("products", "users"):
            shutil.copyfile(get_path(key, self.config), data_dir / f"{key}.parquet")
        return config_path

    def _epochs(self, model: ModelName, parent: CurrentVersion) -> int:
        if model in self.options.epochs:
            return int(self.options.epochs[model])
        value = parent.meta.params.get("epochs")
        if not isinstance(value, int | float | str):
            raise ValueError(f"{model} v{parent.meta.version} meta has no epoch count")
        return int(value)

    def _train(
        self,
        model: ModelName,
        parent: CurrentVersion,
        version: int,
        data_dir: Path,
        config_path: Path,
        staging: Path,
        work: Path,
    ) -> None:
        epochs = str(self._epochs(model, parent))
        run_dir = work / "runs" / model
        logs = work / "logs"
        common = ["--version", str(version), "--models-dir", str(staging)]
        if model == "session_gru":
            self._run(
                [
                    "src.recommendation.session.train",
                    "final",
                    "--data-dir",
                    str(data_dir),
                    "--out",
                    str(run_dir),
                    "--epochs",
                    epochs,
                    *common,
                ],
                config_path,
                logs / "train_session_gru.log",
            )
        elif model == "deepfm":
            item_stats = parent.meta.params.get("item_stats")
            feature_set = (
                item_stats.get("feature_set", "none") if isinstance(item_stats, dict) else "none"
            )
            self._run(
                [
                    "src.recommendation.ranking.train_v3",
                    "final",
                    "--data-dir",
                    str(data_dir),
                    "--out",
                    str(run_dir),
                    "--epochs",
                    epochs,
                    "--item-features",
                    str(feature_set),
                    *common,
                ],
                config_path,
                logs / "train_deepfm.log",
            )
        else:
            train = parent.meta.params.get("train")
            dim = train.get("embedding_dim") if isinstance(train, dict) else None
            aux = parent.meta.params.get("aux_cell_weight")
            archive = work / "two_tower_archive.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for member in (
                    "meta.json",
                    "train.parquet",
                    "two_tower_train.parquet",
                    "products.parquet",
                    "users.parquet",
                ):
                    z.write(data_dir / member, f"Twotower/{member}")
            argv = [
                "src.recommendation.candidate.train_v2_holdout",
                "full",
                str(archive),
                str(run_dir),
                "--epochs",
                epochs,
            ]
            if dim is not None:
                argv += ["--dim", str(dim)]
            if aux is not None:
                argv += ["--aux-weight", str(aux)]
            self._run(argv, config_path, logs / "train_two_tower.log")
            self._run(
                [
                    "src.recommendation.candidate.package_v2",
                    "--run-dir",
                    str(run_dir),
                    "--archive",
                    str(archive),
                    "--version",
                    str(version),
                    "--report",
                    str(work / "runs" / "two_tower_package.json"),
                ],
                config_path,
                logs / "package_two_tower.log",
            )
        if not (staging / model / f"v{version}" / META_FILE).exists():
            raise RuntimeError(f"trainer finished without {model}/v{version}/{META_FILE}")

    def _stamp(
        self,
        version_dir: Path,
        parent: CurrentVersion,
        request: RetrainRequest,
        name: str,
        data: Mapping[str, Any],
    ) -> None:
        """Record provenance in the new version's meta.json (still in staging)."""
        meta = ModelMeta.model_validate_json((version_dir / META_FILE).read_text("utf-8"))
        cfg_path = get_path("models_dir", self.config)  # resolved for reproducibility notes
        params = dict(meta.params)
        ct = data["ct_split"]
        if pd.Timestamp(meta.data.train_end) != pd.Timestamp(ct["train_data_end"]):
            raise RuntimeError(
                f"trainer recorded train_end {meta.data.train_end}, CT split {ct['train_data_end']}"
            )
        params["retrain"] = {
            "request": name,
            "reason": request.reason,
            "triggered_at": str(request.triggered_at),
            "request_cutoff": ct["request_cutoff"],  # window = events before this
            # Data end for D's trigger (new logs counted from here) and comparison (as_of):
            # the actual training data end, NOT the request time, so the untrained valid /
            # test tail is counted again (decisions.md "CT 학습 구간").
            "cutoff": ct["train_data_end"],
            "train_data_end": ct["train_data_end"],
            "valid_data_end": ct["valid_data_end"],
            "observed_watermark": ct["observed_watermark"],
            "split_policy": ct["policy"],
            "new_events_trained": ct["new_events"]["train"],
            "new_events_untrained": ct["new_events_untrained"],
            "data_fingerprint_sha256": data["fingerprint_sha256"],
            "window_events": data["n_events"],
            "new_events_since_parent": data["new_events_since_parent"],
            "parent_version": parent.meta.version,
            "epochs": self._epochs(meta.model, parent),
            "epochs_overridden": meta.model in self.options.epochs,
            "smoke_test": bool(self.options.epochs),
            "source_commit": _git_commit(),
            "config_sha256": hashlib.sha256(
                json.dumps(self.config, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "models_dir": str(cfg_path),
            "data_preparation": "ct_split (build_splits.chronological_boundaries on the "
            "latest new logs) + scripts.build_ranking_samples / generate_two_tower_data "
            "(Part A, unchanged)",
        }
        stamped = meta.model_copy(update={"params": params, "parent_version": parent.meta.version})
        _atomic_write(version_dir / META_FILE, stamped.model_dump_json(indent=2))

    def _validate_and_publish(
        self,
        trained: Mapping[ModelName, ModelOutcome],
        staging: Path,
        config_path: Path,
        data_dir: Path,
        work: Path,
        result: JobResult,
    ) -> None:
        report_path = work / "validation.json"
        argv = [
            "src.pipeline.retrain.validate",
            "--staging",
            str(staging),
            "--models-dir",
            str(self.models_dir),
            "--data-dir",
            str(data_dir),
            "--report",
            str(report_path),
        ]
        for model, outcome in trained.items():
            argv += ["--new", f"{model}=v{outcome.version}"]
        try:
            self._run(argv, config_path, work / "logs" / "validate.log")
            report = json.loads(report_path.read_text("utf-8"))
            result.validated_combination = dict(report.get("modelset_versions") or {})
        except Exception as error:  # noqa: BLE001
            for outcome in trained.values():
                outcome.reason = f"validation failed: {error}"
                result.models.append(outcome)
            return
        for model, outcome in trained.items():
            check = report["models"].get(model, {})
            if not check.get("ok"):
                outcome.reason = f"validation failed: {check.get('error', 'not checked')}"
                result.models.append(outcome)
                continue
            source = staging / model / f"v{outcome.version}"
            target = self.models_dir / model / f"v{outcome.version}"
            try:
                hashes = {p.name: sha256_file(p) for p in sorted(source.iterdir()) if p.is_file()}
                publish_dir(source, target)
                if {p.name: sha256_file(p) for p in sorted(target.iterdir())} != hashes:
                    raise RuntimeError("checksum changed while publishing")
            except Exception as error:  # noqa: BLE001
                outcome.reason = f"publish failed: {error}"
                result.models.append(outcome)
                continue
            outcome.status, outcome.sha256 = "published", hashes
            outcome.reason = f"validated: {check.get('summary')}"
            result.models.append(outcome)
            logger.warning(
                "[CT Job] %s v%d published to %s (CURRENT unchanged)",
                model,
                outcome.version,
                target,
            )


def publish_dir(source: Path, target: Path) -> None:
    """Move a validated version into place following the registry contract.

    os.mkdir reserves the number atomically (FileExistsError if any other writer - another
    job, a manual training run - already took it). Files move in, meta.json last: until it
    lands the directory is an incomplete version that every reader ignores, and its number
    is never reused even if the move is interrupted."""
    target.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(target)
    for item in sorted(source.iterdir()):
        if item.name != META_FILE:
            os.replace(item, target / item.name)
    os.replace(source / META_FILE, target / META_FILE)
    source.rmdir()


class _Lock:
    def __init__(self, path: Path, owner: str) -> None:
        self._path, self._owner = path, owner

    def __enter__(self) -> "_Lock":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            holder = self._path.read_text(encoding="utf-8", errors="replace")
            raise JobBusyError(
                f"another retrain job is running ({holder.strip()}); "
                f"remove {self._path} only if no job is alive"
            ) from error
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} request={self._owner} at={datetime.now(UTC).isoformat()}\n")
        return self

    def __exit__(self, *exc: object) -> None:
        self._path.unlink(missing_ok=True)


def current_versions(models_dir: Path) -> dict[str, str | None]:
    """CURRENT contents per model (to prove the job left them untouched)."""
    out: dict[str, str | None] = {}
    for model in ("two_tower", "deepfm", "session_gru"):
        path = models_dir / model / CURRENT_FILE
        out[model] = path.read_text(encoding="utf-8") if path.exists() else None
    return out

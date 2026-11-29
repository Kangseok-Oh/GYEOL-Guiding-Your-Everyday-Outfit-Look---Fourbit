"""Continuous Training 모니터·재학습 트리거 (명세 4-6, D).

한 번 확인(check)할 때 하는 일:
1. 모델마다 CURRENT 버전이 학습한 데이터 끝 이후 이벤트 수를 센다 (신규 로그).
   데이터 끝은 CT 재학습 job이 만든 버전이면 meta.params.retrain.cutoff,
   아니면 meta.data.valid_end다.
   배치 로그(paths.events)와 API가 받은 실시간 로그(paths.live_events)를 합쳐 센다.
2. 지표(HitRate@50 등)를 임계값과 비교해 성능 저하를 알린다. 지표는 CLI에서 --metric으로 주거나,
   주지 않으면 실시간 로그로 계산한다 (measure_metrics, online_metrics.py).
3. 신규 로그가 continuous_training.retrain_new_log_threshold 이상이거나 성능 저하면
   RetrainRequest를 models/_retrain/requests/<시각>.json으로 쓴다 (계약 model_registry.py).
   C의 재학습 job(python -m src.pipeline.retrain --pending)이 이 파일을 처리한다.

- CURRENT가 없는 모델(첫 학습 전)은 건너뛴다. 첫 학습은 CT가 아니라 학습 스크립트로 한다.
- 대기 중인 요청이 있는 모델은 다시 요청하지 않는다. 대기 = 재학습 job의 결과 파일
  (models/_retrain/results/<요청>.json)이 아직 없거나, 결과에서 발행된 버전이 CURRENT보다 크고
  그 버전 디렉터리가 남아 있다 (D 활성화 대기). 쓰지 않기로 한 버전은 디렉터리를 지우거나 옮기면
  대기가 풀린다. 시각을 비교하지 않으므로 시뮬레이션 시각과 실제 시각이 섞여도 된다.
- 기준 시각(now)은 로그 시계다: 지금과 이벤트 로그 마지막 이벤트 직후 중 이른 쪽
  (서빙의 log_clock과 같은 규칙). 이벤트 시각은 시뮬레이션 날짜라, 실제 시각으로 요청하면
  재학습 구간 끝(cutoff)이 모든 이벤트보다 뒤가 되어 이후 신규 로그를 셀 수 없다.
- 성능 저하 기준: 지표 < 임계값 (임계값과 같으면 목표 달성으로 본다).

decisions.md "CT 트리거 대기·신규 로그 기준"
"""

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pandas as pd

from src.common.config import get_path
from src.contracts.model_registry import (
    META_FILE,
    RETRAIN_REQUEST_DIR,
    ModelMeta,
    ModelName,
    RetrainRequest,
    version_dir,
)
from src.feature_store.event_log import read_events, read_live_events
from src.pipeline.monitor.online_metrics import OnlineMetrics, online_metrics
from src.pipeline.monitor.registry import CurrentVersion, read_current
from src.pipeline.retrain.job import RESULT_DIR

logger = logging.getLogger(__name__)

MODELS: tuple[ModelName, ...] = get_args(ModelName)
# 지표 이름 → config continuous_training의 임계값 키. 임계값이 없는 지표(ctr)는 기록만 한다.
METRIC_THRESHOLD_KEYS = {"hitrate_at_50": "hitrate_threshold"}


@dataclass(frozen=True)
class MonitorReport:
    checked_at: datetime
    new_log_counts: dict[ModelName, int] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)  # 임계값 아래로 떨어진 지표
    request: RetrainRequest | None = None
    request_path: Path | None = None


def count_new_logs(timestamps: pd.Series, since: datetime) -> int:
    """since 이후(timestamp >= since) 이벤트 수. 분할 규칙(test: >= valid_end)과 같은 경계."""
    return int((timestamps >= since).sum())


def data_end(meta: ModelMeta) -> datetime:
    """버전이 학습에 쓴 데이터의 끝. 재학습 job 버전은 cutoff, 아니면 valid_end."""
    retrain = meta.params.get("retrain")
    cutoff = retrain.get("cutoff") if isinstance(retrain, Mapping) else None
    if cutoff is None:
        return meta.data.valid_end
    end = datetime.fromisoformat(str(cutoff))
    if end.tzinfo is None:
        raise ValueError(f"{meta.model} v{meta.version}: params.retrain.cutoff에 시간대가 없다")
    return end


class RetrainTrigger:
    def __init__(
        self,
        models_dir: Path,
        events_path: Path,
        new_log_threshold: int,
        metric_thresholds: Mapping[str, float],
        live_events_path: Path | None = None,
        recommend_k: int = 50,
        min_requests: int = 1,
    ) -> None:
        self._models_dir = models_dir
        self._events_path = events_path
        self._live_events_path = live_events_path
        self._new_log_threshold = new_log_threshold
        self._metric_thresholds = dict(metric_thresholds)
        self._recommend_k = recommend_k
        self._min_requests = min_requests

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RetrainTrigger":
        ct = config["continuous_training"]
        return cls(
            models_dir=get_path("models_dir", config),
            events_path=get_path("events", config),
            live_events_path=get_path("live_events", config),
            new_log_threshold=int(ct["retrain_new_log_threshold"]),
            recommend_k=int(config["evaluation"]["recommend_k"]),
            min_requests=int(ct["monitor_min_requests"]),
            metric_thresholds={
                name: float(ct[key])
                for name, key in METRIC_THRESHOLD_KEYS.items()
                if name in ct["monitor_metrics"]
            },
        )

    def check(self, now: datetime, metrics: Mapping[str, float] | None = None) -> MonitorReport:
        metrics = dict(metrics or {})
        degraded = self._report_metrics(now, metrics)

        current = {m: c for m in MODELS if (c := read_current(self._models_dir, m)) is not None}
        if not current:
            logger.info("[CT Trigger] 서빙 중인 모델 버전이 없어 재학습 확인을 건너뛴다")
            return MonitorReport(checked_at=now, metrics=metrics, degraded=degraded)

        timestamps = self._timestamps()
        counts = {m: count_new_logs(timestamps, data_end(c.meta)) for m, c in current.items()}
        for model, n in counts.items():
            version = current[model].meta.version
            logger.info("[CT Trigger] %s v%d: 신규 로그 %s건 (임계값: %s건)",
                        model, version, f"{n:,}", f"{self._new_log_threshold:,}")  # fmt: skip

        targets = [m for m in current if degraded or counts[m] >= self._new_log_threshold]
        pending = self._pending_models({m: current[m] for m in targets})
        if pending:
            logger.info("[CT Trigger] 처리 대기 중인 재학습 요청이 있다: %s", ", ".join(pending))
        targets = [m for m in targets if m not in pending]
        report = MonitorReport(now, counts, metrics, degraded)
        if not targets:
            return report

        request = RetrainRequest(
            models=targets,
            reason="metric_drop" if degraded else "new_logs",
            triggered_at=now,
            new_log_count=max(counts[m] for m in targets),
            metrics=metrics,
        )
        path = self._write(request)
        logger.warning("[CT Trigger] 모델 재학습 트리거됨: %s (%s) → %s",
                       ", ".join(targets), request.reason, path)  # fmt: skip
        return MonitorReport(now, counts, metrics, degraded, request, path)

    def measure_metrics(self) -> OnlineMetrics:
        """실시간 로그로 서비스 중 지표를 계산한다 (online_metrics.py).

        CURRENT 버전들이 학습한 데이터 끝 중 가장 늦은 시각 이후만 쓴다. 재학습 버전을 활성화하면
        그 버전이 학습한 구간의 반응(이전 버전의 추천)이 지표에서 빠진다.
        """
        if self._live_events_path is None or not self._live_events_path.exists():
            logger.info("[CT Monitor] 실시간 이벤트 로그가 없어 지표를 계산하지 않는다")
            return OnlineMetrics(0, 0)
        current = [c for m in MODELS if (c := read_current(self._models_dir, m)) is not None]
        since = max((data_end(c.meta) for c in current), default=None)
        window = read_live_events(self._live_events_path)
        return online_metrics(window, self._recommend_k, self._min_requests, since)

    def _report_metrics(self, now: datetime, metrics: Mapping[str, float]) -> list[str]:
        degraded = []
        for name, value in metrics.items():
            threshold = self._metric_thresholds.get(name)
            if threshold is None:
                logger.info("[CT Monitor] %s 현재 %s: %.4f", now, name, value)
            elif value < threshold:
                degraded.append(name)
                logger.warning("[CT Monitor] %s 현재 %s: %.4f (임계값: %.2f) 성능 저하 감지! "
                               "재학습을 권장합니다.", now, name, value, threshold)  # fmt: skip
            else:
                logger.info("[CT Monitor] %s 현재 %s: %.4f (임계값: %.2f) 정상",
                            now, name, value, threshold)  # fmt: skip
        return degraded

    def _timestamps(self) -> pd.Series:
        events = read_events(self._events_path, self._live_events_path, columns=["timestamp"])
        if events is None:
            logger.warning("[CT Trigger] 이벤트 로그 %s가 없어 신규 로그를 0건으로 본다",
                           self._events_path)  # fmt: skip
            return pd.Series([], dtype="datetime64[ns, Asia/Seoul]")
        return events["timestamp"]

    def _request_dir(self) -> Path:
        return self._models_dir / RETRAIN_REQUEST_DIR

    def _pending_models(self, current: Mapping[ModelName, CurrentVersion]) -> list[ModelName]:
        """재학습이 진행 중이거나 활성화를 기다리는 모델.

        요청에 결과 파일이 없으면(job이 아직 처리 안 함) 요청한 모델 전부, 결과가 있으면
        CURRENT보다 큰 버전이 발행되어 아직 남아 있는 모델(D 활성화 대기). 실패·건너뜀 결과는
        대기가 아니다. 발행된 버전을 쓰지 않기로 하면 그 버전 디렉터리를 지우거나 옮긴다(거부).
        그러면 대기가 풀려 다음 확인에서 다시 요청할 수 있다.
        """
        requests_dir, results_dir = self._request_dir(), self._models_dir / RESULT_DIR
        pending: set[ModelName] = set()
        for path in sorted(requests_dir.glob("*.json")) if requests_dir.exists() else []:
            result_path = results_dir / path.name
            if not result_path.exists():
                request = RetrainRequest.model_validate_json(path.read_text(encoding="utf-8"))
                pending.update(m for m in request.models if m in current)
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            for outcome in result.get("models", []):
                model, version = outcome.get("model"), outcome.get("version")
                if (
                    outcome.get("status") == "published"
                    and model in current
                    and version is not None
                    and version > current[model].meta.version
                    and (version_dir(self._models_dir, model, version) / META_FILE).exists()
                ):
                    pending.add(model)  # fmt: skip
        return [m for m in current if m in pending]

    def log_now(self, wall: datetime) -> datetime:
        """로그 시계: wall과 이벤트 로그 마지막 이벤트 직후 중 이른 쪽. 로그가 없으면 wall."""
        timestamps = self._timestamps()
        if timestamps.empty:
            return wall
        log_end: datetime = timestamps.max().to_pydatetime() + timedelta(microseconds=1)
        return min(wall, log_end)

    def _write(self, request: RetrainRequest) -> Path:
        directory = self._request_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{request.triggered_at:%Y%m%dT%H%M%S%f}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(request.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)  # 재학습 job이 쓰다 만 파일을 읽지 않게 한다
        return path


def parse_metrics(pairs: Sequence[str]) -> dict[str, float]:
    """'hitrate_at_50=0.18' 형식 목록 → dict. 지표 계산 연결 전 수동 확인용."""
    out: dict[str, float] = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"지표는 이름=값 형식이어야 한다: {pair!r}")
        out[name.strip()] = float(value)
    return out

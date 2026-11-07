"""Continuous Training 모니터·재학습 트리거 (명세 4-6, D).

한 번 확인(check)할 때 하는 일:
1. 모델마다 CURRENT 버전의 학습 데이터 끝(meta.data.valid_end) 이후 이벤트 수를 센다 (신규 로그).
   배치 로그(paths.events)와 API가 받은 실시간 로그(paths.live_events)를 합쳐 센다.
2. 지표(HitRate@50 등)를 받으면 임계값과 비교해 성능 저하를 알린다.
3. 신규 로그가 continuous_training.retrain_new_log_threshold 이상이거나 성능 저하면
   RetrainRequest를 models/_retrain/requests/<시각>.json으로 쓴다 (계약 model_registry.py).
   C의 재학습 job이 이 파일로 실행된다.

- CURRENT가 없는 모델(첫 학습 전)은 건너뛴다. 첫 학습은 CT가 아니라 학습 스크립트로 한다.
- 같은 모델에 아직 처리되지 않은 요청(현재 버전 생성 이후의 요청)이 있으면 다시 쓰지 않는다.
- 성능 저하 기준: 지표 < 임계값 (임계값과 같으면 목표 달성으로 본다).

TODO(D): 지표 계산은 A의 src/evaluation/metrics.py가 생기면 metrics 인자로 연결한다
"""

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

import pandas as pd

from src.common.config import get_path
from src.contracts.model_registry import RETRAIN_REQUEST_DIR, ModelName, RetrainRequest
from src.feature_store.event_log import read_events
from src.pipeline.monitor.registry import read_current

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


class RetrainTrigger:
    def __init__(
        self,
        models_dir: Path,
        events_path: Path,
        new_log_threshold: int,
        metric_thresholds: Mapping[str, float],
        live_events_path: Path | None = None,
    ) -> None:
        self._models_dir = models_dir
        self._events_path = events_path
        self._live_events_path = live_events_path
        self._new_log_threshold = new_log_threshold
        self._metric_thresholds = dict(metric_thresholds)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RetrainTrigger":
        ct = config["continuous_training"]
        return cls(
            models_dir=get_path("models_dir", config),
            events_path=get_path("events", config),
            live_events_path=get_path("live_events", config),
            new_log_threshold=int(ct["retrain_new_log_threshold"]),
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
        counts = {m: count_new_logs(timestamps, c.meta.data.valid_end) for m, c in current.items()}
        for model, n in counts.items():
            version = current[model].meta.version
            logger.info("[CT Trigger] %s v%d: 신규 로그 %s건 (임계값: %s건)",
                        model, version, f"{n:,}", f"{self._new_log_threshold:,}")  # fmt: skip

        targets = [m for m in current if degraded or counts[m] >= self._new_log_threshold]
        pending = self._pending_models({m: current[m].meta.created_at for m in targets})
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

    def _pending_models(self, created_at: Mapping[ModelName, datetime]) -> list[ModelName]:
        """현재 버전이 만들어진 뒤에 쓴 요청이 남아 있는 모델 (재학습 job이 아직 처리 안 함)."""
        directory = self._request_dir()
        requests = [
            RetrainRequest.model_validate_json(p.read_text(encoding="utf-8"))
            for p in (sorted(directory.glob("*.json")) if directory.exists() else [])
        ]
        return [m for m, created in created_at.items()
                if any(m in r.models and r.triggered_at >= created for r in requests)]  # fmt: skip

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

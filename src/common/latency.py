"""응답 시간 측정 유틸. 명세 조건: warm-up 10회 후 100회 호출의 p95, 단건 요청 기준."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatencyReport:
    p50_ms: float
    p95_ms: float
    mean_ms: float
    max_ms: float
    n_calls: int

    def within(self, budget_ms: float) -> bool:
        """p95가 예산 이내인지 확인한다."""
        return self.p95_ms <= budget_ms


def measure_latency(
    fn: Callable[[], object],
    warmup_calls: int = 10,
    measured_calls: int = 100,
) -> LatencyReport:
    """fn을 warm-up 후 반복 호출해 지연 시간 분포를 측정한다."""
    if measured_calls <= 0:
        raise ValueError("measured_calls는 1 이상이어야 한다.")

    for _ in range(warmup_calls):
        fn()

    samples_ms = []
    for _ in range(measured_calls):
        start = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return summarize_ms(samples_ms)


def summarize_ms(samples_ms: Sequence[float]) -> LatencyReport:
    """이미 잰 지연 시간(ms) 목록을 요약한다. 서버가 응답에 담아 준 Stage 시간 등에 쓴다."""
    if not samples_ms:
        raise ValueError("samples_ms가 비어 있다.")
    arr = np.asarray(samples_ms, dtype=np.float64)
    return LatencyReport(
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        mean_ms=float(arr.mean()),
        max_ms=float(arr.max()),
        n_calls=len(arr),
    )

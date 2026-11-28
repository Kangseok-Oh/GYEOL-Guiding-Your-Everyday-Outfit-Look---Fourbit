"""노출 누적 벌점 (재랭킹이 Coverage를 넓히는 데 쓴다).

최근 추천 요청에서 많이 내보낸 상품일수록 재랭킹 순서를 뒤로 민다. 정렬 키는
    log(1 + 원래 순위) + weight × log(1 + 감쇠 노출 수)
이고, 원래 순위는 Stage 2(랭킹) 점수 순서다 (0부터).

감쇠 노출 수는 시각이 아니라 추천 요청 수로 줄어든다: 요청이 half_life_requests번 지나면
절반이 된다. 오프라인 러너의 시뮬레이션 시계와 API의 로그 시계(log_clock)는 멈춰 있을 수
있어 시각 기준 감쇠가 동작하지 않기 때문이다. 카운터는 프로세스 메모리에 있고, 재시작하면
0부터 다시 센다 (벌점은 목록을 넓히는 장치라 유실돼도 정확성 문제는 없다).
"""

import math
import threading
from collections.abc import Iterable, Sequence
from typing import Any


class ExposureCounter:
    """상품별 감쇠 노출 수. record 한 번이 추천 요청 하나다."""

    def __init__(self, half_life_requests: float) -> None:
        if half_life_requests < 0:
            raise ValueError(f"half_life_requests는 0 이상이어야 한다: {half_life_requests}")
        self._half_life = float(half_life_requests)
        self._step = 0
        self._values: dict[str, tuple[float, int]] = {}  # product_id → (값, 마지막 갱신 step)
        self._lock = threading.Lock()

    def _decayed(self, value: float, since: int) -> float:
        if self._half_life == 0 or since == self._step:
            return value
        return value * math.pow(2.0, -(self._step - since) / self._half_life)

    def counts(self, product_ids: Sequence[str]) -> list[float]:
        with self._lock:
            return [
                self._decayed(*self._values[p]) if p in self._values else 0.0 for p in product_ids
            ]

    def record(self, product_ids: Iterable[str]) -> None:
        with self._lock:
            self._step += 1
            for p in dict.fromkeys(product_ids):  # 한 요청 안의 중복은 한 번만 센다
                old = self._decayed(*self._values[p]) if p in self._values else 0.0
                self._values[p] = (old + 1.0, self._step)


class ExposurePenalty:
    """정렬 키 계산과 노출 기록을 묶는다. weight 0이면 아무것도 하지 않는다."""

    def __init__(self, weight: float, counter: ExposureCounter) -> None:
        if weight < 0:
            raise ValueError(f"exposure_weight는 0 이상이어야 한다: {weight}")
        self.weight = float(weight)
        self._counter = counter

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ExposurePenalty":
        rr = config["recommendation"]["reranking"]
        return cls(
            float(rr["exposure_weight"]),
            ExposureCounter(float(rr["exposure_half_life_requests"])),
        )

    @property
    def enabled(self) -> bool:
        return self.weight > 0

    def order(self, product_ids: Sequence[str]) -> list[int]:
        """점수 순서로 정렬된 product_ids의 새 순서(인덱스 목록). 동점은 원래 순서."""
        if not self.enabled:
            return list(range(len(product_ids)))
        counts = self._counter.counts(product_ids)
        keys = [math.log1p(rank) + self.weight * math.log1p(c) for rank, c in enumerate(counts)]
        return sorted(range(len(product_ids)), key=lambda i: (keys[i], i))

    def record(self, product_ids: Iterable[str]) -> None:
        if self.enabled:
            self._counter.record(product_ids)

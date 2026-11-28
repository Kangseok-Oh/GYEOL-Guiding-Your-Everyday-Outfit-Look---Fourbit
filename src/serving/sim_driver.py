"""실시간 시뮬레이터: 가상 사용자가 추천 API를 계속 쓰는 폐루프 (compose의 simulator 서비스).

    python -m src.serving.sim_driver        (API_URL 환경 변수, 기본 http://localhost:8000)

한 번의 방문:
  1. 가입한 사용자 하나를 고른다 (균등)
  2. GET /api/recommend 로 추천을 받는다
  3. 시뮬레이터 respond()로 노출·조회·장바구니·구매 이벤트를 만든다 (UserSimulator 계약)
  4. POST /api/events 로 보낸다 → API가 FeatureStore·MAB·실시간 로그에 반영해 다음 추천이 바뀐다
  방문 하나의 호출 수는 배치와 같은 batch.calls_per_session 범위에서 뽑는다.

시각은 시뮬레이션 시계를 쓴다 (simulator.yaml realtime.time_source: simulated). 배치 데이터가
끝나는 date.sim_date(또는 실시간 로그의 마지막 이벤트 이후)에서 시작해 실제 1초에
time_scale초씩 간다. 실제 현재 시각을 쓰면 배치 로그와 몇 년이 벌어져
인기·트렌딩 집계가 비기 때문이다.
시뮬레이터는 build_for_abtest로 만들어 배치 데이터와 사용자·선호·인기도가 같은지 확인한다.
"""

import json
import logging
import os
import signal
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import numpy as np

from src.common.config import get_config, get_path, get_simulator_config
from src.common.seed import make_rng
from src.contracts.schemas import Event, EventType

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "http://localhost:8000"


class RecommendApi(Protocol):
    def recommend(self, user_id: str, top_n: int) -> list[str]: ...

    def post_events(self, events: Sequence[Event]) -> None: ...


class HttpApi:
    """표준 라이브러리 urllib로 API를 부른다 (런타임 의존성 추가 없음)."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _request(self, req: urllib.request.Request) -> Any:
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310 (내부 API)
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> bool:
        try:
            self._request(urllib.request.Request(f"{self._base}/health"))
        except (urllib.error.URLError, OSError, ValueError):
            return False
        return True

    def recommend(self, user_id: str, top_n: int) -> list[str]:
        query = urllib.parse.urlencode({"user_id": user_id, "top_n": top_n})
        data = self._request(urllib.request.Request(f"{self._base}/api/recommend?{query}"))
        return [str(item["product_id"]) for item in data["recommendations"]]

    def post_events(self, events: Sequence[Event]) -> None:
        body = json.dumps({"events": [e.model_dump(mode="json") for e in events]}).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base}/api/events",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self._request(req)


class SimulationClock:
    """start에서 시작해 실제 경과 시간 × scale만큼 가는 시계."""

    def __init__(
        self, start: datetime, scale: float, monotonic: Callable[[], float] = time.monotonic
    ) -> None:
        if start.tzinfo is None:
            raise ValueError("start는 timezone-aware datetime이어야 한다.")
        if scale <= 0:
            raise ValueError(f"time_scale은 0보다 커야 한다: {scale}")
        self._start = start
        self._scale = scale
        self._monotonic = monotonic
        self._t0 = monotonic()

    def __call__(self) -> datetime:
        return self._start + timedelta(seconds=(self._monotonic() - self._t0) * self._scale)


@dataclass(frozen=True)
class RealtimeSettings:
    enabled: bool
    time_scale: float
    requests_per_second: float
    calls_min: int
    calls_max: int
    sim_date: datetime
    top_n: int

    @classmethod
    def from_config(cls, config: dict[str, Any], sim_config: dict[str, Any]) -> "RealtimeSettings":
        rt = sim_config["realtime"]
        if rt.get("time_source") != "simulated":
            raise ValueError(
                f"realtime.time_source는 simulated만 지원한다: {rt.get('time_source')!r}"
            )
        calls = sim_config["batch"]["calls_per_session"]
        tz = ZoneInfo(sim_config["date"]["timezone"])
        sim_date = datetime.fromisoformat(str(sim_config["date"]["sim_date"])).replace(tzinfo=tz)
        settings = cls(
            enabled=bool(rt["enabled"]),
            time_scale=float(rt["time_scale"]),
            requests_per_second=float(rt["requests_per_second"]),
            calls_min=int(calls["min"]),
            calls_max=int(calls["max"]),
            sim_date=sim_date,
            top_n=int(config["recommendation"]["default_top_n"]),
        )
        if settings.requests_per_second <= 0 or not 1 <= settings.calls_min <= settings.calls_max:
            raise ValueError("requests_per_second > 0, 1 <= calls min <= max 여야 한다.")
        return settings


def last_live_timestamp(path: Path) -> datetime | None:
    """실시간 로그(JSON Lines)의 마지막 이벤트 시각 (없으면 None).

    재시작해도 시뮬레이션 시계가 되돌아가지 않게 한다.
    """
    if not path.exists():
        return None
    last = None
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                last = line
    if last is None:
        return None
    return datetime.fromisoformat(json.loads(last)["timestamp"])


def start_time(settings: RealtimeSettings, live_path: Path) -> datetime:
    last = last_live_timestamp(live_path)
    if last is None or last < settings.sim_date:
        return settings.sim_date
    return last + timedelta(seconds=1)


@dataclass
class DriverStats:
    requests: int = 0
    skipped_items: int = 0
    errors: int = 0
    counts: Counter[str] | None = None

    def __post_init__(self) -> None:
        if self.counts is None:
            self.counts = Counter()

    def summary(self) -> dict[str, float]:
        c = self.counts or Counter()
        imp = c[EventType.IMPRESSION.value] or 1
        return {
            "requests": self.requests,
            "impressions": c[EventType.IMPRESSION.value],
            "views": c[EventType.VIEW.value],
            "purchases": c[EventType.PURCHASE.value],
            "ctr": round(c[EventType.VIEW.value] / imp, 4),
            "cvr": round(c[EventType.PURCHASE.value] / imp, 4),
            "skipped_items": self.skipped_items,
            "errors": self.errors,
        }


class RealtimeDriver:
    """방문 단위로 추천 → 반응 → 이벤트 전송을 반복한다."""

    def __init__(
        self,
        simulator: Any,
        api: RecommendApi,
        clock: Callable[[], datetime],
        settings: RealtimeSettings,
        rng: np.random.Generator,
    ) -> None:
        self._sim = simulator
        self._api = api
        self._clock = clock
        self._settings = settings
        self._rng = rng
        self._user_ids: list[str] = [str(u.user_id) for u in simulator.users]
        self._signup = {u.user_id: u.signup_at for u in simulator.users}
        self.stats = DriverStats()

    def _pick_user(self, now: datetime) -> str | None:
        ready = [u for u in self._user_ids if self._signup[u] <= now]
        if not ready:
            return None
        return ready[int(self._rng.integers(len(ready)))]

    def _respondable(self, product_ids: Sequence[str], now: datetime) -> list[str]:
        """시뮬레이터 카탈로그에 있고 now까지 등록된 상품만 남긴다 (중복 제거, 순서 유지).

        API 카탈로그에는 시뮬레이터가 제외한 상품(등록일 없음·sim_date 이후)이 있을 수 있다.
        """
        out: list[str] = []
        for pid in dict.fromkeys(product_ids):
            product = self._sim.product_by_id.get(pid)
            if product is None or product.registered_at > now:
                continue
            out.append(pid)
        self.stats.skipped_items += len(product_ids) - len(out)
        return out

    def visit(self) -> list[Event]:
        """사용자 한 명의 방문(호출 calls_min~calls_max번). 보낸 이벤트를 돌려준다."""
        now = self._clock()
        user_id = self._pick_user(now)
        if user_id is None:
            return []
        n_calls = int(self._rng.integers(self._settings.calls_min, self._settings.calls_max + 1))
        sent: list[Event] = []
        for _ in range(n_calls):
            ids = self._respondable(self._api.recommend(user_id, self._settings.top_n), now)
            self.stats.requests += 1
            if not ids:
                break
            events = self._sim.respond(user_id, ids, now)
            self._api.post_events(events)
            assert self.stats.counts is not None
            self.stats.counts.update(e.event_type.value for e in events)
            sent.extend(events)
            # 같은 방문의 다음 호출은 이번 반응이 끝난 뒤 (세션이 이어진다)
            now = max(self._clock(), max(e.timestamp for e in events) + timedelta(seconds=1))
        return sent


def run(
    driver: RealtimeDriver,
    settings: RealtimeSettings,
    should_stop: Callable[[], bool],
    max_visits: int | None = None,
    log_every: int = 100,
    sleep: Callable[[float], None] = time.sleep,
) -> DriverStats:
    """requests_per_second에 맞춰 방문을 반복한다. API 오류는 기록하고 잠시 쉰 뒤 계속한다."""
    interval = 1.0 / settings.requests_per_second
    visits = 0
    while not should_stop() and (max_visits is None or visits < max_visits):
        before = driver.stats.requests
        try:
            driver.visit()
        except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
            driver.stats.errors += 1
            logger.warning("방문 실패 (%s), 2초 뒤 계속한다", error)
            sleep(2.0)
        visits += 1
        done = driver.stats.requests - before
        if done and driver.stats.requests // log_every != before // log_every:
            logger.info("실시간 시뮬레이터 누적: %s", driver.stats.summary())
        sleep(interval * max(done, 1))
    return driver.stats


def missing_inputs(config: dict[str, Any]) -> list[Path]:
    """시뮬레이터에 필요한 배치 데이터 중 없는 파일 (데이터 없이 띄운 compose·CI에서는 대기한다)."""
    paths = [get_path("users", config), get_path("products", config)]
    return [p for p in paths if not p.exists()]


def main() -> int:
    """설정이 꺼져 있거나 데이터가 없으면 끝내지 않고 대기한다.

    compose의 `up --wait`(CI 포함)는 끝난 컨테이너를 실패로 보므로, 실행할 수 없는 상태는
    로그를 남기고 SIGTERM까지 기다린다. 사용자·선호가 배치와 다르면(build_for_abtest 예외)
    실패로 끝낸다.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def idle(reason: str) -> int:
        logger.warning("실시간 시뮬레이터를 실행하지 않고 대기한다: %s", reason)
        while not stopping:
            time.sleep(1.0)
        return 0

    config = get_config()
    sim_config = get_simulator_config()
    settings = RealtimeSettings.from_config(config, sim_config)
    if not settings.enabled:
        return idle("simulator.yaml realtime.enabled가 false")
    missing = missing_inputs(config)
    if missing:
        return idle(f"배치 데이터가 없다 {[str(p) for p in missing]}")

    api_url = os.environ.get("API_URL", DEFAULT_API_URL)
    api = HttpApi(api_url)
    while not api.health():
        if stopping:
            return 0
        logger.info("API(%s) 응답을 기다린다", api_url)
        time.sleep(2.0)

    # 시뮬레이터는 pandas·카탈로그를 읽으므로 여기서 import한다
    import pandas as pd

    from src.simulator.factory import build_for_abtest

    users = pd.read_parquet(get_path("users", config))
    simulator = build_for_abtest(config, pd.DataFrame(), pd.DataFrame(), users)
    start = start_time(settings, get_path("live_events", config))
    clock = SimulationClock(start, settings.time_scale)
    logger.info(
        "실시간 시뮬레이터 시작: 시뮬레이션 시각 %s, 실제 1초 = %.0f초, 초당 추천 %.1f회",
        start.isoformat(),
        settings.time_scale,
        settings.requests_per_second,
    )
    driver = RealtimeDriver(simulator, api, clock, settings, make_rng("realtime-driver"))
    stats = run(driver, settings, lambda: stopping)
    logger.info("실시간 시뮬레이터 종료: %s", stats.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

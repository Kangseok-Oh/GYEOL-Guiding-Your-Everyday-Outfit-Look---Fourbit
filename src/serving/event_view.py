"""서빙이 들고 있는 이벤트 로그와, 그것으로 만드는 cold start 폴백·로그 시계 (D).

decisions.md "이벤트 로그 재집계". 배치 로그(paths.events)는 만들 때 한 번 읽고, 실시간 로그
(paths.live_events)는 refresh()마다 마지막으로 읽은 위치 뒤에 덧붙은 줄만 읽는다. 새 이벤트가
있으면 인기·트렌딩 폴백과 로그 시계(지금과 로그 마지막 이벤트 직후 중 이른 쪽)를 다시 만들어
한 번에 바꾼다. 요청 처리 중에는 바뀌기 전이나 후 중 한쪽 값만 보인다.

API는 recommendation.log_refresh_seconds마다 백그라운드에서 refresh()를 부른다 (src/serving/app.py).
오프라인 러너는 이벤트를 직접 넘기고 refresh()를 부르지 않아 as_of 기준이 고정된다.
A/B 시뮬레이션은 실험 이벤트를 파일 대신 extend()로 메모리에 덧붙인다
(src/recommendation/pipeline.py).
"""

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import get_path
from src.contracts.features import OnlineUserFeatures
from src.feature_store.event_log import read_events, read_live_events_from
from src.recommendation.reranking.cold_start import ColdStartFallback, FallbackItem
from src.serving.catalog import Catalog
from src.serving.stubs import stub_popular_items

logger = logging.getLogger(__name__)

LOG_COLUMNS = ["event_type", "product_id", "timestamp"]  # 인기 집계·시계 기준에 필요한 컬럼


def log_clock(clock: Callable[[], datetime], events: pd.DataFrame | None) -> Callable[[], datetime]:
    """지금과 이벤트 로그 마지막 이벤트 직후 중 이른 쪽을 돌려주는 시계. 로그가 없으면 clock 그대로.

    상품 등록일과 이벤트는 시뮬레이션 기간의 날짜다. 로그가 현재보다 과거에 끝나면
    실제 현재 시각 기준으로는 신규 상품도 최근 인기 구간도 비므로, 로그 끝에 맞춘다.
    마지막 시각은 만들 때 정한다. 실행 중 반영은 EventLogView.refresh()가 시계를 새로 만들어 한다.
    """
    if events is None or events.empty:
        return clock
    log_end = events["timestamp"].max().to_pydatetime() + timedelta(microseconds=1)
    return lambda: min(clock(), log_end)


def build_cold_start(
    config: dict[str, Any], catalog: Catalog, now: datetime, events: pd.DataFrame | None
) -> ColdStartFallback:
    """events로 now 기준 인기·트렌딩·셀별 인기를 집계한다. 로그가 없으면 stub 인기 순서를 쓴다."""
    if events is None or events.empty:
        rec = config["recommendation"]
        logger.warning("이벤트 로그 %s가 없어 cold start 폴백에 stub 인기 순서를 쓴다",
                       get_path("events", config))  # fmt: skip
        return ColdStartFallback(
            popular=stub_popular_items(catalog),
            trending=[],
            min_events=int(rec["reranking"]["cold_start_min_events"]),
            limit=int(rec["candidate_n"]),
        )
    return ColdStartFallback.from_events(events, now, config, catalog.all())


class EventLogView:
    """cold start 폴백(is_cold·items)과 로그 시계(now). 새 이벤트는 refresh()로 반영한다."""

    def __init__(
        self,
        config: dict[str, Any],
        catalog: Catalog,
        clock: Callable[[], datetime],
        batch: pd.DataFrame | None,
        live_path: Path | None = None,
    ) -> None:
        """batch는 고정 로그. live_path를 주면 처음부터 읽고, 이후 refresh()로 이어 읽는다."""
        self._config = config
        self._catalog = catalog
        self._clock = clock
        self._batch = batch[LOG_COLUMNS] if batch is not None else None
        self._live_path = live_path
        self._live: pd.DataFrame | None = None
        self._offset = 0
        self._lock = threading.Lock()  # refresh() 동시 호출 방지 (조회는 잠그지 않는다)
        self._now: Callable[[], datetime]
        self._cold_start: ColdStartFallback
        if live_path is not None:
            self._read_live()
        self._rebuild()

    @classmethod
    def from_config(
        cls, config: dict[str, Any], catalog: Catalog, clock: Callable[[], datetime]
    ) -> "EventLogView":
        """paths.events를 고정 로그로, paths.live_events를 이어 읽을 실시간 로그로 쓴다 (API)."""
        batch = read_events(get_path("events", config), None, LOG_COLUMNS)
        return cls(config, catalog, clock, batch, get_path("live_events", config))

    def events(self) -> pd.DataFrame | None:
        """지금까지 읽은 배치 + 실시간 이벤트 (LOG_COLUMNS). 없으면 None."""
        parts = [df for df in (self._batch, self._live) if df is not None and not df.empty]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)

    def now(self) -> datetime:
        """신규 상품 판단·인기 집계 기준 시각 (log_clock)."""
        return self._now()

    def is_cold(self, features: OnlineUserFeatures) -> bool:
        return self._cold_start.is_cold(features)

    def items(self, features: OnlineUserFeatures | None = None) -> list[FallbackItem]:
        return self._cold_start.items(features)

    def refresh(self) -> int:
        """실시간 로그에 새로 붙은 이벤트로 폴백·시계를 다시 만들고, 읽은 이벤트 수를 돌려준다."""
        if self._live_path is None:
            return 0
        with self._lock:
            added, reset = self._read_live()
            if added or reset:
                self._rebuild()
            return added

    def extend(self, events: pd.DataFrame) -> None:
        """고정 로그 뷰에 이벤트를 메모리로 덧붙이고 폴백·시계를 다시 만든다 (A/B 시뮬레이션).

        실시간 로그를 읽는 뷰(API)에는 쓰지 않는다. 파일을 다시 읽을 때 덧붙인 이벤트가 사라진다.
        """
        if self._live_path is not None:
            raise RuntimeError("실시간 로그를 읽는 뷰에는 extend()를 쓰지 않는다 (refresh() 사용)")
        if events.empty:
            return
        with self._lock:
            new = events[LOG_COLUMNS]
            live = self._live
            self._live = new if live is None else pd.concat([live, new], ignore_index=True)
            self._rebuild()

    def _read_live(self) -> tuple[int, bool]:
        """새로 읽은 이벤트 수와, 로그가 줄어 이전 실시간 이벤트를 버렸는지를 돌려준다."""
        assert self._live_path is not None
        new, offset = read_live_events_from(self._live_path, self._offset)
        reset = offset < self._offset
        if reset:
            logger.warning("실시간 이벤트 로그 %s가 줄어 처음부터 다시 읽는다", self._live_path)
            self._live = None
        self._offset = offset
        if new.empty:
            return 0, reset
        new = new[LOG_COLUMNS]
        self._live = new if self._live is None else pd.concat([self._live, new], ignore_index=True)
        return len(new), reset

    def _rebuild(self) -> None:
        events = self.events()
        now = log_clock(self._clock, events)
        cold_start = build_cold_start(self._config, self._catalog, now(), events)
        self._now, self._cold_start = now, cold_start

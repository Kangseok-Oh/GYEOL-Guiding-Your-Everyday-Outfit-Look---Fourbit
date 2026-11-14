"""실시간 이벤트 로그 (D). decisions.md "실시간 이벤트 저장".

POST /api/events가 받은 이벤트를 paths.live_events(JSON Lines)에 한 줄씩 덧붙인다.
배치 로그(paths.events, 시뮬레이터 출력)는 읽기 전용으로 두고, 서비스 중 이벤트는 이 파일에만 쓴다.
이벤트 로그를 읽는 쪽(CT 모니터, 재학습 job, cold start 인기 집계)은 read_events로 둘을 합쳐 읽는다.

- 한 프로세스(uvicorn 워커 1개) 안의 동시 요청은 잠금으로 줄 단위가 섞이지 않게 한다.
- 쓰다가 프로세스가 죽어 마지막 줄이 깨지면 읽을 때 그 줄만 건너뛴다.
- 배치 로그를 다시 만들면 이전 실시간 로그는 다른 시뮬레이션의 이벤트이므로 지운다.
"""

import json
import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import get_path
from src.contracts.schemas import Event

logger = logging.getLogger(__name__)

EVENT_COLUMNS = [name for name in Event.model_fields]
TIMEZONE = "Asia/Seoul"


class EventLogWriter:
    def __init__(self, path: Path) -> None:
        """디렉터리를 만들고 쓸 수 있는지 확인한다. 쓸 수 없으면 서버 시작 때 실패한다."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.access(path.parent, os.W_OK):
            raise PermissionError(
                f"실시간 이벤트 로그 디렉터리 {path.parent}에 쓸 수 없다. "
                "Docker에서는 호스트의 data/live를 컨테이너 사용자(uid 1000)가 "
                "쓸 수 있게 한다 (README)"
            )
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def append(self, events: Sequence[Event]) -> None:
        lines = "".join(event.model_dump_json() + "\n" for event in events)
        with self._lock, self._path.open("a", encoding="utf-8") as f:
            f.write(lines)


def read_live_events(path: Path) -> pd.DataFrame:
    """JSON Lines 실시간 로그 → Event 컬럼 DataFrame. 파일이 없으면 빈 DataFrame."""
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("실시간 이벤트 로그 %s:%d줄을 읽지 못해 건너뛴다", path, lineno)
    return _to_frame(rows)


def read_live_events_from(path: Path, offset: int) -> tuple[pd.DataFrame, int]:
    """offset(바이트) 뒤에 덧붙은 줄 중 줄바꿈까지 다 쓴 줄만 읽고, 다음에 읽을 위치를 돌려준다.

    쓰는 중인 마지막 줄은 다음 호출에서 읽는다. 파일이 없거나 offset보다 짧으면
    (로그를 지우고 다시 만듦) 처음부터 읽은 결과와 위치를 돌려주므로, 호출한 쪽은 반환 위치가
    offset보다 작으면 이전에 읽은 실시간 이벤트를 버린다.
    """
    if not path.exists():
        return _to_frame([]), 0
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() < offset:
            offset = 0
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    rows: list[dict[str, Any]] = []
    for line in data[:end].decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("실시간 이벤트 로그 %s에서 깨진 줄을 건너뛴다 (위치 %d 뒤)",
                           path, offset)  # fmt: skip
    return _to_frame(rows), offset + end


def _to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601").dt.tz_convert(
        TIMEZONE
    )
    df["position"] = df["position"].astype("Int64")
    return df


def read_events(
    batch_path: Path, live_path: Path | None, columns: Sequence[str] | None = None
) -> pd.DataFrame | None:
    """배치 로그(parquet) 뒤에 실시간 로그를 붙여 읽는다. 둘 다 없으면 None.

    columns를 주면 그 컬럼만 돌려준다. timestamp는 둘 다 Asia/Seoul 기준으로 맞춘다.
    """
    cols = list(columns) if columns is not None else EVENT_COLUMNS
    parts = []
    if batch_path.exists():
        batch = pd.read_parquet(batch_path, columns=cols)
        if "timestamp" in batch:
            batch["timestamp"] = batch["timestamp"].dt.tz_convert(TIMEZONE)
        parts.append(batch)
    if live_path is not None and live_path.exists():
        live = read_live_events(live_path)[cols]
        if not live.empty:
            parts.append(live)
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return pd.concat(parts, ignore_index=True)


def read_all_events(
    config: dict[str, Any], columns: Sequence[str] | None = None
) -> pd.DataFrame | None:
    """paths.events와 paths.live_events를 합쳐 읽는다. 둘 다 없으면 None."""
    return read_events(get_path("events", config), get_path("live_events", config), columns)

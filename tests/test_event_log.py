import copy
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.common.config import PROJECT_ROOT, get_config, get_path
from src.common.settings import get_settings
from src.contracts.schemas import Event, EventType
from src.feature_store import event_log
from src.feature_store.event_log import (
    EVENT_COLUMNS,
    EventLogWriter,
    read_all_events,
    read_events,
    read_live_events,
)
from src.pipeline.monitor.trigger import RetrainTrigger
from src.serving.app import app
from tests.conftest import ISOLATED_PATHS

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 3, 12, 0, tzinfo=KST)


def _view(i: int, at: datetime = T0) -> Event:
    return Event(
        event_id=f"E{i}", user_id="U1", session_id="S1", event_type=EventType.VIEW,
        product_id="P1", timestamp=at,
    )  # fmt: skip


def _impression(i: int) -> Event:
    return Event(
        event_id=f"E{i}", user_id="U1", session_id="S1", event_type=EventType.IMPRESSION,
        product_id="P2", position=3, timestamp=T0,
    )  # fmt: skip


def _batch(path: Path, n: int, start: datetime) -> Path:
    stamps = [start + timedelta(minutes=i) for i in range(n)]
    pd.DataFrame(
        {
            "event_id": [f"B{i}" for i in range(n)],
            "user_id": "U2",
            "session_id": "S9",
            "event_type": "view",
            "product_id": "P3",
            "query": None,
            "position": pd.Series([None] * n, dtype="Int64"),
            "timestamp": pd.Series(stamps, dtype="datetime64[ns, Asia/Seoul]"),
        }
    ).to_parquet(path)
    return path


def test_writer_appends_and_reader_restores_events(tmp_path: Path) -> None:
    writer = EventLogWriter(tmp_path / "live" / "events.jsonl")  # 디렉터리가 없으면 만든다
    writer.append([_view(1)])
    writer.append([_impression(2), _view(3, T0 + timedelta(seconds=5))])

    df = read_live_events(writer.path)
    assert list(df.columns) == EVENT_COLUMNS
    assert df["event_id"].tolist() == ["E1", "E2", "E3"]
    assert df["position"].tolist()[1] == 3 and pd.isna(df["position"].tolist()[0])
    assert str(df["timestamp"].dt.tz) == "Asia/Seoul"
    assert df["timestamp"].iloc[2] == pd.Timestamp(T0 + timedelta(seconds=5))


def test_reader_skips_broken_last_line(tmp_path: Path) -> None:
    writer = EventLogWriter(tmp_path / "events.jsonl")
    writer.append([_view(1)])
    with writer.path.open("a", encoding="utf-8") as f:
        f.write('{"event_id": "E2", "user_')  # 쓰다가 프로세스가 죽은 경우
    assert read_live_events(writer.path)["event_id"].tolist() == ["E1"]


def test_writer_fails_when_directory_is_not_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # chmod로 쓰기를 막는 방식은 Windows와 root 계정에서 막히지 않아, 권한 확인 결과를 바꿔 검사한다
    monkeypatch.setattr(event_log.os, "access", lambda path, mode: False)
    with pytest.raises(PermissionError, match="쓸 수 없다"):
        EventLogWriter(tmp_path / "locked" / "events.jsonl")


def test_read_events_concatenates_batch_then_live(tmp_path: Path) -> None:
    batch = _batch(tmp_path / "events.parquet", 2, T0 - timedelta(days=1))
    live = tmp_path / "events.jsonl"
    assert read_events(batch.with_name("missing.parquet"), live) is None

    EventLogWriter(live).append([_view(1)])
    df = read_events(batch, live)
    assert df is not None
    assert df["event_id"].tolist() == ["B0", "B1", "E1"]
    assert str(df["timestamp"].dt.tz) == "Asia/Seoul" and df["timestamp"].is_monotonic_increasing

    only_ts = read_events(batch, live, columns=["timestamp"])
    assert only_ts is not None and list(only_ts.columns) == ["timestamp"] and len(only_ts) == 3
    only_live = read_events(batch.with_name("missing.parquet"), live)
    assert only_live is not None and only_live["event_id"].tolist() == ["E1"]


def test_read_all_events_uses_config_paths(tmp_path: Path) -> None:
    config = copy.deepcopy(get_config())
    config["paths"]["events"] = str(_batch(tmp_path / "events.parquet", 1, T0))
    config["paths"]["live_events"] = str(tmp_path / "events.jsonl")
    EventLogWriter(get_path("live_events", config)).append([_view(1)])
    df = read_all_events(config, columns=["event_id"])
    assert df is not None and df["event_id"].tolist() == ["B0", "E1"]


def test_ct_trigger_counts_live_events(tmp_path: Path) -> None:
    batch = _batch(tmp_path / "events.parquet", 3, T0 - timedelta(days=1))
    live = tmp_path / "events.jsonl"
    EventLogWriter(live).append([_view(i, T0 + timedelta(minutes=i)) for i in range(4)])
    trigger = RetrainTrigger(
        models_dir=tmp_path / "models", events_path=batch, new_log_threshold=10,
        metric_thresholds={}, live_events_path=live,
    )  # fmt: skip
    timestamps = trigger._timestamps()
    assert len(timestamps) == 7 and int((timestamps >= T0).sum()) == 4


@pytest.fixture
def client() -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEATURE_STORE_BACKEND", "memory")
        get_settings.cache_clear()
        with TestClient(app) as c:
            yield c
    get_settings.cache_clear()


def test_events_api_writes_live_log(client: TestClient) -> None:
    path = get_path("live_events")
    before = len(read_live_events(path))
    events = [
        {"event_id": "E900", "user_id": "U900", "session_id": "S900", "event_type": "impression",
         "product_id": "P1", "position": 1, "timestamp": "2026-11-03T12:00:00+09:00"},
        {"event_id": "E901", "user_id": "U900", "session_id": "S900", "event_type": "search",
         "query": "검정 니트", "timestamp": "2026-11-03T12:00:03+09:00"},
    ]  # fmt: skip
    assert client.post("/api/events", json={"events": events}).json() == {"accepted": 2}
    df = read_live_events(path)
    assert len(df) == before + 2
    assert df["event_id"].tolist()[-2:] == ["E900", "E901"]
    assert df["query"].tolist()[-1] == "검정 니트"


@pytest.mark.parametrize("key", sorted(ISOLATED_PATHS))
def test_tests_do_not_touch_repository_data(key: str) -> None:
    """conftest가 데이터·모델 경로를 저장소 밖 임시 경로로 바꿨는지 확인한다."""
    assert not get_path(key).is_relative_to(PROJECT_ROOT)

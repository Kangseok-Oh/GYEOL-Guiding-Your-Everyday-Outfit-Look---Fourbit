"""이벤트 로그 재집계 (src/serving/event_view.py, decisions.md "이벤트 로그 재집계")."""

import asyncio
import copy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.common.config import get_config
from src.contracts.recommendation import Reason
from src.contracts.schemas import Event, EventType
from src.feature_store.event_log import EventLogWriter, read_live_events_from
from src.serving.app import _refresh_event_log
from src.serving.catalog import Catalog, load_catalog
from src.serving.container import build_services
from src.serving.event_view import EventLogView

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 10, 12, tzinfo=KST)
LOG_END = NOW - timedelta(days=30)  # 시뮬레이션 로그는 현재보다 과거에 끝난다


def _event(i: int, product_id: str, at: datetime, kind: EventType = EventType.PURCHASE) -> Event:
    return Event(
        event_id=f"E{i}", user_id="U1", session_id="S1", event_type=kind,
        product_id=product_id, timestamp=at,
    )  # fmt: skip


def _setup(tmp_path: Path) -> tuple[dict[str, Any], Catalog, list[str]]:
    """배치 로그에서는 ids[0]이 1위인 설정·카탈로그."""
    config = copy.deepcopy(get_config())
    catalog = load_catalog(config)
    ids = [p.product_id for p in catalog.all()[:3]]
    batch = pd.DataFrame(
        {
            "event_type": ["purchase", "view"],
            "product_id": [ids[0], ids[1]],
            "timestamp": pd.Series(
                [LOG_END, LOG_END - timedelta(hours=1)], dtype="datetime64[ns, Asia/Seoul]"
            ),  # fmt: skip
        }
    )
    config["paths"]["events"] = str(tmp_path / "events.parquet")
    config["paths"]["live_events"] = str(tmp_path / "live" / "events.jsonl")
    batch.to_parquet(config["paths"]["events"])
    return config, catalog, ids


def _top(view: EventLogView) -> str:
    return view.items()[0].product_id


def test_read_live_events_from_reads_only_finished_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    EventLogWriter(path).append([_event(1, "P1", NOW)])
    df, offset = read_live_events_from(path, 0)
    assert list(df["event_id"]) == ["E1"] and offset == path.stat().st_size

    with path.open("a", encoding="utf-8") as f:  # 쓰는 중인 줄 (줄바꿈 전)
        f.write(_event(2, "P1", NOW).model_dump_json())
    df, offset2 = read_live_events_from(path, offset)
    assert df.empty and offset2 == offset
    with path.open("a", encoding="utf-8") as f:
        f.write("\n")
    df, offset3 = read_live_events_from(path, offset2)
    assert list(df["event_id"]) == ["E2"] and offset3 == path.stat().st_size

    path.write_text("")  # 로그를 지우고 다시 만듦
    df, offset4 = read_live_events_from(path, offset3)
    assert df.empty and offset4 == 0
    assert read_live_events_from(tmp_path / "missing.jsonl", 10)[1] == 0


def test_refresh_applies_new_live_events(tmp_path: Path) -> None:
    config, catalog, ids = _setup(tmp_path)
    view = EventLogView.from_config(config, catalog, clock=lambda: NOW)
    assert _top(view) == ids[0]
    assert view.now() == LOG_END + timedelta(microseconds=1)
    assert view.refresh() == 0  # 새 이벤트 없음

    later = LOG_END + timedelta(hours=2)
    EventLogWriter(Path(config["paths"]["live_events"])).append(
        [_event(i, ids[2], later - timedelta(minutes=i)) for i in range(3)]
    )
    assert _top(view) == ids[0]  # refresh 전에는 그대로
    assert view.refresh() == 3
    assert _top(view) == ids[2]
    assert view.items()[0].reason is Reason.POPULAR
    assert view.now() == later + timedelta(microseconds=1)  # 신규 상품 기준 시각도 따라간다
    assert view.refresh() == 0


def test_live_events_at_startup_are_read_once(tmp_path: Path) -> None:
    config, catalog, ids = _setup(tmp_path)
    EventLogWriter(Path(config["paths"]["live_events"])).append(
        [_event(i, ids[2], LOG_END) for i in range(3)]
    )
    view = EventLogView.from_config(config, catalog, clock=lambda: NOW)
    assert _top(view) == ids[2]
    assert view.refresh() == 0  # 시작할 때 읽은 줄을 다시 세지 않는다
    events = view.events()
    assert events is not None and len(events) == 2 + 3


def test_shrunk_live_log_drops_previous_live_events(tmp_path: Path) -> None:
    config, catalog, ids = _setup(tmp_path)
    live = Path(config["paths"]["live_events"])
    EventLogWriter(live).append([_event(i, ids[2], LOG_END) for i in range(3)])
    view = EventLogView.from_config(config, catalog, clock=lambda: NOW)
    assert _top(view) == ids[2]

    live.write_text("")
    assert view.refresh() == 0
    assert _top(view) == ids[0]


def test_fixed_events_are_not_refreshed(tmp_path: Path) -> None:
    """오프라인 러너처럼 이벤트를 직접 주면 실시간 로그를 읽지 않는다 (as_of 고정)."""
    config, catalog, ids = _setup(tmp_path)
    EventLogWriter(Path(config["paths"]["live_events"])).append(
        [_event(i, ids[2], LOG_END) for i in range(3)]
    )
    fixed = pd.read_parquet(config["paths"]["events"])
    view = EventLogView(config, catalog, lambda: NOW, fixed)
    assert _top(view) == ids[0]
    assert view.refresh() == 0
    assert _top(view) == ids[0]


def test_no_logs_use_stub_popular_until_events_arrive(tmp_path: Path) -> None:
    config, catalog, ids = _setup(tmp_path)
    Path(config["paths"]["events"]).unlink()
    view = EventLogView.from_config(config, catalog, clock=lambda: NOW)
    assert view.items()  # stub 인기 순서
    assert view.now() == NOW

    EventLogWriter(Path(config["paths"]["live_events"])).append(
        [_event(i, ids[2], LOG_END) for i in range(3)]
    )
    assert view.refresh() == 3
    assert _top(view) == ids[2]
    assert view.now() == LOG_END + timedelta(microseconds=1)


def test_build_services_shares_view_for_cold_start(tmp_path: Path) -> None:
    config, _, ids = _setup(tmp_path)
    services = build_services(config, clock=lambda: NOW)
    rec = services.recommender.recommend("U999", 10)  # 이력 없는 사용자 → 폴백
    assert rec.items[0].product_id == ids[0]

    EventLogWriter(Path(config["paths"]["live_events"])).append(
        [_event(i, ids[2], LOG_END + timedelta(hours=1)) for i in range(3)]
    )
    assert services.event_log.refresh() == 3
    rec = services.recommender.recommend("U999", 10)
    assert rec.items[0].product_id == ids[2]


def test_refresh_loop_keeps_running_after_failure() -> None:
    calls: list[int] = []

    class _Log:
        def refresh(self) -> int:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("읽기 실패")
            return 1

    class _Services:
        event_log = _Log()

    async def run() -> None:
        task = asyncio.create_task(_refresh_event_log(_Services(), 0.001))  # type: ignore[arg-type]
        while len(calls) < 3:
            await asyncio.sleep(0.001)
        task.cancel()

    asyncio.run(run())
    assert len(calls) >= 3

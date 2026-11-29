"""CT 모니터 지표: 실시간 로그로 HitRate·CTR 계산 (src/pipeline/monitor/online_metrics.py)."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta, TrainingData
from src.contracts.schemas import Event, EventType
from src.feature_store.event_log import EventLogWriter
from src.pipeline.monitor.online_metrics import online_metrics, recommendation_lists
from src.pipeline.monitor.trigger import RetrainTrigger

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 11, 1, tzinfo=KST)


def _event(i: int, user: str, session: str, kind: str, pid: str, minutes: float,
           position: int | None = None) -> Event:  # fmt: skip
    return Event(event_id=f"E{i}", user_id=user, session_id=session, event_type=EventType(kind),
                 product_id=pid, position=position,
                 timestamp=T0 + timedelta(minutes=minutes))  # fmt: skip


def _request(start: int, user: str, session: str, pids: list[str], minutes: float) -> list[Event]:
    return [_event(start + i, user, session, "impression", p, minutes, i + 1)
            for i, p in enumerate(pids)]  # fmt: skip


def _log() -> list[Event]:
    return [
        *_request(0, "U1", "S1", ["P1", "P2", "P3"], 0),
        _event(10, "U1", "S1", "view", "P2", 1),
        _event(11, "U1", "S1", "purchase", "P2", 2),  # 첫 추천의 상품을 산다 → hit
        *_request(20, "U1", "S1", ["P4", "P5", "P6"], 3),  # 그 뒤 추천: 이후 구매 없음
        *_request(30, "U2", "S2", ["P7", "P8", "P9"], 0),
        _event(40, "U2", "S2", "purchase", "P1", 1),  # 노출 안 된 상품을 산다
        _event(41, "U3", "S3", "purchase", "P7", 0),  # 다른 세션의 구매는 세지 않는다
    ]


def _frame(events: list[Event]) -> pd.DataFrame:
    return pd.DataFrame([e.model_dump(mode="json") for e in events]).assign(
        timestamp=lambda d: pd.to_datetime(d["timestamp"]).dt.tz_convert("Asia/Seoul"),
    )


def test_recommendation_lists_group_requests_and_later_purchases() -> None:
    lists, relevant = recommendation_lists(_frame(_log()))
    assert lists == [["P1", "P2", "P3"], ["P4", "P5", "P6"], ["P7", "P8", "P9"]]
    assert relevant == [{"P2"}, set(), {"P1"}]


def test_online_metrics_hitrate_ctr_and_min_requests() -> None:
    window = _frame(_log())
    result = online_metrics(window, k=50, min_requests=3)
    assert result.n_requests == 3 and result.n_impressions == 9
    # 구매가 있었던 추천 2건(U1 첫 추천 hit, U2 miss)만 센다. 구매 없는 U1 둘째 추천은 빠진다
    assert result.metrics["hitrate_at_50"] == pytest.approx(1 / 2)
    assert result.metrics["ctr"] == pytest.approx(1 / 9)  # P2 view 1건
    assert online_metrics(window, k=50, min_requests=4).metrics == {}
    later = online_metrics(window, k=50, min_requests=1, since=T0 + timedelta(minutes=3))
    assert later.n_requests == 1 and later.metrics["hitrate_at_50"] == 0.0  # 구매 없음 → 0


def _models(tmp_path: Path, data_end: datetime) -> Path:
    models = tmp_path / "models"
    path = models / "two_tower" / "v1"
    path.mkdir(parents=True)
    meta = ModelMeta(model="two_tower", version=1, created_at=T0,
                     data=TrainingData(train_end=data_end, valid_end=data_end, n_events=1),
                     metrics={}, params={})  # fmt: skip
    (path / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    (models / "two_tower" / CURRENT_FILE).write_text("v1\n", encoding="utf-8")
    return models


def test_measure_metrics_reads_live_log_after_model_data(tmp_path: Path) -> None:
    live = tmp_path / "live.jsonl"
    EventLogWriter(live).append(_log())
    trigger = RetrainTrigger(
        _models(tmp_path, T0 + timedelta(minutes=3)), tmp_path / "events.parquet", 10,
        {"hitrate_at_50": 0.20}, live_events_path=live, recommend_k=50, min_requests=1,
    )  # fmt: skip
    measured = trigger.measure_metrics()
    assert measured.n_requests == 1  # 학습 데이터 끝 이전 추천은 뺀다
    report = trigger.check(T0 + timedelta(hours=1), measured.metrics)
    assert report.degraded == ["hitrate_at_50"] and report.request is not None
    assert report.request.reason == "metric_drop"


def test_measure_metrics_without_live_log(tmp_path: Path) -> None:
    trigger = RetrainTrigger(_models(tmp_path, T0), tmp_path / "events.parquet", 10, {},
                             live_events_path=tmp_path / "missing.jsonl")  # fmt: skip
    assert trigger.measure_metrics().metrics == {}

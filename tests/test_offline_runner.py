import copy
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import get_config
from src.contracts.pipeline import STRATEGY_POPULAR
from src.contracts.recommendation import Reason
from src.contracts.schemas import EventType
from src.recommendation.pipeline import OfflineRunner, events_from_frame, results_to_frame
from src.serving.catalog import load_catalog

KST = ZoneInfo("Asia/Seoul")
AS_OF = datetime(2026, 11, 3, tzinfo=KST)
COLD_REASONS = {Reason.POPULAR, Reason.TRENDING, Reason.NEW_ITEM, Reason.MAB_EXPLORATION}


def _views(
    user: str, pids: list[str], start: datetime, session: str = "S1"
) -> list[dict[str, object]]:
    return [
        {"event_id": f"E{user[1:]}{start:%d%H}{i:03d}", "user_id": user, "session_id": session,
         "event_type": "view", "product_id": pid, "query": None, "position": None,
         "timestamp": start + timedelta(minutes=i)}
        for i, pid in enumerate(pids)
    ]  # fmt: skip


@pytest.fixture(scope="module")
def pids() -> list[str]:
    return [p.product_id for p in load_catalog(get_config()).all()]


def _events(pids: list[str]) -> pd.DataFrame:
    past, future = AS_OF - timedelta(hours=3), AS_OF + timedelta(hours=1)
    rows = (
        _views("U1", pids[:6], past)  # as_of 전에 이력 6개 → 3-Stage 경로
        + _views("U2", pids[:2], past)  # as_of 전 이력 2개
        + _views("U2", pids[:6], future, session="S2")  # as_of 이후 이력은 피처에 들어가면 안 된다
        + _views("U3", [pids[100]] * 30, future)  # as_of 이후에만 인기인 상품
    )
    return pd.DataFrame(rows)


def test_future_events_do_not_reach_features(pids: list[str]) -> None:
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    store = runner.services.feature_store
    assert store.get("U1").n_events_total == 6
    assert store.get("U2").n_events_total == 2
    assert store.get("U3").n_events_total == 0


def test_cold_and_warm_users_take_their_paths(pids: list[str]) -> None:
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    warm, cold = runner.run(["U1", "U2"], n=10, with_trace=True)
    assert warm.trace is not None and len(warm.trace.candidates) > 0
    assert cold.trace is not None and cold.trace.candidates == []
    assert {i.reason for i in cold.items} <= COLD_REASONS


def test_popularity_ignores_future_events(pids: list[str]) -> None:
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    [result] = runner.run(["U9"], n=10)
    popular = [i.product_id for i in result.items if i.reason is Reason.POPULAR]
    assert popular and set(popular) <= set(pids[:6])
    assert pids[100] not in {i.product_id for i in result.items if i.reason is not Reason.NEW_ITEM}


def test_same_input_gives_same_output(pids: list[str]) -> None:
    def run() -> pd.DataFrame:
        runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
        return results_to_frame(runner.run(["U1", "U2", "U9"], n=10))

    pd.testing.assert_frame_equal(run(), run())


def test_results_to_frame_ranks_from_one(pids: list[str]) -> None:
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    frame = results_to_frame(runner.run(["U1", "U9"], n=5, strategy=STRATEGY_POPULAR))
    assert list(frame.columns) == [
        "user_id", "strategy", "rank", "product_id", "score", "reason", "is_exploration"
    ]  # fmt: skip
    assert frame.groupby("user_id")["rank"].apply(list).to_dict() == {
        "U1": [1, 2, 3, 4, 5],
        "U9": [1, 2, 3, 4, 5],
    }
    assert set(frame["strategy"]) == {STRATEGY_POPULAR}


def test_events_from_frame_reads_parquet_nulls(tmp_path: Path, pids: list[str]) -> None:
    rows = [
        {"event_id": "E1", "user_id": "U1", "session_id": "S1", "event_type": "search",
         "product_id": None, "query": "니트", "position": None, "timestamp": AS_OF},
        {"event_id": "E2", "user_id": "U1", "session_id": "S1", "event_type": "impression",
         "product_id": pids[0], "query": None, "position": 3, "timestamp": AS_OF},
    ]  # fmt: skip
    path = tmp_path / "events.parquet"
    pd.DataFrame(rows).to_parquet(path)
    search, impression = events_from_frame(pd.read_parquet(path))
    assert search.event_type is EventType.SEARCH and search.product_id is None
    assert impression.event_type is EventType.IMPRESSION and impression.position == 3
    assert impression.query is None


def test_naive_as_of_is_rejected(pids: list[str]) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        OfflineRunner.from_events(get_config(), _events(pids), datetime(2026, 11, 3))


def _ingest(runner: OfflineRunner, rows: list[dict[str, object]]) -> None:
    runner.services.feature_store.ingest(events_from_frame(pd.DataFrame(rows)))


def _popular(runner: OfflineRunner, user: str = "U9") -> list[str]:
    result = runner.services.recommender.recommend(user, 10)
    return [i.product_id for i in result.items if i.reason is Reason.POPULAR]


def test_ingested_events_reach_features_immediately(pids: list[str]) -> None:
    """A/B 실험 이벤트는 다음 추천부터 피처에 반영된다 (cold start → 3-Stage)."""
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    runner.advance(AS_OF + timedelta(minutes=1))
    _ingest(runner, _views("U2", pids[10:13], AS_OF + timedelta(minutes=1), session="S3"))
    assert runner.services.feature_store.get("U2").n_events_total == 5
    result = runner.services.recommender.recommend("U2", 10, with_trace=True)
    assert result.trace is not None and len(result.trace.candidates) > 0


def test_popularity_follows_simulation_every_refresh_interval(pids: list[str]) -> None:
    config = copy.deepcopy(get_config())
    config["recommendation"]["log_refresh_seconds"] = 60
    runner = OfflineRunner.from_events(config, _events(pids), AS_OF)
    assert pids[100] not in _popular(runner)

    _ingest(runner, _views("U5", [pids[100]] * 30, AS_OF + timedelta(seconds=1)))
    runner.advance(AS_OF + timedelta(seconds=40))  # 재집계 주기 전
    assert pids[100] not in _popular(runner)
    runner.advance(AS_OF + timedelta(hours=1))  # 1분 간격 30건이 모두 지난 시각
    assert _popular(runner)[0] == pids[100]
    assert runner.now() == AS_OF + timedelta(hours=1)


def test_events_after_simulation_time_are_not_counted(pids: list[str]) -> None:
    """반응 이벤트가 시뮬레이션 시각보다 뒤여도 인기 집계·신규 상품 기준은 시각을 넘지 않는다."""
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    _ingest(runner, _views("U5", [pids[100]] * 30, AS_OF + timedelta(hours=1)))
    now = AS_OF + timedelta(minutes=2)
    runner.advance(now)
    assert pids[100] not in _popular(runner)
    assert runner.services.event_log.now() == now


def test_refresh_off_when_interval_is_zero(pids: list[str]) -> None:
    config = copy.deepcopy(get_config())
    config["recommendation"]["log_refresh_seconds"] = 0
    runner = OfflineRunner.from_events(config, _events(pids), AS_OF)
    _ingest(runner, _views("U5", [pids[100]] * 30, AS_OF + timedelta(seconds=1)))
    runner.advance(AS_OF + timedelta(days=1))
    assert pids[100] not in _popular(runner)


def test_simulation_time_cannot_go_back(pids: list[str]) -> None:
    runner = OfflineRunner.from_events(get_config(), _events(pids), AS_OF)
    with pytest.raises(ValueError, match="as_of 이후"):
        runner.advance(AS_OF - timedelta(seconds=1))
    runner.advance(AS_OF + timedelta(hours=1))
    with pytest.raises(ValueError, match="되돌릴 수 없다"):
        runner.advance(AS_OF + timedelta(minutes=1))

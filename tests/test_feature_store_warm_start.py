"""API 시작 때 이벤트 로그로 FeatureStore를 채운다 (src/serving/warm_start.py)."""

import copy
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

from src.common.config import get_config
from src.common.settings import Settings, get_settings
from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Event, EventType
from src.feature_store.event_log import EventLogWriter
from src.feature_store.memory import InMemoryFeatureStore
from src.feature_store.redis_store import RedisFeatureStore, feature_key
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.pipeline import events_from_frame
from src.serving.app import app
from src.serving.warm_start import replay_features, warm_start
from tests.conftest import ISOLATED_PATHS

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, 12, 0, tzinfo=KST)
UPDATER = HistoryFeatureUpdater(recent_views_limit=3)


def _frame(rows: list[tuple[str, str, str, str | None, int]]) -> pd.DataFrame:
    """(user, session, event_type, product, 분) → Event 컬럼 DataFrame. 일부러 시간순이 아니다."""
    return pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(len(rows))],
            "user_id": [r[0] for r in rows],
            "session_id": [r[1] for r in rows],
            "event_type": [r[2] for r in rows],
            "product_id": [r[3] for r in rows],
            "query": [None if r[2] != "search" else "니트" for r in rows],
            "position": pd.Series(
                [1 if r[2] == "impression" else None for r in rows], dtype="Int64"
            ),  # fmt: skip
            "timestamp": pd.Series(
                [T0 + timedelta(minutes=r[4]) for r in rows], dtype="datetime64[ns, Asia/Seoul]"
            ),  # fmt: skip
        }
    )


ROWS = [
    ("U1", "S2", "view", "P5", 30),  # 새 세션: 세션 클릭 초기화
    ("U1", "S1", "impression", "P1", 0),
    ("U1", "S1", "view", "P1", 1),
    ("U1", "S1", "view", "P2", 2),
    ("U2", "S9", "search", None, 5),
    ("U1", "S1", "cart", "P2", 3),
    ("U1", "S1", "view", "P3", 4),
    ("U2", "S9", "view", "P7", 6),
    ("U3", "S8", "impression", "P1", 7),  # 노출만 받은 사용자
]


def test_replay_matches_ingesting_the_whole_log_at_once() -> None:
    df = _frame(ROWS)
    expected = InMemoryFeatureStore(UPDATER)
    expected.ingest(events_from_frame(df))
    for chunk in (1, 2, 1000):
        got = {f.user_id: f for f in replay_features(df, UPDATER, users_per_chunk=chunk)}
        assert set(got) == {"U1", "U2", "U3"}
        assert all(got[u] == expected.get(u) for u in got)
    u1 = {f.user_id: f for f in replay_features(df, UPDATER)}["U1"]
    assert u1.recent_views == ["P2", "P3", "P5"]  # 상한 3, 오래된 것 → 최신
    assert u1.session_id == "S2" and u1.session_clicks == ["P5"]
    assert u1.n_events_total == 5  # impression 제외


def test_replay_rejects_bad_chunk_size() -> None:
    with pytest.raises(ValueError):
        replay_features(_frame(ROWS), UPDATER, users_per_chunk=0)


def _config(tmp_path: Path) -> dict:  # type: ignore[type-arg]
    config = copy.deepcopy(get_config())
    config["paths"]["events"] = str(tmp_path / "events.parquet")
    config["paths"]["live_events"] = str(tmp_path / "live" / "events.jsonl")
    return config


def test_warm_start_replays_batch_and_live_log_and_drops_stale_users(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _frame(ROWS).to_parquet(config["paths"]["events"])
    live = Event(
        event_id="E100", user_id="U2", session_id="S9", event_type=EventType.VIEW,
        product_id="P8", timestamp=T0 + timedelta(hours=1),
    )  # fmt: skip
    EventLogWriter(Path(config["paths"]["live_events"])).append([live])
    store = InMemoryFeatureStore(UPDATER)
    store.replace_all([OnlineUserFeatures(user_id="U999", n_events_total=9)])

    assert warm_start(store, config, UPDATER) == 3
    assert store.get("U999") == OnlineUserFeatures(user_id="U999")  # 이전 시뮬레이션 피처는 지움
    assert store.get("U2").recent_views == ["P7", "P8"]  # 실시간 로그까지 재생
    assert store.get("U2").n_events_total == 3


def test_warm_start_without_logs_keeps_store(tmp_path: Path) -> None:
    store = InMemoryFeatureStore(UPDATER)
    store.replace_all([OnlineUserFeatures(user_id="U1", n_events_total=7)])
    assert warm_start(store, _config(tmp_path), UPDATER) == 0
    assert store.get("U1").n_events_total == 7


@pytest.fixture
def batch_log(_isolated_root: Path) -> Iterator[None]:
    """테스트용 격리 경로에 배치 로그를 둔다. 끝나면 지워 다른 테스트에 섞이지 않게 한다."""
    path = _isolated_root / ISOLATED_PATHS["events"]
    path.parent.mkdir(parents=True, exist_ok=True)
    _frame(ROWS).to_parquet(path)
    yield
    path.unlink()


def test_api_starts_with_history_from_batch_log(batch_log: None) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEATURE_STORE_BACKEND", "memory")
        get_settings.cache_clear()
        with TestClient(app) as client:
            features = client.app.state.services.feature_store.get("U1")  # type: ignore[attr-defined]
    get_settings.cache_clear()
    assert features.n_events_total == 5 and features.session_id == "S2"


@pytest.fixture
def redis_client() -> Iterator[redis.Redis]:
    """실제 Redis DB 15번 (tests/test_redis_feature_store.py와 같은 방식). 없으면 건너뛴다."""
    settings = Settings(_env_file=None)
    client = redis.Redis(host=settings.redis_host, port=settings.redis_port, db=15,
                         socket_connect_timeout=1)  # fmt: skip
    try:
        client.ping()
    except redis.RedisError:
        pytest.skip("Redis에 연결할 수 없다")
    client.flushdb()
    yield client
    client.flushdb()
    client.close()


def test_redis_replace_all_rewrites_only_feature_keys(redis_client: redis.Redis) -> None:
    store = RedisFeatureStore(redis_client, UPDATER)
    store.replace_all([OnlineUserFeatures(user_id=f"U9{i:04d}") for i in range(2500)])
    redis_client.set("gyeol:mab:stats", "keep")

    n = store.replace_all(replay_features(_frame(ROWS), UPDATER))

    assert n == 3
    assert redis_client.get(feature_key("U90000")) is None
    assert redis_client.get("gyeol:mab:stats") == b"keep"
    assert store.get("U1").recent_views == ["P2", "P3", "P5"]
    assert len(list(redis_client.scan_iter(match=feature_key("*")))) == 3

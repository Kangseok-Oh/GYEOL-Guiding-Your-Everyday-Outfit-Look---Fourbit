"""실제 Redis로 검증한다. Redis에 연결할 수 없으면 건너뛴다 (CI는 redis 서비스로 실행).

개발 데이터와 섞이지 않게 DB 15번을 쓰고 테스트 전후로 비운다.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
import redis

from src.common.config import get_config
from src.common.latency import measure_latency
from src.common.settings import Settings
from src.contracts.schemas import Event
from src.feature_store.redis_store import RedisFeatureStore
from src.serving.stubs import StubFeatureUpdater

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 1, 12, 0, tzinfo=KST)
TEST_DB = 15


@pytest.fixture
def client() -> Iterator[redis.Redis]:
    settings = Settings(_env_file=None)
    c = redis.Redis(
        host=settings.redis_host, port=settings.redis_port, db=TEST_DB, socket_connect_timeout=1
    )
    try:
        c.ping()
    except redis.RedisError:
        pytest.skip("Redis에 연결할 수 없다")
    c.flushdb()
    yield c
    c.flushdb()
    c.close()


@pytest.fixture
def store(client: redis.Redis) -> RedisFeatureStore:
    return RedisFeatureStore(client, StubFeatureUpdater())


def _view(i: int, user: str, session: str, product: str, minutes: int = 0) -> Event:
    return Event(
        event_id=f"E{i}",
        user_id=user,
        session_id=session,
        event_type="view",
        product_id=product,
        timestamp=T0 + timedelta(minutes=minutes),
    )


def test_unknown_user_returns_empty_features(store: RedisFeatureStore) -> None:
    f = store.get("U404")
    assert f.user_id == "U404"
    assert f.n_events_total == 0


def test_ingest_persists_and_session_change_resets(store: RedisFeatureStore) -> None:
    store.ingest([_view(1, "U1", "S1", "P1", 0), _view(2, "U1", "S1", "P2", 1)])
    f = store.get("U1")
    assert f.session_clicks == ["P1", "P2"]
    assert f.session_click_count == 2
    assert f.recent_views == ["P1", "P2"]

    store.ingest([_view(3, "U1", "S2", "P3", 30)])
    f = store.get("U1")
    assert f.session_id == "S2"
    assert f.session_clicks == ["P3"]  # 새 세션
    assert f.recent_views == ["P1", "P2", "P3"]  # 최근 조회는 유지
    assert f.n_events_total == 3


def test_ingest_applies_in_time_order(store: RedisFeatureStore) -> None:
    store.ingest([_view(2, "U1", "S1", "P2", 5), _view(1, "U1", "S1", "P1", 0)])
    assert store.get("U1").session_clicks == ["P1", "P2"]


def test_concurrent_ingest_loses_no_updates(store: RedisFeatureStore) -> None:
    def send(worker: int) -> None:
        for j in range(20):
            store.ingest([_view(worker * 100 + j, "U9", "S1", f"P{j}", j)])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(send, range(8)))
    assert store.get("U9").n_events_total == 8 * 20


def test_lookup_p95_within_budget(store: RedisFeatureStore) -> None:
    store.ingest([_view(i, "U1", "S1", f"P{i}", i) for i in range(20)])
    budget = get_config()["latency"]["budgets_ms"]["feature_lookup"]
    report = measure_latency(lambda: store.get("U1"))
    assert report.within(budget), f"p95={report.p95_ms:.2f}ms > {budget}ms"

"""실제 Redis로 검증한다. Redis에 연결할 수 없으면 건너뛴다 (CI는 redis 서비스로 실행).

개발 데이터와 섞이지 않게 DB 15번을 쓰고 테스트 전후로 비운다.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import redis

from src.common.settings import Settings
from src.contracts.recommendation import ScoredItem
from src.contracts.schemas import Event
from src.feature_store.mab_stats import RedisArmStatsStore
from src.recommendation.reranking.mab import ArmStats, EpsilonGreedy, MabExplorer

TEST_DB = 15
T0 = datetime(2026, 11, 4, 12, tzinfo=ZoneInfo("Asia/Seoul"))


def _item(pid: str, cat: str) -> ScoredItem:
    return ScoredItem(product_id=pid, score=0.5, category_l2=cat, registered_at=T0)


def _event(eid: str, kind: str, position: int | None = None) -> Event:
    return Event(event_id=eid, user_id="U1", session_id="S1", event_type=kind,
                 product_id="P1", position=position, timestamp=T0)  # fmt: skip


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


def test_round_trip(client: redis.Redis) -> None:
    store = RedisArmStatsStore(client)
    assert store.load() == {}
    store.add("니트", 1.0)
    store.add("니트", 0.0)
    store.add("코트", 0.0)
    assert store.load() == {"니트": ArmStats(2, 1.0), "코트": ArmStats(1, 0.0)}


def test_stats_survive_restart(client: redis.Redis) -> None:
    def explorer() -> MabExplorer:
        return MabExplorer(EpsilonGreedy(0.0), np.random.default_rng(0), RedisArmStatsStore(client))

    before = explorer()
    before.pick("U1", [_item("P1", "니트")], 1, [], lambda seq, item: False)
    before.observe([_event("E1", "impression", position=1), _event("E2", "view")])
    assert explorer().stats() == {"니트": ArmStats(1, 1.0)}  # 새 프로세스가 같은 통계로 시작한다


def test_concurrent_adds_are_not_lost(client: redis.Redis) -> None:
    store = RedisArmStatsStore(client)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.add("니트", float(i % 2)), range(200)))
    assert store.load() == {"니트": ArmStats(200, 100.0)}

"""FeatureStore 선택 (실행 환경 설정 feature_store_backend)."""

import logging
from collections.abc import Iterable
from typing import Literal, Protocol

import redis

from src.common.settings import Settings
from src.contracts.features import FeatureStore, FeatureUpdater, OnlineUserFeatures
from src.feature_store.mab_stats import RedisArmStatsStore
from src.feature_store.memory import InMemoryFeatureStore
from src.feature_store.redis_store import RedisFeatureStore
from src.recommendation.reranking.mab import ArmStatsStore

logger = logging.getLogger(__name__)

Backend = Literal["redis", "memory"]


class ReplaceableFeatureStore(FeatureStore, Protocol):
    """API가 쓰는 FeatureStore. 계약(get·ingest)에 시작 적재용 전체 교체를 더한다."""

    def replace_all(self, features: Iterable[OnlineUserFeatures]) -> int:
        """저장된 피처를 모두 지우고 features로 바꾼다. 쓴 사용자 수를 돌려준다."""
        ...


def build_feature_store(
    settings: Settings, updater: FeatureUpdater
) -> tuple[ReplaceableFeatureStore, Backend]:
    """설정에 맞는 FeatureStore와 실제로 고른 백엔드 이름을 돌려준다.

    redis: 연결이 안 되면 예외 (Docker 실행 시) / auto: 연결이 안 되면 memory로 대체하고 경고
    """
    if settings.feature_store_backend == "memory":
        return InMemoryFeatureStore(updater), "memory"

    client = redis.Redis(
        host=settings.redis_host, port=settings.redis_port, socket_connect_timeout=1
    )
    try:
        client.ping()
    except redis.RedisError:
        client.close()
        if settings.feature_store_backend == "redis":
            raise
        logger.warning(
            "Redis(%s:%s)에 연결할 수 없어 메모리 FeatureStore를 쓴다. 재시작하면 피처가 사라진다.",
            settings.redis_host,
            settings.redis_port,
        )
        return InMemoryFeatureStore(updater), "memory"
    return RedisFeatureStore(client, updater), "redis"


def build_mab_stats(settings: Settings, backend: Backend) -> ArmStatsStore | None:
    """FeatureStore가 Redis면 MAB 통계도 같은 Redis에 둔다. 메모리 백엔드면 None (메모리에만)."""
    if backend != "redis":
        return None
    return RedisArmStatsStore(redis.Redis(host=settings.redis_host, port=settings.redis_port))

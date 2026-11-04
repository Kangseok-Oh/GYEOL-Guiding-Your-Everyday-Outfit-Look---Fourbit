"""FeatureStore 선택 (실행 환경 설정 feature_store_backend)."""

import logging
from typing import Literal

import redis

from src.common.settings import Settings
from src.contracts.features import FeatureStore, FeatureUpdater
from src.feature_store.mab_stats import RedisArmStatsStore
from src.feature_store.memory import InMemoryFeatureStore
from src.feature_store.redis_store import RedisFeatureStore
from src.recommendation.reranking.mab import ArmStatsStore

logger = logging.getLogger(__name__)

Backend = Literal["redis", "memory"]


def build_feature_store(
    settings: Settings, updater: FeatureUpdater
) -> tuple[FeatureStore, Backend]:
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

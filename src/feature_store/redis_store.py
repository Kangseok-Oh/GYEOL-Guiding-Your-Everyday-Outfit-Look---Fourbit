"""Redis 기반 FeatureStore (명세: 사용자별 실시간 피처를 Redis에 저장, 조회 p95 ≤ 10ms).

키: gyeol:features:<user_id> → OnlineUserFeatures JSON. 조회는 GET 한 번이다.
갱신은 사용자별 WATCH 트랜잭션으로 해서, 여러 요청이 같은 사용자를 동시에 갱신해도 유실되지 않는다.
메모리가 차면 Redis의 allkeys-lru 정책(docker-compose.yml)이 오래된 키를 지운다.
"""

from collections import defaultdict
from collections.abc import Sequence

import redis

from src.contracts.features import FeatureUpdater, OnlineUserFeatures
from src.contracts.schemas import Event

KEY_PREFIX = "gyeol:features:"


def feature_key(user_id: str) -> str:
    return f"{KEY_PREFIX}{user_id}"


class RedisFeatureStore:
    def __init__(self, client: redis.Redis, updater: FeatureUpdater) -> None:
        self._client = client
        self._updater = updater

    def get(self, user_id: str) -> OnlineUserFeatures:
        raw = self._client.get(feature_key(user_id))
        if raw is None:
            return OnlineUserFeatures(user_id=user_id)
        return OnlineUserFeatures.model_validate_json(raw)

    def ingest(self, events: Sequence[Event]) -> None:
        by_user: dict[str, list[Event]] = defaultdict(list)
        for event in sorted(events, key=lambda e: e.timestamp):
            by_user[event.user_id].append(event)
        for user_id, user_events in by_user.items():
            self._apply(user_id, user_events)

    def _apply(self, user_id: str, events: list[Event]) -> None:
        key = feature_key(user_id)

        def update(pipe: redis.client.Pipeline) -> None:
            raw = pipe.get(key)
            state = (
                OnlineUserFeatures.model_validate_json(raw)
                if raw is not None
                else OnlineUserFeatures(user_id=user_id)
            )
            for event in events:
                state = self._updater.apply(state, event)
            pipe.multi()
            pipe.set(key, state.model_dump_json())

        self._client.transaction(update, key)

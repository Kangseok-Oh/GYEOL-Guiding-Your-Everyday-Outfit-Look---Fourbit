"""메모리 기반 FeatureStore. Redis 구현 전까지 API stub과 테스트에서 쓴다."""

from collections.abc import Iterable, Sequence

from src.contracts.features import FeatureUpdater, OnlineUserFeatures
from src.contracts.schemas import Event


class InMemoryFeatureStore:
    def __init__(self, updater: FeatureUpdater) -> None:
        self._updater = updater
        self._data: dict[str, OnlineUserFeatures] = {}

    def get(self, user_id: str) -> OnlineUserFeatures:
        return self._data.get(user_id) or OnlineUserFeatures(user_id=user_id)

    def ingest(self, events: Sequence[Event]) -> None:
        for event in sorted(events, key=lambda e: e.timestamp):
            self._data[event.user_id] = self._updater.apply(self.get(event.user_id), event)

    def replace_all(self, features: Iterable[OnlineUserFeatures]) -> int:
        """저장된 피처를 모두 features로 바꾼다 (API 시작 적재, src/serving/warm_start.py)."""
        self._data = {f.user_id: f for f in features}
        return len(self._data)

"""API 시작 때 이벤트 로그 전체로 FeatureStore를 채운다 (D). decisions.md "FeatureStore 시작 적재".

FeatureStore는 POST /api/events로 받은 이벤트만 반영하므로, 비어 있는 채로 시작하면 배치 로그에
이력이 있는 사용자도 cold start 폴백만 받는다. 시작할 때 배치 로그(paths.events)와 실시간 로그
(paths.live_events)를 시간순으로 재생해 사용자별 피처를 만들고 저장소 내용을 그 결과로 바꾼다.

- 재생은 서빙과 같은 FeatureUpdater(C)를 쓴다. 오프라인 러너가 as_of 이전 로그를 재생하는 것과
  같은 방식이다 (src/recommendation/pipeline.py OfflineRunner.from_events).
- 실시간 로그까지 재생하므로 결과는 그동안 ingest된 상태와 같다. Redis에 남아 있던 피처는
  지우고 새로 쓴다. 배치 로그를 다시 만들어 실시간 로그가 지워졌을 때 이전 시뮬레이션의 피처가
  남지 않게 하기 위해서다.
- 메모리를 아끼려고 사용자를 묶음으로 나눠 재생한다. 사용자끼리는 서로 영향이 없다.
- API는 시작(lifespan)이 끝나기 전에는 요청을 받지 않으므로 재생 중에 들어오는 이벤트는 없다.
"""

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from src.contracts.features import FeatureUpdater, OnlineUserFeatures
from src.feature_store.event_log import read_all_events
from src.feature_store.factory import ReplaceableFeatureStore
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.pipeline import events_from_frame

logger = logging.getLogger(__name__)

USERS_PER_CHUNK = 1000


def replay_features(
    events: pd.DataFrame, updater: FeatureUpdater, users_per_chunk: int = USERS_PER_CHUNK
) -> list[OnlineUserFeatures]:
    """events(Event 컬럼)를 사용자별 시간순으로 updater에 적용한 최종 피처."""
    if users_per_chunk < 1:
        raise ValueError(f"users_per_chunk는 1 이상이어야 한다: {users_per_chunk}")
    users = np.sort(events["user_id"].astype(str).unique())
    features: list[OnlineUserFeatures] = []
    for start in range(0, len(users), users_per_chunk):
        chunk = users[start : start + users_per_chunk]
        part = events.loc[events["user_id"].isin(chunk)]
        store = InMemoryFeatureStore(updater)
        store.ingest(events_from_frame(part))  # 같은 사용자 이벤트는 시간순으로 적용된다
        features.extend(store.get(str(user_id)) for user_id in chunk)
    return features


def warm_start(
    store: ReplaceableFeatureStore, config: dict[str, Any], updater: FeatureUpdater
) -> int:
    """배치 + 실시간 로그로 store를 채우고 사용자 수를 돌려준다. 로그가 없으면 비우지 않고 0."""
    started = time.perf_counter()
    events = read_all_events(config)
    if events is None or events.empty:
        logger.warning("이벤트 로그가 없어 FeatureStore를 채우지 않는다")
        return 0
    n_users = store.replace_all(replay_features(events, updater))
    logger.info("FeatureStore 시작 적재: 이벤트 %d건 → 사용자 %d명 (%.1f초)",
                len(events), n_users, time.perf_counter() - started)  # fmt: skip
    return n_users

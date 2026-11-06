"""오프라인 파이프라인 러너 (계약 src/contracts/pipeline.py, C·D 공동).

API 없이 서빙과 같은 Recommender(src/serving/container.py의 build_services)로 여러 사용자를
한 번에 추천한다. 평가(A)와 A/B 테스트(B)가 쓴다.

leakage 방지 (AGENTS.md 8장): 러너는 as_of 이전(timestamp < as_of) 이벤트만으로 FeatureStore와
인기·트렌딩을 새로 만들고, 시계도 as_of로 고정한다 (신규 상품 판단, 랭킹 context).
서빙 중인 Redis 상태는 쓰지 않는다. 평가는 as_of를 test 기간 시작 시각(SplitMeta.valid_end)으로
준다.
모델은 CURRENT 버전을 한 번만 로드하고, as_of 이후 데이터로 학습한 버전
(meta.data.valid_end > as_of)은 거부한다 (src/serving/models.py).

    runner = OfflineRunner.from_events(config, events, as_of)
    results = runner.run(user_ids, n=50, with_trace=True)   # trace.candidates → Recall@300
    frame = results_to_frame(results)                       # user_id, rank, product_id, ...

TODO(C·D): 실제 FeatureUpdater(src/features/)가 생기면 from_events의 updater로 넘긴다
"""

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pandas as pd

from src.contracts.features import FeatureUpdater
from src.contracts.pipeline import RecommendationResult
from src.contracts.schemas import Event, EventType
from src.feature_store.memory import InMemoryFeatureStore
from src.serving.container import Services, build_services
from src.serving.stubs import StubFeatureUpdater

logger = logging.getLogger(__name__)


class OfflineRunner:
    def __init__(self, services: Services, as_of: datetime) -> None:
        if as_of.tzinfo is None:
            raise ValueError(f"as_of는 timezone-aware여야 한다: {as_of}")
        self._services = services
        self._as_of = as_of

    @classmethod
    def from_events(
        cls,
        config: dict[str, Any],
        events: pd.DataFrame,
        as_of: datetime,
        updater: FeatureUpdater | None = None,
    ) -> "OfflineRunner":
        """events(Event 컬럼) 중 as_of 이전 것만으로 피처·인기·트렌딩을 만든다."""
        if as_of.tzinfo is None:
            raise ValueError(f"as_of는 timezone-aware여야 한다: {as_of}")
        past = events.loc[events["timestamp"] < as_of]
        logger.info("오프라인 러너: as_of=%s, 이벤트 %d건 중 %d건 사용",
                    as_of, len(events), len(past))  # fmt: skip
        store = InMemoryFeatureStore(updater or StubFeatureUpdater())
        store.ingest(events_from_frame(past))
        services = build_services(
            config, clock=lambda: as_of, feature_store=store, events=past, models_as_of=as_of,
            with_search=False,
        )  # fmt: skip
        return cls(services, as_of)

    @property
    def as_of(self) -> datetime:
        return self._as_of

    @property
    def services(self) -> Services:
        """A/B 러너가 feedback_sink 등에 접근할 때 쓴다."""
        return self._services

    def run(
        self,
        user_ids: Sequence[str],
        n: int,
        strategy: str | None = None,
        with_trace: bool = False,
    ) -> list[RecommendationResult]:
        """strategy를 주지 않으면 config의 recommendation.strategy를 쓴다."""
        recommender = (
            self._services.get_recommender(strategy) if strategy else self._services.recommender
        )
        return [recommender.recommend(u, n, as_of=self._as_of, with_trace=with_trace)
                for u in user_ids]  # fmt: skip


def events_from_frame(df: pd.DataFrame) -> list[Event]:
    """Event 컬럼 DataFrame → Event 목록. 대량 로그라 행마다 검증하지 않는다 (schemas.py 참고)."""
    records = df.astype(object).where(df.notna(), None).to_dict("records")
    return [
        Event.model_construct(
            **(r | {"event_type": EventType(r["event_type"]),
                    "position": None if r.get("position") is None else int(r["position"])})
        )
        for r in records
    ]  # fmt: skip


def results_to_frame(results: Sequence[RecommendationResult]) -> pd.DataFrame:
    """평가용 긴 형식 표: 사용자별 추천을 순위(1부터)와 함께 한 행씩."""
    rows = [
        {
            "user_id": r.user_id,
            "strategy": r.strategy,
            "rank": rank,
            "product_id": item.product_id,
            "score": item.score,
            "reason": str(item.reason),
            "is_exploration": item.is_exploration,
        }
        for r in results
        for rank, item in enumerate(r.items, start=1)
    ]
    columns = ["user_id", "strategy", "rank", "product_id", "score", "reason", "is_exploration"]
    return pd.DataFrame(rows, columns=columns)

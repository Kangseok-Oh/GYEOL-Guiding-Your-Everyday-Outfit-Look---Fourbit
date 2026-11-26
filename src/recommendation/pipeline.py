"""오프라인 파이프라인 러너 (계약 src/contracts/pipeline.py, C·D 공동).

API 없이 서빙과 같은 Recommender(src/serving/container.py의 build_services)로 여러 사용자를
한 번에 추천한다. 평가(A)와 A/B 테스트(B)가 쓴다.

leakage 방지 (AGENTS.md 8장): 러너는 as_of 이전(timestamp < as_of) 이벤트만으로 FeatureStore와
인기·트렌딩을 새로 만들고, 시계도 as_of로 고정한다 (신규 상품 판단, 랭킹 context).
서빙 중인 Redis 상태는 쓰지 않는다. 평가는 as_of를 평가 구간 시작 시각(valid → SplitMeta.train_end,
test → valid_end)으로 준다.
모델은 CURRENT 버전을 한 번만 로드하고, as_of 이후 데이터로 학습한 버전
(meta.data.train_end > as_of)은 거부한다 (src/serving/models.py).

    runner = OfflineRunner.from_events(config, events, as_of)
    results = runner.run(user_ids, n=50, with_trace=True)   # trace.candidates → Recall@300
    frame = results_to_frame(results)                       # user_id, rank, product_id, ...

A/B 시뮬레이션 (decisions.md "A/B 시뮬레이션 시계"): 러너의 시계는 as_of에서 시작하고
advance(now)로 시뮬레이션 시각을 따라간다. services.feature_store.ingest(events)로 넣은
실험 이벤트는 피처에 바로 반영되고, 인기·트렌딩과 신규 상품 기준 시각에는 시뮬레이션 시각으로
recommendation.log_refresh_seconds마다 반영된다 (API의 실시간 로그 재집계와 같은 주기).
실험 이벤트는 파일(data/live)이나 Redis에 쓰지 않는다. as_of는 leakage 기준이라 바꾸지 않는다.

    runner = OfflineRunner.from_events(config, events, as_of)
    for req in requests:                       # 시각 순서
        runner.advance(req.now)
        rec = runner.services.get_recommender(name).recommend(req.user_id, n)
        reaction = simulator.respond(req.user_id, ids, req.now)
        runner.services.feature_store.ingest(reaction)
        runner.services.feedback_sink.observe(reaction)

updater를 주지 않으면 C의 HistoryFeatureUpdater(features.recent_views_limit)를 쓴다.
"""

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from src.contracts.features import FeatureStore, FeatureUpdater, OnlineUserFeatures
from src.contracts.pipeline import RecommendationResult
from src.contracts.schemas import Event, EventType
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.serving.container import Services, build_services
from src.serving.event_view import LOG_COLUMNS

logger = logging.getLogger(__name__)


class SimulationClock:
    """앞으로만 움직이는 시계. 오프라인 러너의 추천 구성 요소가 모두 이 시계를 본다."""

    def __init__(self, start: datetime) -> None:
        self._now = start

    def __call__(self) -> datetime:
        return self._now

    def advance(self, now: datetime) -> None:
        if now < self._now:
            raise ValueError(
                f"시뮬레이션 시각은 되돌릴 수 없다: {now} < {self._now} (요청을 시각순으로)"
            )
        self._now = now


class _RecordingFeatureStore:
    """ingest한 이벤트를 피처에 반영하고, 인기·신규 상품 재집계용으로 모아 둔다."""

    def __init__(self, store: FeatureStore) -> None:
        self._store = store
        self.pending: list[Event] = []

    def get(self, user_id: str) -> OnlineUserFeatures:
        return self._store.get(user_id)

    def ingest(self, events: Sequence[Event]) -> None:
        self._store.ingest(events)
        self.pending.extend(events)


class OfflineRunner:
    def __init__(
        self,
        services: Services,
        as_of: datetime,
        clock: SimulationClock | None = None,
        recorder: _RecordingFeatureStore | None = None,
        refresh_every: timedelta = timedelta(0),
    ) -> None:
        if as_of.tzinfo is None:
            raise ValueError(f"as_of는 timezone-aware여야 한다: {as_of}")
        self._services = services
        self._as_of = as_of
        self._clock = clock
        self._recorder = recorder
        self._refresh_every = refresh_every
        self._last_refresh = as_of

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
        store = InMemoryFeatureStore(updater or HistoryFeatureUpdater.from_config(config))
        store.ingest(events_from_frame(past))
        clock = SimulationClock(as_of)
        recorder = _RecordingFeatureStore(store)
        services = build_services(
            config, clock=clock, feature_store=recorder, events=past, models_as_of=as_of,
            with_search=False,
        )  # fmt: skip
        refresh = timedelta(seconds=float(config["recommendation"]["log_refresh_seconds"]))
        return cls(services, as_of, clock, recorder, refresh)

    def now(self) -> datetime:
        """시뮬레이션 시각. advance()를 부르지 않았으면 as_of."""
        return self._clock() if self._clock is not None else self._as_of

    def advance(self, now: datetime) -> None:
        """A/B 시뮬레이션: 시계를 now로 옮긴다.

        마지막 재집계 뒤 log_refresh_seconds(시뮬레이션 시각)가 지났고 ingest된 실험 이벤트가 있으면
        인기·트렌딩과 신규 상품 기준 시각을 다시 만든다. 0이면 재집계하지 않는다.
        """
        if self._clock is None or self._recorder is None:
            raise RuntimeError("advance()는 from_events로 만든 러너에서만 쓴다")
        if now.tzinfo is None:
            raise ValueError(f"now는 timezone-aware여야 한다: {now}")
        if now < self._as_of:
            raise ValueError(f"시뮬레이션 시각은 as_of 이후여야 한다: {now} < {self._as_of}")
        self._clock.advance(now)
        pending = self._recorder.pending
        due = now - self._last_refresh >= self._refresh_every
        if pending and self._refresh_every > timedelta(0) and due:
            frame = pd.DataFrame(
                [{"event_type": EventType(e.event_type).value, "product_id": e.product_id,
                  "timestamp": e.timestamp} for e in pending],
                columns=LOG_COLUMNS,
            )  # fmt: skip
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(
                self._as_of.tzinfo
            )
            self._services.event_log.extend(frame)
            logger.debug("A/B 시뮬레이션 재집계: %s, 실험 이벤트 %d건", now, len(pending))
            pending.clear()
            self._last_refresh = now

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

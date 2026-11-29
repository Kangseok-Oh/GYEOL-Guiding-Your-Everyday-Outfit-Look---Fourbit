"""서빙 구성 요소 조립. 실제 모델이 준비되면 이 파일에서 stub을 교체한다.

Two-Tower·DeepFM·세션 GRU는 models/<model>/CURRENT 버전이 있으면 자동으로 로드한다
(src/serving/models.py). 검색은 paths.index_dir에 FAISS 인덱스가 있으면 B의 CLIP 검색을 쓴다.
인기도 베이스라인은 C의 PopularRecommender, FeatureUpdater는 C의 HistoryFeatureUpdater를 쓴다.

추천 전략은 이름으로 고른다 (전략 패턴). API는 config의 recommendation.strategy를 쓰고,
A/B 테스트·오프라인 평가는 services.get_recommender("<이름>")으로 원하는 전략을 쓴다.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.common.config import get_path
from src.contracts.features import FeatureStore
from src.contracts.model_registry import ModelDeps
from src.contracts.pipeline import FeedbackSink, Recommender
from src.contracts.popularity import PopularityParams
from src.contracts.search import SearchEngine
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.candidate.popular_strategy import PopularRecommender
from src.recommendation.reranking.mab import ArmStatsStore, MabExplorer
from src.recommendation.reranking.new_items import NewItemInjector
from src.recommendation.reranking.simple import SimpleReRanker
from src.search.index import IDS_FILE, INDEX_FILE
from src.serving.catalog import Catalog, load_catalog
from src.serving.event_view import EventLogView
from src.serving.models import (
    Fallbacks,
    ModelSet,
    SwappableGenerator,
    SwappableRanker,
    SwappableSessionEncoder,
    load_users,
)
from src.serving.recommender import StagedRecommender
from src.serving.stubs import (
    StubCandidateGenerator,
    StubRanker,
    StubSearchEngine,
    StubSessionEncoder,
    StubTwoTowerOnlyRecommender,
    stub_popular_items,
)

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")


def now_kst() -> datetime:
    return datetime.now(KST)


@dataclass(frozen=True)
class Services:
    catalog: Catalog
    search_engine: SearchEngine
    feature_store: FeatureStore
    feedback_sink: FeedbackSink  # MAB 보상. POST /api/events와 A/B 러너가 이벤트를 넘긴다
    models: ModelSet  # CURRENT 버전 모델 (없는 모델은 stub)
    recommenders: Mapping[str, Recommender]
    default_strategy: str
    event_log: EventLogView  # cold start 폴백·신규 상품 기준 시각. API가 주기적으로 refresh()

    @property
    def recommender(self) -> Recommender:
        """config의 recommendation.strategy로 지정된 전략 (API가 쓴다)."""
        return self.get_recommender(self.default_strategy)

    def get_recommender(self, name: str) -> Recommender:
        try:
            return self.recommenders[name]
        except KeyError:
            known = ", ".join(sorted(self.recommenders))
            raise ValueError(f"알 수 없는 추천 전략 {name!r}. 가능한 값: {known}") from None


def build_search_engine(config: dict[str, Any], catalog: Catalog) -> SearchEngine:
    """paths.index_dir에 인덱스가 있으면 CLIP 검색 엔진, 없으면 stub 검색을 쓴다.

    인덱스가 있는데 읽지 못하거나, 만든 모델이 설정과 다르거나, 카탈로그에 없는 상품이 들어 있으면
    시작할 때 실패한다. 깨진 인덱스로 stub이 조용히 서빙되지 않게 한다.
    """
    index_dir = get_path("index_dir", config)
    if not (index_dir / INDEX_FILE).exists():
        logger.warning("검색 인덱스 %s가 없어 stub 검색을 쓴다 (빌드: python -m src.search.build)",
                       index_dir)  # fmt: skip
        return StubSearchEngine(catalog)
    product_ids = json.loads((index_dir / IDS_FILE).read_text(encoding="utf-8"))
    missing = [pid for pid in product_ids if pid not in catalog]
    if missing:
        raise ValueError(
            f"검색 인덱스 상품 {len(missing)}개가 카탈로그에 없다 (예: {missing[:3]}). "
            "인덱스를 다시 빌드한다: uv run python -m src.search.build"
        )
    # torch·transformers는 인덱스가 있을 때만 불러온다
    from src.search.engine import load_search_engine

    engine = load_search_engine(config)
    logger.info("CLIP 검색 엔진 로딩 완료 (%s, 상품 %d개)", index_dir, len(product_ids))
    return engine


def build_services(
    config: dict[str, Any],
    clock: Callable[[], datetime] = now_kst,
    feature_store: FeatureStore | None = None,
    events: pd.DataFrame | None = None,
    models_as_of: datetime | None = None,
    mab_stats: ArmStatsStore | None = None,
    with_search: bool = True,
) -> Services:
    """feature_store를 주지 않으면 메모리 FeatureStore를 쓴다.

    API는 src/feature_store/factory.py의 build_feature_store로 골라서 넘긴다.
    events는 인기·트렌딩 집계와 재랭킹 신규 상품 기준 시각(log_clock)에 쓰는 고정 로그다
    (오프라인 러너).
    주지 않으면 paths.events를 읽고 paths.live_events를 이어 읽는다 (services.event_log.refresh()).
    models_as_of를 주면(오프라인 러너) 모델을 한 번만 로드하고 그 시각 이후 데이터로 학습한 버전을
    거부한다.
    mab_stats를 주면 MAB 팔별 통계를 거기에 저장한다 (API: Redis). 없으면 메모리에만 둔다.
    with_search=False면 검색 엔진을 로드하지 않고 stub을 둔다 (추천만 하는 오프라인 러너).
    """
    catalog = load_catalog(config)
    event_log = (
        EventLogView.from_config(config, catalog, clock)
        if events is None
        else EventLogView(config, catalog, clock, events)
    )
    store = feature_store or InMemoryFeatureStore(HistoryFeatureUpdater.from_config(config))
    models = ModelSet(
        models_dir=get_path("models_dir", config),
        deps=ModelDeps(
            config=config, products=catalog.all(), users=load_users(config), feature_store=store
        ),  # fmt: skip
        fallbacks=Fallbacks(
            session_encoder=StubSessionEncoder(catalog),
            generator=StubCandidateGenerator(catalog),
            ranker=StubRanker(),
        ),
        as_of=models_as_of,
    )
    logger.info("추천 모델 버전 (None은 stub): %s", models.versions())
    generator = SwappableGenerator(models)
    candidate_n = int(config["recommendation"]["candidate_n"])
    explorer = MabExplorer.from_config(config, mab_stats)
    reranker = SimpleReRanker.from_config(config, explorer, event_log.now)

    strategies: list[Recommender] = [
        StagedRecommender(
            catalog=catalog,
            feature_store=store,
            generator=generator,
            ranker=SwappableRanker(models),
            reranker=reranker,
            fallback_reranker=reranker.without_exposure(),
            session_encoder=SwappableSessionEncoder(models),
            cold_start=event_log,
            candidate_n=candidate_n,
            clock=clock,
            new_items=NewItemInjector.from_config(config, catalog.all(), event_log.now),
        ),
        PopularRecommender(
            events=event_log.events,
            now=event_log.now,
            products=catalog.all(),
            feature_store=store,
            params=PopularityParams.from_config(config),
            empty_log_fallback=stub_popular_items(catalog),
        ),
        StubTwoTowerOnlyRecommender(generator, store, candidate_n, event_log, catalog),
    ]
    services = Services(
        catalog=catalog,
        search_engine=(
            build_search_engine(config, catalog) if with_search else StubSearchEngine(catalog)
        ),
        feature_store=store,
        feedback_sink=explorer,
        models=models,
        recommenders={s.name: s for s in strategies},
        default_strategy=str(config["recommendation"]["strategy"]),
        event_log=event_log,
    )
    services.get_recommender(services.default_strategy)  # 설정된 전략 이름이 틀리면 시작 시 실패
    return services

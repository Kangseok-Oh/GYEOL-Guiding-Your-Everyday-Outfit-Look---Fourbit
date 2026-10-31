"""서빙 구성 요소 조립. 실제 모델이 준비되면 이 파일에서 stub을 교체한다.

교체 예: StubSearchEngine → B의 CLIP 검색, StubCandidateGenerator → C의 Two-Tower,
InMemoryFeatureStore → Redis FeatureStore.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.contracts.features import FeatureStore
from src.contracts.pipeline import Recommender
from src.contracts.search import SearchEngine
from src.feature_store.memory import InMemoryFeatureStore
from src.recommendation.reranking.simple import SimpleReRanker
from src.serving.catalog import Catalog, load_catalog
from src.serving.recommender import StagedRecommender
from src.serving.stubs import (
    StubCandidateGenerator,
    StubFeatureUpdater,
    StubRanker,
    StubSearchEngine,
    StubSessionEncoder,
)

KST = ZoneInfo("Asia/Seoul")


def now_kst() -> datetime:
    return datetime.now(KST)


@dataclass(frozen=True)
class Services:
    catalog: Catalog
    search_engine: SearchEngine
    feature_store: FeatureStore
    recommender: Recommender


def build_services(config: dict[str, Any], clock: Callable[[], datetime] = now_kst) -> Services:
    catalog = load_catalog(config)
    store = InMemoryFeatureStore(StubFeatureUpdater())
    recommender = StagedRecommender(
        catalog=catalog,
        feature_store=store,
        generator=StubCandidateGenerator(catalog),
        ranker=StubRanker(),
        reranker=SimpleReRanker.from_config(config, clock),
        session_encoder=StubSessionEncoder(catalog),
        candidate_n=int(config["recommendation"]["candidate_n"]),
        clock=clock,
    )
    return Services(
        catalog=catalog,
        search_engine=StubSearchEngine(catalog),
        feature_store=store,
        recommender=recommender,
    )

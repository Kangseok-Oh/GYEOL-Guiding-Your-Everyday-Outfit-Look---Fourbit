"""서빙 구성 요소 조립. 실제 모델이 준비되면 이 파일에서 stub을 교체한다.

교체 예: StubSearchEngine → B의 CLIP 검색, StubCandidateGenerator → C의 Two-Tower,
StubPopularRecommender → C의 인기도 베이스라인, StubFeatureUpdater → C의 src/features/ 구현.

추천 전략은 이름으로 고른다 (전략 패턴). API는 config의 recommendation.strategy를 쓰고,
A/B 테스트·오프라인 평가는 services.get_recommender("<이름>")으로 원하는 전략을 쓴다.
"""

from collections.abc import Callable, Mapping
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
    StubPopularRecommender,
    StubRanker,
    StubSearchEngine,
    StubSessionEncoder,
    StubTwoTowerOnlyRecommender,
)

KST = ZoneInfo("Asia/Seoul")


def now_kst() -> datetime:
    return datetime.now(KST)


@dataclass(frozen=True)
class Services:
    catalog: Catalog
    search_engine: SearchEngine
    feature_store: FeatureStore
    recommenders: Mapping[str, Recommender]
    default_strategy: str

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


def build_services(
    config: dict[str, Any],
    clock: Callable[[], datetime] = now_kst,
    feature_store: FeatureStore | None = None,
) -> Services:
    """feature_store를 주지 않으면 메모리 FeatureStore를 쓴다.

    API는 src/feature_store/factory.py의 build_feature_store로 골라서 넘긴다.
    """
    catalog = load_catalog(config)
    store = feature_store or InMemoryFeatureStore(StubFeatureUpdater())
    generator = StubCandidateGenerator(catalog)
    candidate_n = int(config["recommendation"]["candidate_n"])

    strategies: list[Recommender] = [
        StagedRecommender(
            catalog=catalog,
            feature_store=store,
            generator=generator,
            ranker=StubRanker(),
            reranker=SimpleReRanker.from_config(config, clock),
            session_encoder=StubSessionEncoder(catalog),
            candidate_n=candidate_n,
            clock=clock,
        ),
        StubPopularRecommender(catalog, store),
        StubTwoTowerOnlyRecommender(generator, store, candidate_n),
    ]
    services = Services(
        catalog=catalog,
        search_engine=StubSearchEngine(catalog),
        feature_store=store,
        recommenders={s.name: s for s in strategies},
        default_strategy=str(config["recommendation"]["strategy"]),
    )
    services.get_recommender(services.default_strategy)  # 설정된 전략 이름이 틀리면 시작 시 실패
    return services

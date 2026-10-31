"""추천 파이프라인 계약.

Stage 1 CandidateGenerator (C) → Stage 2 Ranker (C) → Stage 3 ReRanker (D)
SessionEncoder (C)는 Stage 1·2에 단기 관심을 제공한다.

흐름 (서빙과 오프라인 러너가 같은 순서로 호출한다):
    session = feature_store.get(user_id).session_state()  # D: Redis에서 조회 (features.py)
    candidates = generator.generate(user_id, n, session)
    scores = ranker.score(user_id, [c.product_id ...], context)
    scored = [ScoredItem(...)]                          # D: 카탈로그에서 카테고리·등록일을 붙인다
    recs = reranker.rerank(user_id, scored, top_n)
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.schemas import ProductId, SessionId


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class SessionState(_Frozen):
    """현재 세션의 실시간 상태. Feature Store(D)가 관리한다."""

    session_id: SessionId | None = None
    recent_clicks: list[ProductId] = Field(default_factory=list)  # 오래된 것 → 최신 순


class RankingContext(_Frozen):
    """Ranker의 Context 피처 입력."""

    request_time: AwareDatetime
    session: SessionState


class Candidate(_Frozen):
    product_id: ProductId
    score: float  # Two-Tower 내적 등. 클수록 관련 높음


class ScoredItem(_Frozen):
    """Ranking 결과에 Re-ranking이 쓰는 상품 속성을 붙인 것."""

    product_id: ProductId
    score: float  # Ranker 예측값 (CTR 확률 등)
    category_l2: str  # 다양성 규칙 기준
    registered_at: AwareDatetime  # 신규 상품(7일 이내) 판별


class Reason(StrEnum):
    """추천 사유 (API 응답의 reason)."""

    PERSONALIZED = "personalized"  # 장기 선호 기반
    SESSION = "session"  # 현재 세션 관심 기반
    POPULAR = "popular"  # cold start 폴백
    TRENDING = "trending"  # cold start 폴백
    NEW_ITEM = "new_item"  # 신규 상품 노출 보장
    MAB_EXPLORATION = "mab_exploration"  # 탐색 슬롯


class RecommendedItem(_Frozen):
    product_id: ProductId
    score: float
    reason: Reason
    is_exploration: bool


class CandidateGenerator(Protocol):
    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        """후보 n개를 점수 내림차순으로 돌려준다.

        장기 선호(User Tower)와 단기 관심(SessionEncoder)의 결합은 여기서 한다.
        학습 이력이 없는 사용자는 빈 목록을 돌려준다 (cold start는 ReRanker가 처리).
        """
        ...


class Ranker(Protocol):
    def score(
        self, user_id: str, product_ids: Sequence[str], context: RankingContext
    ) -> list[float]:
        """product_ids와 같은 순서로 점수를 돌려준다. 후보 300개를 한 번에 배치 추론한다."""
        ...


class SessionEncoder(Protocol):
    def encode(self, clicks: Sequence[str]) -> NDArray[np.float32]:
        """세션 클릭 시퀀스(오래된 것 → 최신)를 1차원 임베딩으로 만든다."""
        ...

    def interest(self, clicks: Sequence[str]) -> str | None:
        """세션 관심을 사람이 읽을 수 있는 문자열로 (API의 session_interest). 클릭이 없으면 None."""
        ...


class ReRanker(Protocol):
    def rerank(
        self, user_id: str, scored_items: Sequence[ScoredItem], n: int
    ) -> list[RecommendedItem]:
        """다양성·cold start·MAB 탐색·신규 상품 규칙을 적용해 최종 n개를 돌려준다."""
        ...

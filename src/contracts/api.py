"""API 요청·응답 계약 (D → 전원). 응답 필드는 자동 채점 기준이라 변경 금지 (AGENTS.md 7장)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from src.contracts.recommendation import Reason
from src.contracts.schemas import Event, ProductId, UserId

# ---------- POST /api/search ----------


class SearchRequest(BaseModel):
    """JSON 본문. 명세 예시의 필드명(query_text, top_k)을 따른다."""

    query_text: str | None = None
    image_base64: str | None = None  # 이미지 파일 바이트를 base64로 인코딩
    top_k: Annotated[int, Field(ge=1, le=100)] = 10

    @model_validator(mode="after")
    def _require_input(self) -> "SearchRequest":
        if self.query_text is None and self.image_base64 is None:
            raise ValueError("query_text와 image_base64 중 하나 이상이 필요하다.")
        return self


class SearchResultItem(BaseModel):
    product_id: ProductId
    name: str
    score: float
    price: int


class SearchResponse(BaseModel):
    search_type: Literal["text", "image", "hybrid"]
    results: list[SearchResultItem]
    latency_ms: float
    total_count: int


# ---------- GET /api/recommend?user_id=&top_n= ----------


class RecommendationItem(BaseModel):
    product_id: ProductId
    score: float
    reason: Reason
    is_exploration: bool


class PipelineLatency(BaseModel):
    candidate_ms: float
    ranking_ms: float
    reranking_ms: float
    total_ms: float


class SessionContext(BaseModel):
    recent_clicks: list[ProductId]
    session_interest: str | None


class RecommendResponse(BaseModel):
    user_id: UserId
    recommendations: list[RecommendationItem]
    pipeline_latency: PipelineLatency
    session_context: SessionContext


# ---------- POST /api/events ----------


class EventIngestRequest(BaseModel):
    """시뮬레이터 실시간 모드가 보내는 이벤트 묶음. 세션 피처 갱신·MAB 보상에 쓴다."""

    events: Annotated[list[Event], Field(min_length=1, max_length=1000)]


class EventIngestResponse(BaseModel):
    accepted: int

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from src.contracts.api import (
    PipelineLatency,
    RecommendationItem,
    RecommendResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SessionContext,
)
from src.contracts.recommendation import Reason
from src.contracts.schemas import Event, EventType, Product

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=KST)


def _event(**kwargs: object) -> Event:
    base: dict[str, object] = {
        "event_id": "E1",
        "user_id": "U1",
        "session_id": "S1",
        "timestamp": NOW,
    }
    return Event.model_validate(base | kwargs)


def test_event_field_rules_by_type() -> None:
    _event(event_type="search", query="검정 니트")
    _event(event_type="impression", product_id="P1", position=1)
    _event(event_type="view", product_id="P1")

    with pytest.raises(ValidationError):
        _event(event_type="search", query="니트", product_id="P1")
    with pytest.raises(ValidationError):
        _event(event_type="view")  # product_id 누락
    with pytest.raises(ValidationError):
        _event(event_type="impression", product_id="P1")  # position 누락
    with pytest.raises(ValidationError):
        _event(event_type="view", product_id="P1", position=3)


def test_ids_and_time_are_validated() -> None:
    with pytest.raises(ValidationError):
        _event(event_type="view", product_id="1234")  # P 접두사 없음
    with pytest.raises(ValidationError):
        _event(event_type="view", product_id="P1", timestamp=datetime(2026, 11, 1))  # tz 없음


def test_product_rejects_negative_price() -> None:
    fields = {
        "product_id": "P1",
        "name_ko": "니트",
        "name_en": "knit",
        "desc_ko": "",
        "category_l1": "상의",
        "category_l2": "니트",
        "category_l3": "라운드넥",
        "color": "검정",
        "image_path": "raw/images/1.jpg",
        "registered_at": NOW,
    }
    Product.model_validate(fields | {"price": 39000})
    with pytest.raises(ValidationError):
        Product.model_validate(fields | {"price": -1})


def test_search_request_requires_text_or_image() -> None:
    assert SearchRequest(query_text="검정 오버핏 후드티").top_k == 10
    with pytest.raises(ValidationError):
        SearchRequest()


def test_search_response_has_spec_fields() -> None:
    resp = SearchResponse(
        search_type="text",
        results=[SearchResultItem(product_id="P1", name="후드", score=0.9, price=59000)],
        latency_ms=42.0,
        total_count=1,
    )
    dumped = resp.model_dump(mode="json")
    assert set(dumped) == {"search_type", "results", "latency_ms", "total_count"}
    assert set(dumped["results"][0]) == {"product_id", "name", "score", "price"}


def test_recommend_response_has_spec_fields() -> None:
    resp = RecommendResponse(
        user_id="U1234",
        recommendations=[
            RecommendationItem(
                product_id="P1", score=0.5, reason=Reason.MAB_EXPLORATION, is_exploration=True
            )
        ],
        pipeline_latency=PipelineLatency(
            candidate_ms=45, ranking_ms=62, reranking_ms=12, total_ms=127
        ),
        session_context=SessionContext(recent_clicks=["P1"], session_interest="아우터"),
    )
    dumped = resp.model_dump(mode="json")
    assert set(dumped) == {"user_id", "recommendations", "pipeline_latency", "session_context"}
    assert set(dumped["recommendations"][0]) == {
        "product_id",
        "score",
        "reason",
        "is_exploration",
    }
    assert dumped["recommendations"][0]["reason"] == "mab_exploration"
    assert set(dumped["pipeline_latency"]) == {
        "candidate_ms",
        "ranking_ms",
        "reranking_ms",
        "total_ms",
    }
    assert set(dumped["session_context"]) == {"recent_clicks", "session_interest"}


def test_event_type_values_match_agents_md() -> None:
    assert {e.value for e in EventType} == {"impression", "search", "view", "cart", "purchase"}

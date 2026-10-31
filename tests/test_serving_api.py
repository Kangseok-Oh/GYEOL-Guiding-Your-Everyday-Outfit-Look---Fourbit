import base64
import io
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.common.config import get_config
from src.common.latency import measure_latency
from src.common.settings import get_settings
from src.serving.app import app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    # API 테스트는 실행마다 독립적이어야 하므로 메모리 FeatureStore로 고정한다
    # (Redis 동작은 tests/test_redis_feature_store.py에서 검증)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEATURE_STORE_BACKEND", "memory")
        get_settings.cache_clear()
        with TestClient(app) as c:
            yield c
    get_settings.cache_clear()


def _image_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize(
    ("body", "search_type"),
    [
        ({"query_text": "검정 니트"}, "text"),
        ({"image_base64": None}, "image"),
        ({"query_text": "검정 니트", "image_base64": None}, "hybrid"),
    ],
)
def test_search_types(client: TestClient, body: dict[str, str | None], search_type: str) -> None:
    if "image_base64" in body:
        body = body | {"image_base64": _image_b64()}
    resp = client.post("/api/search", json=body | {"top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["search_type"] == search_type
    assert data["total_count"] == len(data["results"]) == 5
    assert set(data["results"][0]) == {"product_id", "name", "score", "price"}
    scores = [r["score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)


def test_search_rejects_empty_and_bad_image(client: TestClient) -> None:
    assert client.post("/api/search", json={}).status_code == 422
    assert client.post("/api/search", json={"image_base64": "not-an-image"}).status_code == 422


def test_recommend_follows_spec(client: TestClient) -> None:
    resp = client.get("/api/recommend", params={"user_id": "U1234", "top_n": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["user_id"] == "U1234"
    assert len(data["recommendations"]) == 10
    assert sum(r["is_exploration"] for r in data["recommendations"]) >= 1
    latency = data["pipeline_latency"]
    assert set(latency) == {"candidate_ms", "ranking_ms", "reranking_ms", "total_ms"}
    assert latency["total_ms"] >= latency["candidate_ms"]
    assert data["session_context"] == {"recent_clicks": [], "session_interest": None}


def test_recommend_rejects_bad_user_id(client: TestClient) -> None:
    assert client.get("/api/recommend", params={"user_id": "1234"}).status_code == 422


def test_events_update_session_context(client: TestClient) -> None:
    recs = client.get("/api/recommend", params={"user_id": "U77"}).json()["recommendations"]
    clicked = recs[0]["product_id"]
    event = {
        "event_id": "E1",
        "user_id": "U77",
        "session_id": "S1",
        "event_type": "view",
        "product_id": clicked,
        "timestamp": "2026-11-01T12:00:00+09:00",
    }
    resp = client.post("/api/events", json={"events": [event]})
    assert resp.json() == {"accepted": 1}

    ctx = client.get("/api/recommend", params={"user_id": "U77"}).json()["session_context"]
    assert ctx["recent_clicks"] == [clicked]
    assert ctx["session_interest"] is not None


def test_api_p95_within_budget(client: TestClient) -> None:
    budgets = get_config()["latency"]["budgets_ms"]
    search = measure_latency(lambda: client.post("/api/search", json={"query_text": "니트"}))
    rec = measure_latency(lambda: client.get("/api/recommend", params={"user_id": "U1"}))
    assert search.within(budgets["search_api"])
    assert rec.within(budgets["recommend_api"])

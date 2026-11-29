"""FastAPI 앱. 응답 형식은 src/contracts/api.py (명세 필수 필드, 변경 금지).

구성 요소는 src/serving/container.py에서 조립한다. 지금은 B·C 모델 대신 stub을 쓴다.
실행: uv run --env-file .env uvicorn src.serving.app:app --reload
"""

import asyncio
import base64
import binascii
import io
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query, Request
from PIL import Image, UnidentifiedImageError

from src.common.config import get_config, get_path
from src.common.log import setup_logging
from src.common.settings import get_settings
from src.contracts.api import (
    EventIngestRequest,
    EventIngestResponse,
    PipelineLatency,
    RecommendationItem,
    RecommendResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SessionContext,
)
from src.contracts.search import SearchEngine
from src.feature_store.event_log import EventLogWriter
from src.feature_store.factory import build_feature_store, build_mab_stats
from src.features.updater import HistoryFeatureUpdater
from src.serving.container import Services, build_services
from src.serving.warm_start import warm_start

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    app.state.redis = redis.Redis(host=settings.redis_host, port=settings.redis_port)
    config = get_config()
    updater = HistoryFeatureUpdater.from_config(config)
    feature_store, backend = build_feature_store(settings, updater)
    warm_start(feature_store, config, updater)  # decisions.md "FeatureStore 시작 적재"
    app.state.feature_store_backend = backend
    app.state.event_log = EventLogWriter(get_path("live_events", config))
    app.state.services = build_services(
        config, feature_store=feature_store, mab_stats=build_mab_stats(settings, backend)
    )
    warm_up_search(app.state.services.search_engine)
    logger.info(
        "API 서버 시작 (redis=%s:%s, feature_store=%s, 실시간 이벤트 로그=%s)",
        settings.redis_host,
        settings.redis_port,
        backend,
        app.state.event_log.path,
    )
    interval = float(config["recommendation"]["log_refresh_seconds"])
    refresher = (
        asyncio.create_task(_refresh_event_log(app.state.services, interval))
        if interval > 0
        else None
    )
    yield
    if refresher is not None:
        refresher.cancel()
    await app.state.redis.aclose()


def warm_up_search(engine: SearchEngine) -> None:
    """요청을 받기 전에 텍스트·이미지 검색을 한 번씩 돌린다.

    CLIP 인코더의 첫 실행(가중치·연산 준비)이 첫 사용자 요청에 들어가면 그 요청만 0.8초쯤 걸린다
    (데스크톱 4코어, 이후 p95 약 80ms). 실패해도 서버는 뜨고, 첫 요청이 느릴 수 있다고 남긴다.
    """
    started = time.perf_counter()
    try:
        engine.search("워밍업", None, 1)
        engine.search(None, Image.new("RGB", (64, 64)), 1)
    except Exception:
        logger.exception("검색 워밍업 실패. 첫 검색 요청이 느릴 수 있다")
        return
    logger.info("검색 워밍업 완료 (%.1f초)", time.perf_counter() - started)


async def _refresh_event_log(services: Services, interval: float) -> None:
    """interval초마다 실시간 이벤트 로그를 이어 읽어 인기·트렌딩과 신규 상품 기준 시각을 갱신한다.

    집계는 스레드에서 돌려 요청 처리를 막지 않는다.
    실패하면 이전 값을 그대로 쓰고 다음 주기에 다시 한다.
    decisions.md "이벤트 로그 재집계"
    """
    while True:
        await asyncio.sleep(interval)
        try:
            added = await asyncio.to_thread(services.event_log.refresh)
        except Exception:
            logger.exception("이벤트 로그 재집계 실패. 이전 인기·트렌딩을 계속 쓴다")
            continue
        if added:
            logger.info("이벤트 로그 재집계: 실시간 이벤트 %d개 반영", added)


app = FastAPI(title="GYEOL API", lifespan=lifespan)


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    """컨테이너 헬스체크. Redis 연결까지 확인한다."""
    try:
        await request.app.state.redis.ping()
        redis_status = "ok"
    except redis.RedisError:
        redis_status = "unavailable"
    return {
        "status": "ok",
        "redis": redis_status,
        "feature_store": request.app.state.feature_store_backend,
    }


def _decode_image(data: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        image.load()
    except (binascii.Error, UnidentifiedImageError, OSError) as e:
        raise HTTPException(status_code=422, detail="image_base64를 이미지로 읽을 수 없다.") from e
    return image.convert("RGB")


@app.post("/api/search")
def search(body: SearchRequest, request: Request) -> SearchResponse:
    start = time.perf_counter()
    services = _services(request)
    image = _decode_image(body.image_base64) if body.image_base64 is not None else None
    search_type: Literal["text", "image", "hybrid"] = (
        "hybrid" if body.query_text and image else "image" if image else "text"
    )
    hits = services.search_engine.search(body.query_text, image, body.top_k)
    results = []
    for hit in hits:
        product = services.catalog.get(hit.product_id)
        results.append(
            SearchResultItem(
                product_id=hit.product_id, name=product.name_ko, score=hit.score,
                price=product.price,
            )
        )  # fmt: skip
    return SearchResponse(
        search_type=search_type,
        results=results,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        total_count=len(results),
    )


@app.get("/api/recommend")
def recommend(
    request: Request,
    user_id: Annotated[str, Query(pattern=r"^U\d+$")],
    top_n: Annotated[int, Query(ge=1, le=100)] = 10,
) -> RecommendResponse:
    result = _services(request).recommender.recommend(user_id, top_n)
    return RecommendResponse(
        user_id=user_id,
        recommendations=[
            RecommendationItem(
                product_id=item.product_id,
                score=item.score,
                reason=item.reason,
                is_exploration=item.is_exploration,
            )
            for item in result.items
        ],  # fmt: skip
        pipeline_latency=PipelineLatency(**result.latency.model_dump()),
        session_context=SessionContext(
            recent_clicks=result.session.recent_clicks,
            session_interest=result.session_interest,
        ),
    )


@app.post("/api/events")
def ingest_events(body: EventIngestRequest, request: Request) -> EventIngestResponse:
    """이벤트를 실시간 로그에 먼저 남기고 FeatureStore·MAB에 반영한다.

    decisions.md "실시간 이벤트 저장"
    """
    event_log: EventLogWriter = request.app.state.event_log
    event_log.append(body.events)
    services = _services(request)
    services.feature_store.ingest(body.events)
    services.feedback_sink.observe(body.events)
    return EventIngestResponse(accepted=len(body.events))

"""FastAPI 앱 골격. 검색·추천 엔드포인트는 인터페이스 계약 확정 후 추가한다.

실행: uv run --env-file .env uvicorn src.serving.app:app --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI

from src.common.log import setup_logging
from src.common.settings import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    app.state.redis = redis.Redis(host=settings.redis_host, port=settings.redis_port)
    # TODO(D): 모델·인덱스 로딩 (계약 확정 후)
    logger.info("API 서버 시작 (redis=%s:%s)", settings.redis_host, settings.redis_port)
    yield
    await app.state.redis.aclose()


app = FastAPI(title="GYEOL API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """컨테이너 헬스체크. Redis 연결까지 확인한다."""
    try:
        await app.state.redis.ping()
        redis_status = "ok"
    except redis.RedisError:
        redis_status = "unavailable"
    return {"status": "ok", "redis": redis_status}

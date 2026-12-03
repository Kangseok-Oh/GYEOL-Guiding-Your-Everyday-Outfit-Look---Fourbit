# API 서버와 대시보드 공용 이미지 (target으로 구분).
#   docker build -f docker/Dockerfile --target api .
#   docker build -f docker/Dockerfile --target dashboard .
# 데이터·모델은 이미지에 넣지 않고 compose에서 볼륨으로 마운트한다.

FROM python:3.12-slim AS base

# uv 버전은 pyproject.toml의 required-version(0.12)과 맞춘다
COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# 의존성 레이어: lock이 바뀔 때만 다시 설치한다
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

COPY configs/ configs/
COPY src/ src/

RUN useradd --create-home --uid 1000 app
USER app


FROM base AS api
EXPOSE 8000
# 시작 시 이벤트 재생·모델·검색 엔진 로딩이 느린 PC에서 45초 이상 걸린다 (decisions.md "API 헬스체크 대기").
# start-period 안에서도 검사가 성공하면 바로 healthy가 되므로 빠른 PC의 기동은 늦어지지 않는다.
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS dashboard
COPY --chown=app dashboard/ dashboard/
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

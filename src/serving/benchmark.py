"""API·Stage 응답 시간 측정 (명세: warm-up 10회 후 100회 호출의 p95).

실행 중인 API 서버(docker compose up 또는 uvicorn)에 HTTP로 요청한다.

    uv run --env-file .env python -m src.serving.benchmark --output docs/latency.json

측정 항목과 예산 (configs/config.yaml latency.budgets_ms):
- search_api: POST /api/search 텍스트·이미지·하이브리드 각각
- recommend_api: GET /api/recommend 신규 사용자(cold start)·이력 있는 사용자 각각
- candidate_generation: 이력 있는 사용자 응답의 pipeline_latency.candidate_ms (서버 측 시간)
- feature_lookup: FeatureStore.get (이 프로세스에서 서버와 같은 Redis에 직접 조회)

벤치마크 전용 사용자(COLD_USER, WARM_USER)에게 이벤트를 넣으므로 서버 상태가 조금 바뀐다.
넣는 이벤트 시각은 서빙과 같은 로그 시계(지금과 이벤트 로그 마지막 이벤트 직후 중 이른 쪽)다.
실제 시각을 쓰면 시뮬레이션 날짜의 실시간 로그 끝이 실제 날짜로 밀려, 서빙의 인기·신규 상품 기준,
실시간 시뮬레이터 재시작 시각, CT 모니터 기준 시각이 모두 틀어진다.
예산을 하나라도 넘으면 종료 코드 1을 돌려준다.
"""

import argparse
import base64
import io
import json
import logging
import os
import platform
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from PIL import Image

from src.common.config import get_config, get_path
from src.common.latency import LatencyReport, measure_latency, summarize_ms
from src.common.log import setup_logging
from src.common.settings import get_settings
from src.contracts.features import FeatureStore
from src.feature_store.event_log import read_events
from src.feature_store.factory import build_feature_store
from src.features.updater import HistoryFeatureUpdater
from src.serving.event_view import log_clock

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")
QUERY = "검정 니트"
# 사진 + 문구 검색은 문구에서 속성(색상·종류 등)을 읽으면 수정형 경로(문구 인코딩 없음)를 탄다.
# QUERY는 색상·종류로 해석되므로, 일반 하이브리드(텍스트·이미지 둘 다 인코딩)는 속성이
# 해석되지 않는 질의로 따로 잰다 (src/search/composed.py parse_modification)
HYBRID_QUERY = "여름에 시원하게 입을 옷"
COLD_USER = "U990001"  # 이벤트를 넣지 않는 사용자 → cold start 경로
WARM_USER = "U990002"  # view 이벤트를 넣어 3-Stage 경로를 타게 하는 사용자

# (method, path, JSON body 또는 None) → JSON 응답
Call = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


@dataclass(frozen=True)
class Measurement:
    name: str
    budget_key: str
    budget_ms: float
    report: LatencyReport

    @property
    def ok(self) -> bool:
        return self.report.within(self.budget_ms)


def http_caller(base_url: str, timeout_s: float = 10.0) -> Call:
    def call(method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            result: dict[str, Any] = json.loads(resp.read())
        return result

    return call


def _sample_image_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (20, 20, 20)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def event_time(config: dict[str, Any], wall: datetime | None = None) -> datetime:
    """벤치마크 이벤트 시각: 배치·실시간 이벤트 로그 기준 로그 시계 (로그가 없으면 실제 시각)."""
    now = wall or datetime.now(KST)
    events = read_events(get_path("events", config), get_path("live_events", config), ["timestamp"])
    return log_clock(lambda: now, events)()


def _prepare_warm_user(call: Call, min_events: int, at: datetime) -> None:
    """WARM_USER에 at 시각의 view 이벤트를 넣어 cold start 기준(이력 min_events개)을 넘긴다."""
    recs = call("GET", f"/api/recommend?user_id={WARM_USER}&top_n={min_events}", None)
    pids = [r["product_id"] for r in recs["recommendations"]]
    stamp = int(datetime.now(KST).timestamp())  # ID는 실행마다 달라야 하므로 실제 시각으로
    events = [
        {
            "event_id": f"E{stamp}{i:03d}",
            "user_id": WARM_USER,
            "session_id": f"S{stamp}",
            "event_type": "view",
            "product_id": pids[i % len(pids)],
            "timestamp": at.isoformat(),
        }
        for i in range(min_events)
    ]
    call("POST", "/api/events", {"events": events})


def run_benchmark(
    call: Call, feature_store: FeatureStore, config: dict[str, Any]
) -> list[Measurement]:
    lat = config["latency"]
    budgets = lat["budgets_ms"]
    warmup, measured = int(lat["warmup_calls"]), int(lat["measured_calls"])
    image = _sample_image_b64()

    def measure(name: str, key: str, fn: Callable[[], object]) -> Measurement:
        report = measure_latency(fn, warmup, measured)
        logger.info("%-20s p95 %8.2fms (예산 %sms)", name, report.p95_ms, budgets[key])
        return Measurement(name, key, float(budgets[key]), report)

    def search(body: dict[str, Any]) -> Callable[[], object]:
        return lambda: call("POST", "/api/search", body)

    def recommend(user_id: str) -> dict[str, Any]:
        return call("GET", f"/api/recommend?user_id={user_id}", None)

    results = [
        measure("search_text", "search_api", search({"query_text": QUERY})),
        measure("search_image", "search_api", search({"image_base64": image})),
        measure(
            "search_hybrid",
            "search_api",
            search({"query_text": HYBRID_QUERY, "image_base64": image}),
        ),
        measure(
            "search_hybrid_composed",
            "search_api",
            search({"query_text": QUERY, "image_base64": image}),
        ),
        measure("recommend_cold", "recommend_api", lambda: recommend(COLD_USER)),
    ]
    _prepare_warm_user(
        call,
        int(config["recommendation"]["reranking"]["cold_start_min_events"]),
        event_time(config),
    )
    results.append(measure("recommend_warm", "recommend_api", lambda: recommend(WARM_USER)))

    stage_ms = [recommend(WARM_USER)["pipeline_latency"]["candidate_ms"]
                for _ in range(warmup + measured)][warmup:]  # fmt: skip
    candidate = summarize_ms(stage_ms)
    logger.info("%-20s p95 %8.2fms (서버 측 Stage 시간)", "candidate_generation", candidate.p95_ms)
    results.append(Measurement("candidate_generation", "candidate_generation",
                               float(budgets["candidate_generation"]), candidate))  # fmt: skip

    results.append(measure("feature_lookup", "feature_lookup",
                           lambda: feature_store.get(WARM_USER)))  # fmt: skip
    return results


def hardware_info() -> dict[str, Any]:
    """리포트의 "실측 하드웨어 환경" 항목용."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def to_json(results: list[Measurement], base_url: str, backend: str) -> dict[str, Any]:
    return {
        "measured_at": datetime.now(KST).isoformat(),
        "base_url": base_url,
        "feature_store_backend": backend,
        "hardware": hardware_info(),
        "all_within_budget": all(m.ok for m in results),
        "results": [
            {"name": m.name, "budget_key": m.budget_key, "budget_ms": m.budget_ms, "ok": m.ok}
            | asdict(m.report)
            for m in results
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="API·Stage 응답 시간 p95 측정")
    settings = get_settings()
    parser.add_argument("--base-url", default=f"http://localhost:{settings.api_port}")
    parser.add_argument("--output", type=Path, help="결과 JSON 저장 경로 (생략하면 저장 안 함)")
    args = parser.parse_args(argv)
    setup_logging(settings.log_level)

    feature_store, backend = build_feature_store(
        settings, HistoryFeatureUpdater.from_config(get_config())
    )
    if backend != "redis":
        logger.warning("Redis에 연결하지 못해 feature_lookup은 서버와 무관한 메모리 기준으로 잰다")
    try:
        results = run_benchmark(http_caller(args.base_url), feature_store, get_config())
    except OSError as e:
        logger.error("API 서버(%s)에 연결할 수 없다: %s. 서버를 먼저 띄운다.", args.base_url, e)
        return 2

    report = to_json(results, args.base_url, backend)
    for m in results:
        logger.info("%s %-20s p95 %8.2fms / 예산 %6.0fms", "OK  " if m.ok else "FAIL",
                    m.name, m.report.p95_ms, m.budget_ms)  # fmt: skip
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("결과 저장: %s", args.output)
    return 0 if report["all_within_budget"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""대시보드 데이터 로더.

평가 결과는 JSON 파일로 읽는다. 검색·A/B 결과의 기본 위치는 `<data_dir>/eval/`이고
GYEOL_EVAL_DIR 환경 변수로 바꿀 수 있다 (Docker는 ./data만 마운트된다).

추천 성능은 A의 오프라인 평가(`python -m src.evaluation.offline`) 보고서를 읽는다. 이 보고서는
`paths.reports_dir`(docs/)에 저장되므로, `<data_dir>/eval/` → 보고서 디렉터리(GYEOL_REPORTS_DIR,
기본 `<repo>/docs`) 순서로 찾고, 같은 위치에서는 test 결과를 valid보다 먼저 쓴다.

기대하는 파일 형식 (없으면 해당 섹션만 비어 있다고 표시):
- search_eval.json:    {"mrr": float, "ndcg_at_10": float, "p95_ms": float,
                        "per_query_type": {"attribute": {"mrr": ...}, ...}}
                        p95_ms는 검색 엔진 한 건 전체 시간이다 (쿼리 인코딩 포함, HTTP 제외).
                        per_query_type의 종류마다 p95_ms도 있다 (이미지 쿼리가 느리다).
- offline_evaluation_<split>.json: src/evaluation/offline.py가 저장한 보고서 그대로
                        (split, as_of, n_users, n_warm, model_versions, stub_models, targets[],
                        strategies{전략: {hitrate_at_50, ndcg_at_50, coverage, recall_at_50,
                        ms_per_user}}, improvement, segments, latency[], warnings[] 등)
- abtest_report.json:  src/abtest/runner.py ABReport.to_dict() 출력 그대로
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVAL_FILES = {
    "search": "search_eval.json",
    "abtest": "abtest_report.json",
    "offline_online": "offline_online.json",  # python -m src.abtest.offline_online
}
# 추천 성능: 오프라인 평가 보고서. 앞에 있는 split을 먼저 쓴다 (최종 보고는 test)
RECOMMEND_FILES = ("offline_evaluation_test.json", "offline_evaluation_valid.json")
# 수정형 검색: src/search/composed_eval.py 결과. test(최종)를 valid보다 먼저 쓴다
COMPOSED_FILES = ("composed_eval_test.json", "composed_eval_valid.json")
# 검색 체험: API 주소. GYEOL_API_URL이 없으면 Docker 서비스 이름, 그다음 로컬 순서로 시도한다
API_URLS = ("http://api:8000", "http://localhost:8000")

# AGENTS.md 8장 목표
TARGETS = {
    "mrr": 0.55,
    "ndcg_at_10": 0.50,
    "hitrate_at_50": 0.20,
    "ndcg_at_50": 0.08,
    "coverage": 0.20,
    "p95_ms": 200.0,
}

SAMPLE: dict[str, dict[str, Any]] = {
    "search": {
        "mrr": 0.61,
        "ndcg_at_10": 0.53,
        "p95_ms": 172.4,
        "per_query_type": {
            "attribute": {"mrr": 0.78, "ndcg_at_10": 0.71},
            "paraphrase": {"mrr": 0.55, "ndcg_at_10": 0.48},
            "natural": {"mrr": 0.60, "ndcg_at_10": 0.52},
            "image": {"mrr": 0.52, "ndcg_at_10": 0.44},
            "hybrid": {"mrr": 0.58, "ndcg_at_10": 0.50},
        },
    },
    "recommend": {
        "split": "valid",
        "as_of": "2019-10-12T06:59:23+09:00",
        "n_users": 1300,
        "n_warm": 1020,
        "n_items": 94808,
        "candidate_k": 300,
        "recommend_k": 50,
        "model_versions": {"session_gru": 1, "two_tower": 5, "deepfm": 2},
        "stub_models": [],
        "targets": [
            {
                "metric": "recall_at_300",
                "population": "warm 1,020명 (Two-Tower 후보)",
                "value": 0.31,
                "target": 0.3,
                "verdict": "달성",
                "oracle": 0.51,
            },
            {
                "metric": "ranking_auc",
                "population": "노출 250,000건 (clicked)",
                "value": 0.66,
                "target": 0.7,
                "verdict": "미달",
                "oracle": 0.72,
            },
            {
                "metric": "hitrate_at_50",
                "population": "전체 1,300명",
                "value": 0.21,
                "target": 0.2,
                "verdict": "달성",
                "oracle": 0.36,
            },
            {
                "metric": "ndcg_at_50",
                "population": "전체 1,300명",
                "value": 0.07,
                "target": 0.08,
                "verdict": "미달",
                "oracle": 0.10,
            },
            {
                "metric": "coverage",
                "population": "전체 1,300명",
                "value": 0.22,
                "target": 0.2,
                "verdict": "달성",
                "oracle": 0.24,
            },
        ],
        "strategies": {
            "popular": {
                "hitrate_at_50": 0.04,
                "ndcg_at_50": 0.006,
                "coverage": 0.001,
                "recall_at_50": 0.02,
                "ms_per_user": 0.2,
            },
            "two_tower_only": {
                "hitrate_at_50": 0.17,
                "ndcg_at_50": 0.05,
                "coverage": 0.24,
                "recall_at_50": 0.09,
                "ms_per_user": 30.0,
            },
            "full_pipeline": {
                "hitrate_at_50": 0.21,
                "ndcg_at_50": 0.07,
                "coverage": 0.22,
                "recall_at_50": 0.11,
                "ms_per_user": 60.0,
            },
        },
        "improvement": {
            "popular": {
                "hitrate_at_50": 4.25,
                "ndcg_at_50": 10.7,
                "coverage": 219.0,
                "recall_at_50": 4.5,
            },
            "two_tower_only": {
                "hitrate_at_50": 0.24,
                "ndcg_at_50": 0.4,
                "coverage": -0.08,
                "recall_at_50": 0.22,
            },
        },
        "segments": {
            "warm": {"n": 1020, "hitrate_at_50": 0.23, "ndcg_at_50": 0.08},
            "cold": {"n": 280, "hitrate_at_50": 0.12, "ndcg_at_50": 0.03},
        },
        "latency": [{"name": "recommend_warm", "p95_ms": 150.0, "budget_ms": 200.0, "ok": True}],
        "offline_latency_p95_ms": 95.0,
        "warnings": ["valid 결과다. 최종 보고 수치는 --split test로 한 번만 낸다."],
    },
    "composed": {
        "split": "test",
        "n_queries": 1200,
        "rows": [
            {
                "method": "image_only",
                "kind": "all",
                "n": 1200,
                "gndcg_at_10": 0.052,
                "hit_at_10_exact": 0.209,
                "recall_at_10_same_design": 0.187,
            },
            {
                "method": "hybrid/text",
                "kind": "all",
                "n": 1200,
                "gndcg_at_10": 0.121,
                "hit_at_10_exact": 0.31,
                "recall_at_10_same_design": 0.175,
            },
            {
                "method": "composed(n=1000,bonus=0.1)/text",
                "kind": "all",
                "n": 1200,
                "gndcg_at_10": 0.793,
                "hit_at_10_exact": 0.886,
                "recall_at_10_same_design": 0.648,
            },
            {
                "method": "hybrid/paraphrase",
                "kind": "all",
                "n": 1200,
                "gndcg_at_10": 0.096,
                "hit_at_10_exact": 0.266,
                "recall_at_10_same_design": 0.159,
            },
            {
                "method": "composed(n=1000,bonus=0.1)/paraphrase",
                "kind": "all",
                "n": 1200,
                "gndcg_at_10": 0.789,
                "hit_at_10_exact": 0.882,
                "recall_at_10_same_design": 0.648,
            },
            {"method": "image_only", "kind": "color", "n": 150, "gndcg_at_10": 0.038},
            {"method": "hybrid/text", "kind": "color", "n": 150, "gndcg_at_10": 0.298},
            {
                "method": "composed(n=1000,bonus=0.1)/text",
                "kind": "color",
                "n": 150,
                "gndcg_at_10": 0.833,
            },
            {"method": "image_only", "kind": "tone", "n": 150, "gndcg_at_10": 0.157},
            {"method": "hybrid/text", "kind": "tone", "n": 150, "gndcg_at_10": 0.102},
            {
                "method": "composed(n=1000,bonus=0.1)/text",
                "kind": "tone",
                "n": 150,
                "gndcg_at_10": 0.915,
            },
            {"method": "image_only", "kind": "category", "n": 150, "gndcg_at_10": 0.017},
            {"method": "hybrid/text", "kind": "category", "n": 150, "gndcg_at_10": 0.083},
            {
                "method": "composed(n=1000,bonus=0.1)/text",
                "kind": "category",
                "n": 150,
                "gndcg_at_10": 0.736,
            },
            {"method": "image_only", "kind": "sleeve", "n": 150, "gndcg_at_10": 0.012},
            {"method": "hybrid/text", "kind": "sleeve", "n": 150, "gndcg_at_10": 0.111},
            {
                "method": "composed(n=1000,bonus=0.1)/text",
                "kind": "sleeve",
                "n": 150,
                "gndcg_at_10": 0.893,
            },
        ],
    },
    "abtest": {
        "experiment": "exp1",
        "n_items": 50,
        "started_at": "2026-11-01T00:00:00+09:00",
        "ended_at": "2026-11-30T23:59:59+09:00",
        "arms": [
            {
                "name": "popular",
                "users": 5000,
                "viewers": 2100,
                "buyers": 160,
                "user_ctr": 0.42,
                "user_cvr": 0.032,
                "impressions": 250000,
                "views": 32000,
                "carts": 9500,
                "purchases": 8000,
                "ctr": 0.128,
                "cvr": 0.032,
                "exploration_rate": 0.0,
            },
            {
                "name": "full_pipeline",
                "users": 5000,
                "viewers": 2350,
                "buyers": 205,
                "user_ctr": 0.47,
                "user_cvr": 0.041,
                "impressions": 250000,
                "views": 41000,
                "carts": 12300,
                "purchases": 10250,
                "ctr": 0.164,
                "cvr": 0.041,
                "exploration_rate": 0.15,
            },
        ],
        "comparisons": [
            {
                "metric": "user_ctr",
                "test": "chi_square",
                "control_rate": 0.42,
                "treatment_rate": 0.47,
                "diff": 0.05,
                "lift": 0.119,
                "p_value": 0.0,
                "ci_low": 0.0305,
                "ci_high": 0.0695,
                "significant": True,
                "primary": False,
            },
            {
                "metric": "user_cvr",
                "test": "chi_square",
                "control_rate": 0.032,
                "treatment_rate": 0.041,
                "diff": 0.009,
                "lift": 0.281,
                "p_value": 0.0164,
                "ci_low": 0.0017,
                "ci_high": 0.0163,
                "significant": True,
                "primary": True,
            },
        ],
    },
}


def eval_dir() -> Path:
    """평가 JSON이 있는 디렉터리. GYEOL_EVAL_DIR > <repo>/data/eval.

    streamlit run은 스크립트 디렉터리를 sys.path에 넣어 src import가 보장되지
    않아, 저장소 루트 기준 상대 경로를 직접 쓴다 (Docker: /app/data/eval).
    """
    override = os.environ.get("GYEOL_EVAL_DIR")
    return Path(override) if override else _PROJECT_ROOT / "data" / "eval"


def reports_dir() -> Path:
    """오프라인 평가 보고서 디렉터리. GYEOL_REPORTS_DIR > <repo>/docs (paths.reports_dir)."""
    override = os.environ.get("GYEOL_REPORTS_DIR")
    return Path(override) if override else _PROJECT_ROOT / "docs"


LATENCY_FILE = "latency.json"  # src.serving.benchmark 결과 (D, docker compose에서 잰 API 응답 시간)
SEARCH_LATENCY_NAMES = ("search_text", "search_image", "search_hybrid")


def load_search_api_latency() -> dict[str, Any] | None:
    """보고서 디렉터리의 API 응답 시간 측정에서 검색 항목만 꺼낸다. 없으면 None.

    {"p95_ms": 세 종류 중 최댓값, "by_type": {이름: p95}, "measured_at": ..., "cpu_count": ...}
    """
    data = _read_dict(reports_dir() / LATENCY_FILE)
    if data is None:
        return None
    rows = {
        r["name"]: float(r["p95_ms"])
        for r in data.get("results", [])
        if r.get("name") in SEARCH_LATENCY_NAMES and r.get("p95_ms") is not None
    }
    if not rows:
        return None
    return {
        "p95_ms": max(rows.values()),
        "by_type": rows,
        "measured_at": data.get("measured_at"),
        "cpu_count": (data.get("hardware") or {}).get("cpu_count"),
    }


def recommend_candidates() -> list[Path]:
    """추천 성능 보고서를 찾는 순서: split(test → valid)마다 eval 디렉터리 → 보고서 디렉터리."""
    return [d / name for name in RECOMMEND_FILES for d in (eval_dir(), reports_dir())]


def _read_dict(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("평가 결과 파일을 읽지 못함: %s (%s)", path, e)
        return None
    if not isinstance(data, dict):
        logger.warning("평가 결과 최상위가 객체가 아님: %s", path)
        return None
    return data


def _load_recommend() -> tuple[dict[str, Any] | None, Path]:
    candidates = recommend_candidates()
    for path in candidates:
        if not path.is_file():
            continue
        data = _read_dict(path)
        if data is not None and isinstance(data.get("strategies"), dict):
            return data, path
        if data is not None:
            logger.warning("오프라인 평가 보고서 형식이 아님 (strategies 없음): %s", path)
    return None, candidates[0]


def _load_composed() -> tuple[dict[str, Any] | None, Path]:
    candidates = [eval_dir() / name for name in COMPOSED_FILES]
    for path in candidates:
        data = _read_dict(path) if path.is_file() else None
        if data is not None and isinstance(data.get("rows"), list):
            return data, path
    return None, candidates[0]


def load_result(kind: str, use_sample: bool = False) -> tuple[dict[str, Any] | None, Path]:
    """(결과 dict, 읽은 경로 또는 기대 경로). 파일이 없거나 깨지면 (None, 경로).

    kind: "search" | "composed" | "recommend" | "abtest" | "offline_online"
    """
    if kind == "recommend":
        data, path = _load_recommend()
    elif kind == "composed":
        data, path = _load_composed()
    else:
        path = eval_dir() / EVAL_FILES[kind]
        data = _read_dict(path) if path.is_file() else None
    if data is None and use_sample:
        return SAMPLE.get(kind), path
    return data, path


def product_image_file(image_path: str) -> Path | None:
    """상품표의 image_path(".\\images\\010\\x.jpg" 또는 "images/010/x.jpg") → data/ 아래 파일."""
    parts = [p for p in image_path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or ".." in parts or ":" in parts[0]:
        return None
    return _PROJECT_ROOT.joinpath("data", *parts)


def api_search(
    text: str | None, image: bytes | None, top_k: int = 10, timeout: float = 10.0
) -> tuple[dict[str, Any] | None, str | None]:
    """POST /api/search. (응답, 오류 메시지). GYEOL_API_URL > API_URLS 순서로 시도한다."""
    import base64
    import urllib.error
    import urllib.request

    body: dict[str, Any] = {"top_k": top_k}
    if text:
        body["query_text"] = text
    if image:
        body["image_base64"] = base64.b64encode(image).decode()
    data = json.dumps(body).encode()
    override = os.environ.get("GYEOL_API_URL")
    errors = []
    for base in (override,) if override else API_URLS:
        req = urllib.request.Request(
            f"{base.rstrip('/')}/api/search", data, {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read()), None
        except (urllib.error.URLError, OSError, ValueError) as e:
            errors.append(f"{base}: {e}")
    return None, "검색 API에 연결하지 못했습니다 (" + "; ".join(errors) + ")"

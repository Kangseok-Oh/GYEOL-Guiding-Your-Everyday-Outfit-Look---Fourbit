"""대시보드 데이터 로더.

평가 결과는 JSON 파일로 읽는다. 기본 위치는 `<data_dir>/eval/`이고
GYEOL_EVAL_DIR 환경 변수로 바꿀 수 있다 (Docker는 ./data만 마운트된다).

기대하는 파일 형식 (없으면 해당 섹션만 비어 있다고 표시):
- search_eval.json:    {"mrr": float, "ndcg_at_10": float, "p95_ms": float,
                        "per_query_type": {"attribute": {"mrr": ...}, ...}}
                        p95_ms는 검색 엔진 한 건 전체 시간이다 (쿼리 인코딩 포함, HTTP 제외).
                        per_query_type의 종류마다 p95_ms도 있다 (이미지 쿼리가 느리다).
- recommend_eval.json: {"<전략명>": {"hitrate_at_50": float, "ndcg_at_50": float,
                        "coverage": float, "p95_ms": float}, ...}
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
    "recommend": "recommend_eval.json",
    "abtest": "abtest_report.json",
}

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
        "popular": {"hitrate_at_50": 0.11, "ndcg_at_50": 0.04, "coverage": 0.02, "p95_ms": 12.0},
        "two_tower_only": {
            "hitrate_at_50": 0.19,
            "ndcg_at_50": 0.07,
            "coverage": 0.31,
            "p95_ms": 48.0,
        },
        "full_pipeline": {
            "hitrate_at_50": 0.24,
            "ndcg_at_50": 0.09,
            "coverage": 0.27,
            "p95_ms": 156.0,
        },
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


def load_result(kind: str, use_sample: bool = False) -> tuple[dict[str, Any] | None, Path]:
    """(결과 dict, 기대 경로). 파일이 없거나 깨지면 (None, 경로)."""
    path = eval_dir() / EVAL_FILES[kind]
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("평가 결과 파일을 읽지 못함: %s (%s)", path, e)
            data = None
        else:
            if isinstance(data, dict):
                return data, path
            logger.warning("평가 결과 최상위가 객체가 아님: %s", path)
    if use_sample:
        return SAMPLE.get(kind), path
    return None, path

"""src/evaluation/offline.py 순수 함수 테스트 (오프라인 러너·모델 없이)."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.contracts.pipeline import RecommendationResult, StageTrace
from src.contracts.recommendation import Candidate, Reason, RecommendedItem, SessionState
from src.contracts.schemas import SplitMeta
from src.evaluation.offline import (
    as_of_for,
    ceiling_values,
    click_labels,
    improvement,
    latency_values,
    ranking_auc,
    relevant_purchases,
    stage_recall,
    to_markdown,
    verdict,
)

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, 12, 0, tzinfo=KST)


def _row(user: str, session: str, kind: str, pid: str | None, minutes: int) -> dict[str, object]:
    return {
        "user_id": user,
        "session_id": session,
        "event_type": kind,
        "product_id": pid,
        "timestamp": T0 + timedelta(minutes=minutes),
    }


def _result(user: str, items: list[str], candidates: list[str] | None) -> RecommendationResult:
    return RecommendationResult(
        user_id=user,
        strategy="full_pipeline",
        items=[
            RecommendedItem(
                product_id=p, score=1.0, reason=Reason.PERSONALIZED, is_exploration=False
            )
            for p in items
        ],
        session=SessionState(),
        trace=None
        if candidates is None
        else StageTrace(candidates=[Candidate(product_id=p, score=1.0) for p in candidates]),
    )


def test_as_of_uses_split_start() -> None:
    meta = SplitMeta(
        seed=1, train_end=T0, valid_end=T0 + timedelta(days=10), n_train=8, n_valid=1, n_test=1
    )
    assert as_of_for("valid", meta) == T0
    assert as_of_for("test", meta) == T0 + timedelta(days=10)
    with pytest.raises(ValueError):
        as_of_for("train", meta)


def test_relevant_purchases_only_counts_purchases() -> None:
    window = pd.DataFrame(
        [
            _row("U1", "S1", "view", "P1", 0),
            _row("U1", "S1", "purchase", "P2", 1),
            _row("U2", "S2", "purchase", "P3", 2),
            _row("U2", "S2", "purchase", "P3", 3),
        ]
    )
    assert relevant_purchases(window) == {"U1": {"P2"}, "U2": {"P3"}}


def test_click_labels_follow_ranking_sample_rule() -> None:
    """같은 세션·상품의 직전 노출에만 귀속, 노출 이전 view·다른 세션·label_end 이후는 무시."""
    window = pd.DataFrame(
        [
            _row("U1", "S1", "view", "P1", 0),  # 노출 이전 view → 무시
            _row("U1", "S1", "impression", "P1", 1),  # 0: view 없음
            _row("U1", "S1", "impression", "P2", 1),  # 1: 클릭
            _row("U1", "S1", "view", "P2", 2),
            _row("U1", "S1", "impression", "P3", 3),  # 2: 다른 세션의 view → 무시
            _row("U1", "S9", "view", "P3", 4),
            _row("U1", "S1", "impression", "P4", 5),  # 3: label_end 이후 view → 무시
            _row("U1", "S1", "view", "P4", 30),
        ]
    )
    labeled = click_labels(window, pd.Timestamp(T0 + timedelta(minutes=10)))
    assert labeled["clicked"].tolist() == [0, 1, 0, 0]


def test_stage_recall_uses_warm_candidates_and_counts_empty() -> None:
    users = ["U1", "U2", "U3"]
    full = [
        _result("U1", [], ["P1", "P2"]),
        _result("U2", [], []),  # warm인데 후보 0개 → recall 0
        _result("U3", [], ["P9"]),  # cold → 제외
    ]
    truth = {"U1": {"P1", "P5"}, "U2": {"P3"}, "U3": {"P9"}}
    value, n, empty = stage_recall(full, users, {"U1", "U2"}, truth, k=300)
    assert (n, empty) == (2, 1)
    assert value == pytest.approx((0.5 + 0.0) / 2)


class _FixedRanker:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def score(self, user_id: str, product_ids: list[str], context: object) -> list[float]:
        return [self._scores[p] for p in product_ids]


def test_ranking_auc_scores_each_impression() -> None:
    labeled = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2"],
            "product_id": ["P1", "P2", "P1", "P3"],
            "clicked": [1, 0, 1, 0],
        }
    )
    value, n = ranking_auc(_FixedRanker({"P1": 0.9, "P2": 0.1, "P3": 0.2}), labeled, T0)
    assert (value, n) == (1.0, 4)
    one_sided = labeled.assign(clicked=0)
    assert ranking_auc(_FixedRanker({}), one_sided, T0) == (None, 4)


def test_improvement_and_verdict() -> None:
    assert improvement(0.3, 0.2) == pytest.approx(0.5)
    assert improvement(0.3, 0.0) is None
    assert verdict(0.2, 0.2) == "달성"
    assert verdict(0.19, 0.2) == "미달"
    assert verdict(None, 0.2) == "-"


def test_ceiling_values_require_same_as_of(tmp_path: Path) -> None:
    path = tmp_path / "ceiling.json"
    rows = [{"metric": "ndcg_at_50", "oracle": 0.1, "history": 0.06}]
    path.write_text(json.dumps({"as_of": T0.isoformat(), "rows": rows}), encoding="utf-8")
    assert ceiling_values(path, T0) == {"ndcg_at_50": {"oracle": 0.1, "history": 0.06}}
    assert ceiling_values(path, T0 + timedelta(hours=1)) == {}
    assert ceiling_values(tmp_path / "missing.json", T0) == {}


def test_latency_values_pick_recommend_api(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    results = [
        {"name": "search_text", "budget_key": "search_api", "p95_ms": 50.0},
        {"name": "recommend_cold", "budget_key": "recommend_api", "p95_ms": 40.0},
        {"name": "recommend_warm", "budget_key": "recommend_api", "p95_ms": 250.0},
    ]
    path.write_text(json.dumps({"measured_at": "now", "results": results}), encoding="utf-8")
    out = latency_values(path, 200.0)
    assert [(r["name"], r["ok"]) for r in out] == [
        ("recommend_cold", True),
        ("recommend_warm", False),
    ]


def test_markdown_marks_stub_and_missing_latency() -> None:
    report = {
        "split": "valid",
        "as_of": T0.isoformat(),
        "n_users": 10,
        "n_warm": 7,
        "n_items": 100,
        "recommend_k": 50,
        "model_versions": {"two_tower": None},
        "stub_models": ["two_tower"],
        "targets": [
            {"metric": "coverage", "population": "전체", "value": 0.1, "target": 0.2,
             "verdict": "미달"}
        ],
        "strategies": {"full_pipeline": {"hitrate_at_50": 0.1, "coverage": 0.1}},
        "improvement": {"popular": {"hitrate_at_50": 0.5}},
        "segments": {"warm": {"n": 7, "hitrate_at_50": 0.1}},
        "latency": [],
        "offline_latency_p95_ms": 12.0,
        "warnings": ["확인"],
    }  # fmt: skip
    text = to_markdown(report)
    assert "stub으로 평가했다" in text
    assert "아직 측정하지 않았다" in text
    assert "| coverage | 전체 | 0.20 | 0.1000 | 미달 |" in text

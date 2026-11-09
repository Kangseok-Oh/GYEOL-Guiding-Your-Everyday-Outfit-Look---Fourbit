"""src/evaluation/metrics.py 단위 테스트 — 알려진 값으로 계산 검증."""

import numpy as np
import pytest

from src.evaluation import metrics


def test_mrr_basic() -> None:
    ranked = [["A", "B", "C"], ["X", "Y"], []]
    relevant = [{"B"}, {"X"}, {"Z"}]
    # 쿼리1: B가 2등 → 1/2, 쿼리2: X가 1등 → 1, 쿼리3: k 안에 없음 → 0
    assert metrics.mrr(ranked, relevant, 10) == pytest.approx((0.5 + 1.0 + 0.0) / 3)


def test_mrr_respects_k() -> None:
    assert metrics.mrr([["A", "B"]], [{"B"}], k=1) == 0.0
    assert metrics.mrr([["A", "B"]], [{"B"}], k=2) == 0.5


def test_mrr_skips_empty_relevant() -> None:
    assert metrics.mrr([["A"]], [set()], 10) == 0.0


def test_ndcg_binary() -> None:
    # 정답 1개, 2등에 위치: DCG = 1/log2(3), IDCG = 1
    assert metrics.ndcg_at_k([["A", "B"]], [{"B"}], 2) == pytest.approx(1 / np.log2(3))
    # 정답 1개, 1등: NDCG = 1
    assert metrics.ndcg_at_k([["B", "A"]], [{"B"}], 2) == pytest.approx(1.0)
    # 정답 3개인데 k=1이면 IDCG는 1개 기준 → 1등 맞추면 1.0
    assert metrics.ndcg_at_k([["A"]], [{"A", "B", "C"}], 1) == pytest.approx(1.0)


def test_hit_rate_and_recall() -> None:
    ranked = [["A", "B", "C"], ["X", "Y", "Z"]]
    relevant = [{"A", "B"}, {"W"}]
    assert metrics.hit_rate_at_k(ranked, relevant, 3) == pytest.approx(0.5)
    assert metrics.recall_at_k(ranked, relevant, 3) == pytest.approx((1.0 + 0.0) / 2)


def test_coverage() -> None:
    ranked = [["A", "B"], ["B", "C"], ["D"]]
    assert metrics.coverage(ranked, catalog_size=10, k=2) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        metrics.coverage(ranked, catalog_size=0, k=2)


def test_auc_perfect_and_random() -> None:
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        metrics.auc([1, 1, 1], [0.1, 0.2, 0.3])


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        metrics.mrr([["A"]], [], 10)

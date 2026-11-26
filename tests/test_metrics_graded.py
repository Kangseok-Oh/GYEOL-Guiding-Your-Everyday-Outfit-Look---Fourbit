from math import log2

import pytest

from src.evaluation.metrics import graded_ndcg_at_k, ndcg_at_k


def test_perfect_order_is_one() -> None:
    gains = [{"a": 3.0, "b": 2.0, "c": 1.0}]
    assert graded_ndcg_at_k([["a", "b", "c"]], gains, 3) == pytest.approx(1.0)


def test_hand_computed_value() -> None:
    # 결과 순서 c(1점), x(0점), a(3점) / 이상적 순서 a(3), b(2), c(1)
    dcg = 1 / log2(2) + 0 / log2(3) + 3 / log2(4)
    idcg = 3 / log2(2) + 2 / log2(3) + 1 / log2(4)
    gains = [{"a": 3.0, "b": 2.0, "c": 1.0}]
    assert graded_ndcg_at_k([["c", "x", "a"]], gains, 3) == pytest.approx(dcg / idcg)


def test_higher_gain_first_scores_higher() -> None:
    gains = [{"exact": 3.0, "partial": 1.0}]
    exact_first = graded_ndcg_at_k([["exact", "partial"]], gains, 2)
    partial_first = graded_ndcg_at_k([["partial", "exact"]], gains, 2)
    assert exact_first > partial_first


def test_binary_gains_match_binary_ndcg() -> None:
    ranked = [["a", "x", "b"], ["y", "c"]]
    relevant = [{"a", "b"}, {"c", "d"}]
    gains = [dict.fromkeys(r, 1.0) for r in relevant]
    assert graded_ndcg_at_k(ranked, gains, 3) == pytest.approx(ndcg_at_k(ranked, relevant, 3))


def test_ideal_uses_top_k_gains_only() -> None:
    # k=1이면 이상적 DCG는 가장 큰 점수 하나만 쓴다
    gains = [{"a": 3.0, "b": 2.0}]
    assert graded_ndcg_at_k([["b"]], gains, 1) == pytest.approx(2.0 / 3.0)


def test_duplicate_ids_count_once() -> None:
    gains = [{"a": 1.0}]
    assert graded_ndcg_at_k([["a", "a"]], gains, 2) == pytest.approx(1.0)


def test_queries_without_positive_gain_are_excluded() -> None:
    ranked = [["a"], ["b"]]
    gains = [{"a": 2.0}, {"b": 0.0}]
    assert graded_ndcg_at_k(ranked, gains, 1) == pytest.approx(1.0)
    assert graded_ndcg_at_k([["b"]], [{}], 1) == 0.0


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_gain(bad: float) -> None:
    with pytest.raises(ValueError, match="gain"):
        graded_ndcg_at_k([["a"]], [{"a": bad}], 1)


def test_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        graded_ndcg_at_k([["a"]], [{"a": 1.0}], 0)
    with pytest.raises(ValueError):
        graded_ndcg_at_k([["a"], ["b"]], [{"a": 1.0}], 1)

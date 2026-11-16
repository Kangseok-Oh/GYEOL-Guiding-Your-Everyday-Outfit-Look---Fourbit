"""Evaluation metrics shared by retrieval and ranking modules.

시그니처는 계약 src/contracts/metrics.py를 따른다.
- ranked: 쿼리(사용자)별 결과 ID 목록, 점수 내림차순
- relevant: 같은 순서의 정답 ID 집합 (중복 ID는 하나로 센다)
- 반환값은 전체 쿼리 평균이며, 정답이 빈 쿼리는 평균에서 제외한다
- relevance는 이진(정답이면 1)
"""

from collections.abc import Collection, Sequence
from math import isfinite, log2

from src.contracts.metrics import AucMetric, CoverageMetric, RankingMetric

__all__ = ["auc", "coverage", "hit_rate_at_k", "mrr", "ndcg_at_k", "recall_at_k"]


def _validate_ranking_inputs(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[Collection[str]],
    k: int,
) -> None:
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if len(ranked) != len(relevant):
        raise ValueError("ranked and relevant must contain the same number of queries.")


def _mean(scores: list[float]) -> float:
    return sum(scores) / len(scores) if scores else 0.0


def mrr(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[Collection[str]],
    k: int,
) -> float:
    """Mean Reciprocal Rank. Queries with no relevant items are excluded."""
    _validate_ranking_inputs(ranked, relevant, k)

    scores: list[float] = []

    for results, targets in zip(ranked, relevant, strict=True):
        target_set = set(targets)
        if not target_set:
            continue

        reciprocal_rank = 0.0

        for index, item_id in enumerate(results[:k], start=1):
            if item_id in target_set:
                reciprocal_rank = 1.0 / index
                break

        scores.append(reciprocal_rank)

    return _mean(scores)


def ndcg_at_k(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[Collection[str]],
    k: int,
) -> float:
    """Mean binary NDCG@K. Queries with no relevant items are excluded."""
    _validate_ranking_inputs(ranked, relevant, k)

    scores: list[float] = []

    for results, targets in zip(ranked, relevant, strict=True):
        target_set = set(targets)
        if not target_set:
            continue

        # 결과에 같은 정답 ID가 두 번 나와도 한 번만 이득으로 센다 (NDCG가 1을 넘지 않게).
        seen: set[str] = set()
        dcg = 0.0
        for index, item_id in enumerate(results[:k], start=1):
            if item_id in target_set and item_id not in seen:
                seen.add(item_id)
                dcg += 1.0 / log2(index + 1)

        ideal_hits = min(len(target_set), k)
        idcg = sum(1.0 / log2(index + 1) for index in range(1, ideal_hits + 1))

        scores.append(dcg / idcg)

    return _mean(scores)


def hit_rate_at_k(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[Collection[str]],
    k: int,
) -> float:
    """Mean HitRate@K. Queries with no relevant items are excluded."""
    _validate_ranking_inputs(ranked, relevant, k)

    scores: list[float] = []

    for results, targets in zip(ranked, relevant, strict=True):
        target_set = set(targets)
        if not target_set:
            continue

        hit = any(item_id in target_set for item_id in results[:k])
        scores.append(float(hit))

    return _mean(scores)


def recall_at_k(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[Collection[str]],
    k: int,
) -> float:
    """Mean Recall@K. Queries with no relevant items are excluded."""
    _validate_ranking_inputs(ranked, relevant, k)

    scores: list[float] = []

    for results, targets in zip(ranked, relevant, strict=True):
        target_set = set(targets)
        if not target_set:
            continue

        hits = len(set(results[:k]) & target_set)
        scores.append(hits / len(target_set))

    return _mean(scores)


def coverage(
    ranked: Sequence[Sequence[str]],
    catalog_size: int,
    k: int,
) -> float:
    """Unique items appearing in top-K results / total catalog size."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if catalog_size < 0:
        raise ValueError("catalog_size cannot be negative.")

    if catalog_size == 0:
        return 0.0

    recommended_items = {item_id for results in ranked for item_id in results[:k]}

    return len(recommended_items) / catalog_size


def auc(
    labels: Sequence[int],
    scores: Sequence[float],
) -> float:
    """Binary ROC AUC, calculated using average ranks for tied scores.

    numpy 배열도 받는다 (len()과 원소 비교만 쓴다).
    """
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length.")

    if len(labels) == 0:
        raise ValueError("AUC requires at least one sample.")

    if any(label not in (0, 1) for label in labels):
        raise ValueError("AUC labels must contain only 0 and 1.")

    # NaN·inf가 섞이면 정렬 순서가 정해지지 않아 결과가 틀어진다.
    if not all(isfinite(float(score)) for score in scores):
        raise ValueError("AUC scores must be finite numbers.")

    positives = int(sum(int(label) for label in labels))
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires both positive and negative labels.")

    # Sort by prediction score, ascending.
    ordered = sorted(
        ((float(score), int(label)) for score, label in zip(scores, labels, strict=True)),
        key=lambda pair: pair[0],
    )

    # Mann-Whitney U statistic using average ranks for ties.
    positive_rank_sum = 0.0
    index = 0

    while index < len(ordered):
        end = index + 1

        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1

        # Ranks are 1-based. Tied samples receive their average rank.
        average_rank = ((index + 1) + end) / 2

        positive_rank_sum += average_rank * sum(label for _, label in ordered[index:end])

        index = end

    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


# 계약(src/contracts/metrics.py)과 시그니처가 맞는지 mypy가 확인한다.
_RANKING_METRICS: tuple[RankingMetric, ...] = (mrr, ndcg_at_k, hit_rate_at_k, recall_at_k)
_COVERAGE_METRIC: CoverageMetric = coverage
_AUC_METRIC: AucMetric = auc

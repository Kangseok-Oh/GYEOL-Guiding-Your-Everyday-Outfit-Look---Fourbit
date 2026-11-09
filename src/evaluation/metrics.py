"""모든 평가 지표의 유일한 구현 (AGENTS.md 8장, src/contracts/metrics.py 시그니처).

공통 규칙: 반환값은 전체 쿼리(사용자) 평균. 정답이 빈 쿼리는 평균에서 제외한다.
relevance는 이진(정답이면 1)이다.
"""

from collections.abc import Collection, Sequence

import numpy as np


def _usable(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]]
) -> list[tuple[Sequence[str], Collection[str]]]:
    if len(ranked) != len(relevant):
        raise ValueError("ranked와 relevant의 쿼리 수가 다르다.")
    return [(r, rel) for r, rel in zip(ranked, relevant, strict=True) if len(rel) > 0]


def mrr(ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int) -> float:
    """Mean Reciprocal Rank. 상위 k 밖에 정답이 있으면 0으로 친다."""
    pairs = _usable(ranked, relevant)
    if not pairs:
        return 0.0
    total = 0.0
    for r, rel in pairs:
        for i, pid in enumerate(r[:k]):
            if pid in rel:
                total += 1.0 / (i + 1)
                break
    return total / len(pairs)


def ndcg_at_k(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int
) -> float:
    """이진 relevance의 NDCG@k. 정답이 k보다 많으면 IDCG는 상위 k개 기준이다."""
    pairs = _usable(ranked, relevant)
    if not pairs:
        return 0.0
    total = 0.0
    for r, rel in pairs:
        dcg = sum(1.0 / np.log2(i + 2) for i, pid in enumerate(r[:k]) if pid in rel)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
        total += dcg / idcg
    return total / len(pairs)


def hit_rate_at_k(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int
) -> float:
    """상위 k에 정답이 하나라도 있는 쿼리 비율."""
    pairs = _usable(ranked, relevant)
    if not pairs:
        return 0.0
    return sum(any(pid in rel for pid in r[:k]) for r, rel in pairs) / len(pairs)


def recall_at_k(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int
) -> float:
    """상위 k가 정답 집합의 몇 %를 찾았는지."""
    pairs = _usable(ranked, relevant)
    if not pairs:
        return 0.0
    return sum(len(set(r[:k]) & set(rel)) / len(rel) for r, rel in pairs) / len(pairs)


def coverage(ranked: Sequence[Sequence[str]], catalog_size: int, k: int) -> float:
    """상위 k에 한 번 이상 등장한 고유 상품 수 / catalog_size."""
    if catalog_size <= 0:
        raise ValueError("catalog_size는 1 이상이어야 한다.")
    seen = {pid for r in ranked for pid in r[:k]}
    return len(seen) / catalog_size


def auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Mann-Whitney U 기반 ROC AUC. 양성 또는 음성이 없으면 계산 불가다."""
    labels_arr = np.asarray(labels)
    pos = labels_arr == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC는 양성과 음성이 모두 있어야 한다.")
    from scipy.stats import rankdata

    ranks = rankdata(np.asarray(scores, dtype=np.float64))
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

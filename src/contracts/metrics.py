"""평가 지표 함수 시그니처 계약 (A → B, C).

구현은 src/evaluation/metrics.py에만 둔다 (AGENTS.md 8장). 이 파일은 시그니처만 정의한다.

공통 규칙:
- ranked: 쿼리(또는 사용자)별 추천·검색 결과 ID 목록, 점수 내림차순
- relevant: 같은 순서의 정답 ID 집합
- 반환값은 전체 쿼리(사용자) 평균. 정답이 빈 쿼리는 평균에서 제외한다
- relevance는 이진(정답이면 1)

구현해야 할 함수 (src/evaluation/metrics.py):
    mrr(ranked, relevant, k) -> float                    # RankingMetric (상위 k 밖이면 0)
    ndcg_at_k(ranked, relevant, k) -> float              # RankingMetric
    hit_rate_at_k(ranked, relevant, k) -> float          # RankingMetric
    recall_at_k(ranked, relevant, k) -> float            # RankingMetric
    coverage(ranked, catalog_size, k) -> float           # CoverageMetric
    auc(labels, scores) -> float                         # AucMetric
"""

from collections.abc import Collection, Sequence
from typing import Protocol


class RankingMetric(Protocol):
    def __call__(
        self,
        ranked: Sequence[Sequence[str]],
        relevant: Sequence[Collection[str]],
        k: int,
    ) -> float: ...


class CoverageMetric(Protocol):
    def __call__(self, ranked: Sequence[Sequence[str]], catalog_size: int, k: int) -> float:
        """상위 k개에 한 번 이상 등장한 고유 상품 수 / catalog_size."""
        ...


class AucMetric(Protocol):
    def __call__(self, labels: Sequence[int], scores: Sequence[float]) -> float: ...

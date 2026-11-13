"""BM25 + CLIP 결합 검색 (decisions.md "검색 결합").

텍스트 쿼리는 CLIP 벡터 검색과 BM25가 각각 상위 `candidates`개를 뽑고, 순위 기반 결합(RRF)으로
합친다. 속성어를 그대로 쓴 쿼리는 BM25가, 뜻이 같은 다른 표현·자연어 문장은 CLIP이 강해 서로
보완한다 (docs/search_report.md). 이미지가 들어간 쿼리는 CLIP만 쓴다 (이미지 평가 전).

RRF 점수: 상품 p에 대해 (1 - w) / (k + CLIP 순위) + w / (k + BM25 순위). 목록에 없으면 그 항은 0.
반환 점수는 두 목록 모두 1위일 때의 최댓값 1 / (k + 1)로 나눠 (0, 1]로 맞춘다.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from src.contracts.search import SearchEngine, SearchHit


@dataclass(frozen=True)
class FusionSettings:
    enabled: bool
    bm25_weight: float
    rrf_k: int
    candidates: int

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FusionSettings":
        f = config["search"].get("fusion") or {}
        settings = cls(
            enabled=bool(f.get("enabled", False)),
            bm25_weight=float(f.get("bm25_weight", 0.3)),
            rrf_k=int(f.get("rrf_k", 60)),
            candidates=int(f.get("candidates", 100)),
        )
        if not 0.0 <= settings.bm25_weight <= 1.0:
            raise ValueError("search.fusion.bm25_weight는 0~1 사이여야 한다.")
        if settings.rrf_k < 0 or settings.candidates <= 0:
            raise ValueError("search.fusion.rrf_k는 0 이상, candidates는 1 이상이어야 한다.")
        return settings


def rrf_fuse(
    vector_ids: Sequence[str],
    text_ids: Sequence[str],
    bm25_weight: float,
    rrf_k: int,
    k: int,
) -> list[SearchHit]:
    """두 순위 목록을 RRF로 합쳐 점수 내림차순 최대 k개를 돌려준다 (동점은 상품 ID 순)."""
    scores: dict[str, float] = {}
    for weight, ids in ((1.0 - bm25_weight, vector_ids), (bm25_weight, text_ids)):
        for rank, pid in enumerate(ids, start=1):
            scores[pid] = scores.get(pid, 0.0) + weight / (rrf_k + rank)
    top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    scale = float(rrf_k + 1)
    return [SearchHit(product_id=pid, score=s * scale) for pid, s in top]


class FusionSearchEngine:
    """SearchEngine 계약 구현. 텍스트 전용 쿼리만 결합하고, 이미지가 있으면 벡터 검색만 쓴다."""

    def __init__(self, vector: SearchEngine, text: SearchEngine, settings: FusionSettings) -> None:
        self._vector = vector
        self._text = text
        self._settings = settings

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        if text is None or image is not None:
            return self._vector.search(text, image, k)
        if k <= 0:
            return []
        n = max(self._settings.candidates, k)
        vector_ids = [h.product_id for h in self._vector.search(text, None, n)]
        text_ids = [h.product_id for h in self._text.search(text, None, n)]
        s = self._settings
        return rrf_fuse(vector_ids, text_ids, s.bm25_weight, s.rrf_k, k)

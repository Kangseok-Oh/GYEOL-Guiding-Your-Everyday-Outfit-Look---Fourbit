"""CLIP 멀티모달 검색 엔진 (SearchEngine 계약 구현, B → D).

상품 벡터는 이미지·텍스트 임베딩을 섞어 하나의 FAISS 인덱스에 넣고 (build.py),
쿼리도 같은 방식으로 섞어 한 번만 검색한다. 하이브리드 쿼리도 인덱스 조회는 1회다.
"""

import logging
from typing import Any

import numpy as np
from PIL import Image

from src.common.config import get_path
from src.contracts.search import SearchHit
from src.search.embedding import ClipEmbedder, Embedder, l2_normalize
from src.search.index import VectorIndex

logger = logging.getLogger(__name__)


class ClipSearchEngine:
    def __init__(self, embedder: Embedder, index: VectorIndex, hybrid_text_weight: float) -> None:
        if not 0.0 <= hybrid_text_weight <= 1.0:
            raise ValueError("hybrid_text_weight는 0~1 사이여야 한다.")
        self._embedder = embedder
        self._index = index
        self._hybrid_text_weight = hybrid_text_weight

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        if text is None and image is None:
            raise ValueError("text와 image 중 하나 이상이 필요하다.")
        if k <= 0:
            return []
        query = self.encode_query(text, image)
        return [SearchHit(product_id=pid, score=s) for pid, s in self._index.search(query, k)[0]]

    def encode_query(self, text: str | None, image: Image.Image | None) -> np.ndarray:
        """(1, dim) 쿼리 벡터. 텍스트·이미지가 모두 있으면 hybrid_text_weight로 섞는다."""
        parts: list[tuple[float, np.ndarray]] = []
        if text is not None:
            parts.append((self._hybrid_text_weight, self._embedder.encode_texts([text])))
        if image is not None:
            parts.append((1.0 - self._hybrid_text_weight, self._embedder.encode_images([image])))
        if len(parts) == 1:
            return parts[0][1]
        return l2_normalize(sum(w * v for w, v in parts))  # type: ignore[arg-type]


def load_search_engine(config: dict[str, Any]) -> ClipSearchEngine:
    """paths.index_dir의 인덱스와 search.clip_model로 엔진을 만든다 (서빙에서 호출)."""
    index = VectorIndex.load(get_path("index_dir", config), config)
    model = str(config["search"]["clip_model"])
    if index.meta.get("clip_model") != model:
        raise ValueError(
            f"인덱스를 만든 모델({index.meta.get('clip_model')})과 설정 모델({model})이 다르다. "
            "인덱스를 다시 빌드한다: uv run python -m src.search.build"
        )
    return ClipSearchEngine(
        embedder=ClipEmbedder.from_config(config),
        index=index,
        hybrid_text_weight=float(config["search"]["hybrid_text_weight"]),
    )

"""CLIP 멀티모달 검색 엔진 (SearchEngine 계약 구현, B → D).

상품 벡터는 이미지·텍스트 임베딩을 섞어 하나의 FAISS 인덱스에 넣고 (build.py),
쿼리도 같은 방식으로 섞어 한 번만 검색한다. 하이브리드 쿼리도 인덱스 조회는 1회다.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.common.config import get_path
from src.contracts.search import SearchEngine, SearchHit
from src.search.bm25 import BM25_DIR, Bm25SearchEngine
from src.search.composed import ComposedSearchEngine, ComposedSearcher, ComposedSettings
from src.search.embedding import ClipEmbedder, Embedder, l2_normalize
from src.search.fusion import FusionSearchEngine, FusionSettings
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


def load_search_engine(config: dict[str, Any]) -> SearchEngine:
    """paths.index_dir의 인덱스와 search.clip_model로 엔진을 만든다 (서빙에서 호출).

    search.fusion.enabled면 같은 디렉터리의 BM25 인덱스와 결합한다 (src/search/fusion.py).
    search.composed.enabled면 사진 + 속성 변경 문구를 수정형 검색으로 처리한다
    (src/search/composed.py).
    BM25 인덱스가 없으면(결합 기능 전에 만든 인덱스) 경고 후 CLIP만 쓰고, 있는데 상품 목록이
    벡터 인덱스와 다르면 시작할 때 실패한다.
    """
    index_dir = get_path("index_dir", config)
    index = VectorIndex.load(index_dir, config)
    model = str(config["search"]["clip_model"])
    if index.meta.get("clip_model") != model:
        raise ValueError(
            f"인덱스를 만든 모델({index.meta.get('clip_model')})과 설정 모델({model})이 다르다. "
            "인덱스를 다시 빌드한다: uv run python -m src.search.build"
        )
    clip = ClipSearchEngine(
        embedder=ClipEmbedder.from_config(config),
        index=index,
        hybrid_text_weight=float(config["search"]["hybrid_text_weight"]),
    )
    engine = _with_fusion(clip, index, index_dir, config)
    composed = ComposedSettings.from_config(config)
    if not composed.enabled:
        return engine
    from src.serving.catalog import load_catalog  # 카탈로그 로더는 서빙과 같은 것을 쓴다

    products = pd.DataFrame([p.model_dump() for p in load_catalog(config).all()])
    searcher = ComposedSearcher.from_products(index, products, composed)
    logger.info(
        "수정형 검색 사용 (후보 %d개, 유지 보너스 %.2f)", composed.candidates, composed.keep_bonus
    )
    return ComposedSearchEngine(engine, lambda image: clip.encode_query(None, image), searcher)


def _with_fusion(
    clip: ClipSearchEngine, index: VectorIndex, index_dir: Any, config: dict[str, Any]
) -> SearchEngine:
    settings = FusionSettings.from_config(config)
    if not settings.enabled:
        return clip
    bm25_dir = index_dir / BM25_DIR
    if not bm25_dir.is_dir():
        logger.warning(
            "BM25 인덱스 %s가 없어 CLIP 검색만 쓴다 (빌드: python -m src.search.build)", bm25_dir
        )
        return clip
    bm25 = Bm25SearchEngine.load(bm25_dir)
    if set(bm25.product_ids) != set(index.product_ids):
        raise ValueError(
            f"BM25 인덱스와 벡터 인덱스의 상품 목록이 다르다: {bm25_dir}. "
            "인덱스를 다시 빌드한다: uv run python -m src.search.build"
        )
    logger.info("BM25+CLIP 결합 검색 (bm25_weight=%.2f)", settings.bm25_weight)
    return FusionSearchEngine(clip, bm25, settings)

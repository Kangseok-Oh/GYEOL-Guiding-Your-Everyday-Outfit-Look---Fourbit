"""BM25 텍스트 검색 베이스라인 (명세: BM25 텍스트 단독 검색). 한국어는 Kiwi 형태소로 자른다."""

from collections.abc import Sequence

import bm25s
from kiwipiepy import Kiwi
from PIL import Image

from src.contracts.schemas import Product
from src.contracts.search import SearchHit
from src.search.text import product_document

# 명사, 수사, 외국어·숫자, 어근, 형용사만 검색어로 쓴다 (조사·어미 제외)
_KEEP_TAG_PREFIXES = ("NN", "NR", "NP", "SL", "SN", "XR", "VA")


class KoreanTokenizer:
    def __init__(self) -> None:
        self._kiwi = Kiwi()

    def __call__(self, text: str) -> list[str]:
        return [
            t.form.lower()
            for t in self._kiwi.tokenize(text)
            if t.tag.startswith(_KEEP_TAG_PREFIXES)
        ]


class Bm25SearchEngine:
    """SearchEngine 계약을 따르는 BM25 검색. 이미지 쿼리는 지원하지 않는다."""

    def __init__(self, products: Sequence[Product]) -> None:
        if not products:
            raise ValueError("상품이 비어 있다.")
        self._tokenize = KoreanTokenizer()
        self._product_ids = [p.product_id for p in products]
        self._retriever = bm25s.BM25()
        corpus = [self._tokenize(product_document(p)) for p in products]
        self._retriever.index(corpus, show_progress=False)

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        if text is None:
            raise ValueError("BM25는 텍스트 쿼리만 지원한다.")
        tokens = self._tokenize(text)
        if not tokens or k <= 0:
            return []
        k = min(k, len(self._product_ids))
        idx, scores = self._retriever.retrieve([tokens], k=k, show_progress=False)
        return [
            SearchHit(product_id=self._product_ids[int(i)], score=float(s))
            for i, s in zip(idx[0], scores[0], strict=True)
            if s > 0
        ]

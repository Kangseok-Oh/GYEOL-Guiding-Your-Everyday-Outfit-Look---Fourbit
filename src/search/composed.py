"""수정형 검색: 참조 사진 + 속성을 바꾸는 문구 → 요청한 속성만 바뀐 상품.

    engine = ComposedSearchEngine(...)
    engine.search("빨간색, 반팔로", photo, k=10)

1. 문구 해석 (parse_modification): 규칙과 사전으로 목표 속성을 읽는다. 외부 API를 쓰지 않는다.
2. 기준 상품: 사진과 가장 비슷한 카탈로그 상품을 참조로 삼는다. "더 밝게", "더 저렴하게"처럼
   참조 상품 기준의 상대 조건과 "나머지 속성 유지" 판단에 쓴다.
3. 후보: 사진 벡터로 인덱스에서 상위 candidates개를 뽑는다.
4. 거르기·정렬: 목표 속성을 만족하는 후보만 남기고, 사진 유사도 + 유지한 속성 수 × keep_bonus로
   정렬한다. 모자라면 후보를 넓히고, 그래도 모자라면 사진이 비슷한 상품으로 채운다.
문구에서 읽은 속성이 없으면 현재 하이브리드 검색과 같다.
"""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.contracts.search import SearchEngine, SearchHit
from src.search.composed_testset import hue_and_tone, kept_attrs, product_attributes, target_mask
from src.search.composed_vocab import (
    AUDIENCE_WORDS,
    BRIGHTER_WORDS,
    CATEGORY_ALIASES,
    CHEAPER_WORDS,
    COLOR_ALIASES,
    DARKER_WORDS,
    HOOD_WORDS,
    SLEEVE_WORDS,
)


@dataclass(frozen=True)
class Vocabulary:
    """카탈로그 값과 동의어. 긴 표현부터 찾아 '연한 분홍색'이 '분홍색'보다 먼저 잡히게 한다."""

    colors: dict[str, str]  # 표현 → 카탈로그 색 이름
    categories: dict[str, str]  # 표현 → 카탈로그 소분류

    @classmethod
    def from_catalog(cls, colors: list[str], categories: list[str]) -> "Vocabulary":
        color_map = {c: c for c in colors}
        for name, alts in COLOR_ALIASES.items():
            if name in color_map:
                for alt in alts:
                    color_map.setdefault(alt, name)
        category_map = {c: c for c in categories}
        for name, alts in CATEGORY_ALIASES.items():
            if name in category_map:
                for alt in alts:
                    category_map.setdefault(alt, name)
        return cls(colors=color_map, categories=category_map)


def _longest_match(text: str, table: Mapping[str, str]) -> str | None:
    best: tuple[int, str] | None = None
    for phrase, value in table.items():
        for m in re.finditer(re.escape(phrase), text):
            # "반바지"의 "바지"처럼 더 긴 단어의 일부는 건너뛴다
            if m.start() > 0 and "가" <= text[m.start() - 1] <= "힣":
                continue
            if best is None or len(phrase) > best[0]:
                best = (len(phrase), value)
    return best[1] if best else None


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    return any(w in text for w in words)


def parse_modification(text: str, vocab: Vocabulary) -> dict[str, Any]:
    """'빨간색, 반팔로' → {'color': '빨간색', 'sleeve': '짧은'}.

    상대 조건은 기준 상품이 정해져야 값이 되므로 표시만 한다:
    {'tone': '밝게'|'어둡게'}, {'cheaper': True}.
    """
    # "원피스 말고 치마로"처럼 바꾸기 전 값을 말하면 그 뒤만 본다
    t = re.split(r"말고|대신", text.strip())[-1]
    out: dict[str, Any] = {}
    if _has_any(t, BRIGHTER_WORDS):
        out["tone"] = "밝게"
    elif _has_any(t, DARKER_WORDS):
        out["tone"] = "어둡게"
    else:
        color = _longest_match(t, vocab.colors)
        if color is not None:
            out["color"] = color
    category = _longest_match(t, vocab.categories)
    # "후드 달린 걸로"는 종류를 후드로 바꾸는 게 아니라 후드를 더하는 요청이다
    if category is not None and not (category == "후드" and _has_any(t, HOOD_WORDS)):
        out["category"] = category
    for value, words in AUDIENCE_WORDS.items():
        if _has_any(t, words):
            out["audience"] = value
            break
    for value, words in SLEEVE_WORDS.items():
        if _has_any(t, words):
            out["sleeve"] = value
            break
    if _has_any(t, HOOD_WORDS):
        out["hood"] = True
    if _has_any(t, CHEAPER_WORDS):
        out["cheaper"] = True
    return out


def resolve_target(
    parsed: Mapping[str, Any], anchor: Mapping[str, Any], price_ratio: float
) -> dict[str, Any]:
    """기준 상품(anchor) 속성으로 상대 조건을 벤치마크와 같은 목표 형식으로 바꾼다."""
    target = {k: v for k, v in parsed.items() if k not in ("tone", "cheaper")}
    if "tone" in parsed:
        hue, tone = hue_and_tone(str(anchor["color"]))
        target["hue"] = hue
        target["tone_above" if parsed["tone"] == "밝게" else "tone_below"] = tone
    if parsed.get("cheaper"):
        target["max_price"] = round(float(anchor["price"]) * price_ratio)
    return target


WIDEN_FACTOR = 5  # 목표 속성을 만족하는 후보가 모자랄 때 후보를 넓히는 배수


@dataclass(frozen=True)
class ComposedSettings:
    enabled: bool
    candidates: int
    keep_bonus: float
    price_ratio: float

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ComposedSettings":
        c = config["search"].get("composed") or {}
        s = cls(
            enabled=bool(c.get("enabled", False)),
            candidates=int(c.get("candidates", 300)),
            keep_bonus=float(c.get("keep_bonus", 0.0)),
            price_ratio=float(c.get("price_ratio", 0.7)),
        )
        if s.candidates <= 0 or s.keep_bonus < 0 or not 0 < s.price_ratio < 1:
            raise ValueError(
                "search.composed: candidates > 0, keep_bonus >= 0, 0 < price_ratio < 1"
            )
        return s


class ComposedSearcher:
    """벡터 단계의 수정형 검색. 서빙(ComposedSearchEngine)과 평가(composed_eval)가 같이 쓴다."""

    def __init__(
        self, index: Any, attrs: pd.DataFrame, vocab: Vocabulary, settings: ComposedSettings
    ) -> None:
        missing = set(index.product_ids) - set(attrs.index)
        if missing:
            raise ValueError(
                f"상품 속성이 없는 인덱스 상품 {len(missing)}개 (예: {next(iter(missing))})"
            )
        self._index = index
        self._attrs = attrs
        self._vocab = vocab
        self._settings = settings

    @classmethod
    def from_products(
        cls, index: Any, products: pd.DataFrame, settings: ComposedSettings
    ) -> "ComposedSearcher":
        vocab = Vocabulary.from_catalog(
            sorted(products["color"].unique()), sorted(products["category_l3"].unique())
        )
        return cls(index, product_attributes(products), vocab, settings)

    def parse(self, text: str) -> dict[str, Any]:
        return parse_modification(text, self._vocab)

    def search(
        self, image_vector: np.ndarray, parsed: Mapping[str, Any], k: int
    ) -> list[SearchHit]:
        """image_vector (1, dim). parsed는 parse()의 결과로, 비어 있지 않아야 한다.

        목표 속성을 만족하는 후보가 k개보다 적으면 후보를 WIDEN_FACTOR배로 넓혀 다시 찾고,
        그래도 모자라면 목표 속성이 맞지 않는 후보를 사진 유사도 순으로 뒤에 붙인다.
        텍스트를 다시 인코딩하지 않아 응답 시간이 늘지 않는다.
        """
        n = max(self._settings.candidates, k)
        for size in (n, n * WIDEN_FACTOR):
            cand = self._index.search(image_vector, size)[0]
            if not cand:
                return []
            ids = [pid for pid, _ in cand]
            sims = np.array([s for _, s in cand], dtype=np.float32)
            sub = self._attrs.loc[ids]
            anchor = sub.iloc[0]  # 사진과 가장 비슷한 상품을 기준으로 삼는다
            target = resolve_target(parsed, anchor, self._settings.price_ratio)
            ok = target_mask(sub, target)
            if ok.sum() >= k:
                break
        _, kept = kept_attrs(sub, anchor, target)
        score = sims + self._settings.keep_bonus * kept
        ranked = np.argsort(-score, kind="stable")
        order = [i for i in ranked if ok[i]][:k]
        if len(order) < k:  # 목표 속성을 만족하는 상품이 모자라면 사진이 비슷한 순으로 채운다
            order += [i for i in ranked if not ok[i]][: k - len(order)]
        return [SearchHit(product_id=ids[i], score=float(score[i])) for i in order]


class ComposedSearchEngine:
    """SearchEngine 계약 구현. 사진 + 문구이고 문구에서 속성 변경을 읽으면 수정형으로 찾고,
    나머지는 기존 엔진(inner)에 넘긴다. API 응답의 search_type은 그대로 'hybrid'다."""

    def __init__(
        self,
        inner: SearchEngine,
        encode_image: Callable[[Image.Image], np.ndarray],
        searcher: ComposedSearcher,
    ) -> None:
        self._inner = inner
        self._encode_image = encode_image
        self._searcher = searcher

    @property
    def searcher(self) -> ComposedSearcher:
        return self._searcher

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        if text is None or image is None or k <= 0:
            return self._inner.search(text, image, k)
        parsed = self._searcher.parse(text)
        if not parsed:
            return self._inner.search(text, image, k)
        return self._searcher.search(self._encode_image(image), parsed, k)


logger = logging.getLogger(__name__)

__all__ = [
    "ComposedSearchEngine",
    "ComposedSearcher",
    "ComposedSettings",
    "Vocabulary",
    "parse_modification",
    "resolve_target",
]

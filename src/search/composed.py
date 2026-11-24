"""수정형 검색: 참조 사진 + 속성을 바꾸는 문구 → 요청한 속성만 바뀐 상품.

    engine = ComposedSearchEngine(...)
    engine.search("빨간색, 반팔로", photo, k=10)

1. 문구 해석 (parse_modification): 규칙과 사전으로 목표 속성을 읽는다. 외부 API를 쓰지 않는다.
2. 기준 상품: 사진과 가장 비슷한 카탈로그 상품을 참조로 삼는다. "더 밝게", "더 저렴하게"처럼
   참조 상품 기준의 상대 조건과 "나머지 속성 유지" 판단에 쓴다.
3. 후보: 사진 벡터로 인덱스에서 상위 candidates개를 뽑는다.
4. 거르기·정렬: 목표 속성을 만족하는 후보만 남기고, 사진 유사도 + 유지한 속성 수 × keep_bonus로
   정렬한다. 모자라면 현재 하이브리드 검색 결과로 채운다.
문구에서 읽은 속성이 없으면 현재 하이브리드 검색과 같다.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.search.composed_testset import (
    AUDIENCE_TEXT,
    SLEEVE_TEXT,
    hue_and_tone,
)
from src.search.queries import CATEGORY_SYNONYMS, COLOR_SYNONYMS

AUDIENCE_WORDS = {
    "여성": ("여성용", "여성", "여자"),
    "남성": ("남성용", "남성", "남자"),
    "아동": ("아이 옷", "아동용", "아동", "아이", "키즈"),
}
SLEEVE_WORDS = {
    "없음": ("민소매", "소매 없는", "슬리브리스"),
    "짧은": ("반팔", "짧은 소매", "반소매"),
    "긴": ("긴팔", "긴 소매", "긴소매"),
}
HOOD_WORDS = ("후드 달린", "후드 있는", "후드가 있는", "모자 달린")
CHEAPER_WORDS = ("더 저렴", "더 싼", "싼 걸", "저렴한", "가성비")
BRIGHTER_WORDS = ("더 밝은", "밝은 색", "밝게", "연한 색", "더 연한")
DARKER_WORDS = ("더 어두운", "어두운 색", "어둡게", "진한 색", "더 진한")


@dataclass(frozen=True)
class Vocabulary:
    """카탈로그 값과 동의어. 긴 표현부터 찾아 '연한 분홍색'이 '분홍색'보다 먼저 잡히게 한다."""

    colors: dict[str, str]  # 표현 → 카탈로그 색 이름
    categories: dict[str, str]  # 표현 → 카탈로그 소분류

    @classmethod
    def from_catalog(cls, colors: list[str], categories: list[str]) -> "Vocabulary":
        color_map = {c: c for c in colors}
        for name, alts in COLOR_SYNONYMS.items():
            if name in color_map:
                for alt in alts:
                    color_map.setdefault(alt, name)
        category_map = {c: c for c in categories}
        for name, alts in CATEGORY_SYNONYMS.items():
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


__all__ = [
    "AUDIENCE_TEXT",
    "SLEEVE_TEXT",
    "Vocabulary",
    "parse_modification",
    "resolve_target",
]

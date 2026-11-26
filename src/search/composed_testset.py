"""수정형 검색 평가 벤치마크 (decisions.md "수정형 검색 평가 기준").

    uv run --env-file .env python -m src.search.composed_testset

수정형 검색: 참조 상품 사진 + 속성을 바꾸는 문구("빨간색으로", "반팔로")를 받아, 사진 상품의
나머지 특징은 유지하고 요청한 속성만 바뀐 상품을 찾는다.

정답은 사람이 고르지 않고 상품표 속성으로 점수를 매긴다 (graded relevance).
비교 속성은 색상·종류(소분류)·대상(여성/남성/아동)·소매·후드다.

    3점: 목표 속성이 맞고 참조 상품과 같은 디자인 (H&M 상품번호 앞 7자리)
    2점: 목표 속성이 맞고 나머지 비교 속성이 모두 참조 상품과 같다
    1점: 목표 속성이 맞고 나머지 비교 속성 중 partial_min_matches개 이상 같다
         (후드가 없는 것끼리는 같다고 세지 않는다. 대부분의 상품이 후드가 없어 변별력이 없다)
    0점: 그 외 (목표 속성이 틀리면 항상 0점)

점수는 상품 수만큼 많아 파일에 저장하지 않고, 평가할 때 gains()로 계산한다.
속성 라벨은 상품표 필드(색상, 소분류, 대분류)와 상품 설명의 키워드(소매, 후드)에서만 뽑는다.
검색에 쓰는 모델로 라벨을 만들면 평가가 그 모델에 유리해지기 때문이다.
설명에 소매·후드가 적혀 있지 않은 상품은 "모름"이라 목표 속성이 맞지 않는 것으로 본다.
그래서 소매·후드 질의의 점수는 하한값이다.

split은 참조 상품의 디자인 단위로 valid/test를 나눈다. 튜닝은 valid로만 한다 (AGENTS.md 8장).
"""

import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_config, get_path
from src.common.seed import make_rng
from src.search.composed_vocab import (
    AUDIENCE_PARAPHRASE,
    CATEGORY_ALIASES,
    COLOR_ALIASES,
    HOOD_PARAPHRASE,
    PRICE_PARAPHRASE,
    SLEEVE_PARAPHRASE,
    TONE_PARAPHRASE,
)

logger = logging.getLogger(__name__)

QUERY_TYPES = (
    "color",
    "tone",
    "category",
    "audience",
    "sleeve",
    "hood",
    "price",
    "color_sleeve",
)
COMPARE_ATTRS = ("color", "category", "audience", "sleeve", "hood")

# 색 밝기: 색상 이름 앞말로 정한다. 큰 값이 밝다.
TONE_RANK = {"어두운": 0, "기본": 1, "연한": 2, "밝은": 2}
# 목표 색으로 쓰지 않는 값 (이름만으로 색을 알 수 없거나 질의 문구가 어색하다)
NON_TARGET_COLORS = frozenset({"그 외", "알 수 없음", "투명", "금색", "은색", "동색"})

AUDIENCE_OF_L1 = {"여성복": "여성", "남성복": "남성", "아동복": "아동"}
AUDIENCE_TEXT = {"여성": "여성용으로", "남성": "남성용으로", "아동": "아이 옷으로"}

SLEEVE_PATTERNS = (  # 앞에 있는 것이 우선한다 ("소매 없는 긴 원피스" → 없음)
    ("없음", r"민소매|소매 ?없는|소매가 없는|sleeveless"),
    ("짧은", r"짧은 소매|반소매|반팔|short sleeve"),
    ("긴", r"긴 소매|긴소매|긴팔|long sleeve"),
)
SLEEVE_TEXT = {"없음": "민소매로", "짧은": "반팔로", "긴": "긴팔로"}
SLEEVE_CATEGORY_OVERRIDE = {"탱크톱": "없음"}
HOOD_PATTERN = r"후드|hood"


@dataclass(frozen=True)
class ComposedBenchmarkSettings:
    valid_ratio: float
    per_type: int
    partial_min_matches: int
    price_ratio: float
    category_swaps: tuple[tuple[str, str], ...]
    sleeve_categories: frozenset[str]
    hood_categories: frozenset[str]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ComposedBenchmarkSettings":
        c = config["search"]["composed"]["benchmark"]
        s = cls(
            valid_ratio=float(c["valid_ratio"]),
            per_type=int(c["per_type"]),
            partial_min_matches=int(c["partial_min_matches"]),
            price_ratio=float(config["search"]["composed"]["price_ratio"]),
            category_swaps=tuple((str(a), str(b)) for a, b in c["category_swaps"]),
            sleeve_categories=frozenset(str(x) for x in c["sleeve_categories"]),
            hood_categories=frozenset(str(x) for x in c["hood_categories"]),
        )
        if not 0 < s.valid_ratio < 1:
            raise ValueError("search.composed.benchmark.valid_ratio는 0과 1 사이여야 한다.")
        if s.per_type <= 0 or s.partial_min_matches <= 0:
            raise ValueError(
                "search.composed.benchmark.per_type·partial_min_matches는 1 이상이어야 한다."
            )
        if not 0 < s.price_ratio < 1:
            raise ValueError("search.composed.price_ratio는 0과 1 사이여야 한다.")
        return s


@dataclass(frozen=True)
class ComposedQuery:
    query_id: str
    split: str
    kind: str
    ref_id: str
    text: str  # 정형 문구 (카탈로그 단어 그대로)
    target: dict[str, Any] = field(default_factory=dict)
    paraphrase: str = ""  # 같은 목표를 다른 말로 (동의어, "A 말고 B로" 등)
    # target 키: color(정확한 색 이름), hue+tone_above/tone_below(색 밝기), category, audience,
    # sleeve, hood(True), max_price


def hue_and_tone(color: str) -> tuple[str, str]:
    """'어두운 파란색' → ('파란색', '어두운'), '빨간색' → ('빨간색', '기본')."""
    for prefix in ("어두운", "연한", "밝은", "그 외"):
        if color.startswith(prefix + " "):
            return color[len(prefix) + 1 :], ("기본" if prefix == "그 외" else prefix)
    return color, "기본"


def with_josa(word: str) -> str:
    """'반바지' → '반바지로', '치마' → '치마로', '바지' → '바지로', '셔츠' → '셔츠로',
    '빨간색' → '빨간색으로'. 받침이 없거나 ㄹ 받침이면 '로', 그 외 받침이면 '으로'."""
    last = word[-1]
    if "가" <= last <= "힣":
        jong = (ord(last) - ord("가")) % 28
        return word + ("로" if jong in (0, 8) else "으로")
    return word + "로"


def design_code(image_path: str) -> str:
    """H&M 상품번호(10자리) 앞 7자리. 번호가 없는 경로(샘플 카탈로그 등)는 경로 자체를 쓴다."""
    match = re.search(r"(\d{10})", image_path)
    return match.group(1)[:7] if match else image_path


def product_attributes(products: pd.DataFrame) -> pd.DataFrame:
    """상품별 비교 속성 표. index는 product_id."""
    text = (products["name_ko"].fillna("") + " " + products["desc_ko"].fillna("")).str.lower()
    sleeve = pd.Series(pd.NA, index=products.index, dtype="object")
    for value, pattern in reversed(SLEEVE_PATTERNS):  # 앞의 패턴이 마지막에 덮어써서 우선한다
        sleeve = sleeve.mask(text.str.contains(pattern, regex=True), value)
    for category, value in SLEEVE_CATEGORY_OVERRIDE.items():
        sleeve = sleeve.mask(products["category_l3"] == category, value)
    hues, tones = zip(*(hue_and_tone(c) for c in products["color"]), strict=True)
    return pd.DataFrame(
        {
            "design": [design_code(p) for p in products["image_path"]],
            "color": products["color"].to_numpy(),
            "hue": list(hues),
            "tone": list(tones),
            "category": products["category_l3"].to_numpy(),
            "audience": products["category_l1"].map(AUDIENCE_OF_L1).to_numpy(),
            "sleeve": sleeve.to_numpy(),
            "hood": (
                text.str.contains(HOOD_PATTERN, regex=True) | (products["category_l3"] == "후드")
            ).to_numpy(),
            "price": products["price"].astype(float).to_numpy(),
        },
        index=pd.Index(products["product_id"], name="product_id"),
    )


def _split_of(design: str, valid_ratio: float) -> str:
    digest = hashlib.sha256(f"composed:{design}".encode()).digest()
    return "valid" if int.from_bytes(digest[:8], "big") / 2**64 < valid_ratio else "test"


def target_mask(attrs: pd.DataFrame, target: Mapping[str, Any]) -> np.ndarray:
    mask = np.ones(len(attrs), dtype=bool)
    for key, value in target.items():
        if key in ("color", "category", "audience", "sleeve"):
            mask &= (attrs[key] == value).fillna(False).to_numpy(dtype=bool)
        elif key == "hue":
            mask &= (attrs["hue"] == value).to_numpy()
        elif key in ("tone_above", "tone_below"):
            rank = attrs["tone"].map(TONE_RANK).to_numpy()
            mask &= rank > TONE_RANK[value] if key == "tone_above" else rank < TONE_RANK[value]
        elif key == "hood":
            mask &= attrs["hood"].to_numpy() == bool(value)
        elif key == "max_price":
            mask &= attrs["price"].to_numpy() <= float(value)
        else:
            raise ValueError(f"알 수 없는 목표 속성: {key}")
    return mask


def changed_attrs(target: Mapping[str, Any]) -> set[str]:
    """목표가 바꾸는 비교 속성. 나머지 속성만 '유지' 여부를 본다."""
    changed = set()
    for key in target:
        if key in ("color", "hue", "tone_above", "tone_below"):
            changed.add("color")
        elif key in COMPARE_ATTRS:
            changed.add(key)
    return changed


def kept_attrs(
    attrs: pd.DataFrame, ref: pd.Series, target: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """목표가 바꾸지 않는 비교 속성을 참조 상품과 비교한다.

    (모두 같은지, 같은 속성 수). 참조 상품이 모르는 속성(소매 없음 등)은 비교하지 않고,
    후드는 둘 다 있을 때만 '같은 속성'으로 센다 (대부분의 상품이 후드가 없어 변별력이 없다).
    """
    others = [a for a in COMPARE_ATTRS if a not in changed_attrs(target) and not pd.isna(ref[a])]
    all_same = np.ones(len(attrs), dtype=bool)
    count = np.zeros(len(attrs), dtype=int)
    for a in others:
        eq = (attrs[a] == ref[a]).fillna(False).to_numpy(dtype=bool)
        all_same &= eq
        if a != "hood" or bool(ref["hood"]):
            count += eq
    return all_same, count


def gains(
    query: ComposedQuery, attrs: pd.DataFrame, settings: ComposedBenchmarkSettings
) -> np.ndarray:
    """상품 전체(attrs 순서)에 대한 이 질의의 점수 0~3."""
    ref = attrs.loc[query.ref_id]
    ok = target_mask(attrs, query.target)
    ok &= attrs.index != query.ref_id
    all_same, count = kept_attrs(attrs, ref, query.target)
    out = np.zeros(len(attrs), dtype=np.float32)
    out[ok & (count >= settings.partial_min_matches)] = 1.0
    out[ok & all_same] = 2.0
    out[ok & (attrs["design"].to_numpy() == ref["design"])] = 3.0
    return out


def gain_map(
    ranked: Sequence[str],
    all_gains: np.ndarray,
    ids: np.ndarray,
    k: int,
    pos: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """graded_ndcg_at_k에 넘길 {상품: 점수}.

    검색 결과 상품과, 이상적인 DCG 계산용 상위 k개 점수만 담는다.
    pos({상품: ids 안 위치})를 넘기면 여러 번 부를 때 다시 만들지 않는다.
    """
    top = np.argpartition(-all_gains, min(k, len(all_gains) - 1))[:k]
    out = {str(ids[i]): float(all_gains[i]) for i in top if all_gains[i] > 0}
    if pos is None:
        pos = {str(pid): i for i, pid in enumerate(ids)}
    for pid in ranked:
        i = pos.get(pid)
        if i is not None and all_gains[i] > 0:
            out[pid] = float(all_gains[i])
    return out


# ── 질의 만들기 ────────────────────────────────────────────


@dataclass
class _Builder:
    attrs: pd.DataFrame
    settings: ComposedBenchmarkSettings
    split: str
    queries: list[ComposedQuery] = field(default_factory=list)

    def pool(self) -> pd.DataFrame:
        return self.attrs[self.attrs["split"] == self.split]

    def add(
        self,
        kind: str,
        make: Callable[[pd.Series, np.random.Generator], tuple[str, dict[str, Any]] | None],
        candidates: pd.DataFrame,
    ) -> None:
        rng = make_rng(f"composed:{kind}:{self.split}")
        order = rng.permutation(len(candidates))
        n = 0
        for i in order:
            ref = candidates.iloc[int(i)]
            made = make(ref, rng)
            if made is None:
                continue
            text, target = made
            q = ComposedQuery(
                query_id=f"{self.split[0]}{kind}{n:04d}",
                split=self.split,
                kind=kind,
                ref_id=str(ref.name),
                text=text,
                target=target,
            )
            if (gains(q, self.attrs, self.settings) >= 2).any():  # 2점 이상 정답이 있는 질의만
                self.queries.append(q)
                n += 1
            if n >= self.settings.per_type:
                break
        if n < self.settings.per_type:
            logger.warning(
                "%s %s 질의가 %d개뿐 (목표 %d)", self.split, kind, n, self.settings.per_type
            )


def build_composed_testset(
    attrs: pd.DataFrame, settings: ComposedBenchmarkSettings
) -> list[ComposedQuery]:
    attrs = attrs.copy()
    attrs["split"] = [_split_of(d, settings.valid_ratio) for d in attrs["design"]]
    colors_of_design = attrs.groupby("design")["color"].agg(lambda s: sorted(set(s)))
    swaps: dict[str, list[str]] = {}
    for left, right in settings.category_swaps:
        swaps.setdefault(left, []).append(right)
        swaps.setdefault(right, []).append(left)
    queries: list[ComposedQuery] = []

    for split in ("valid", "test"):
        b = _Builder(attrs, settings, split)
        pool = b.pool()

        def color_q(ref: pd.Series, rng: np.random.Generator) -> tuple[str, dict[str, Any]] | None:
            options = [
                c
                for c in colors_of_design[ref["design"]]
                if c != ref["color"] and c not in NON_TARGET_COLORS and not c.startswith("그 외")
            ]
            if not options:
                return None
            color = str(rng.choice(options))
            return with_josa(color), {"color": color}

        def tone_q(ref: pd.Series, rng: np.random.Generator) -> tuple[str, dict[str, Any]] | None:
            same_hue = [
                c for c in colors_of_design[ref["design"]] if hue_and_tone(c)[0] == ref["hue"]
            ]
            ranks = {TONE_RANK[hue_and_tone(c)[1]] for c in same_hue}
            mine = TONE_RANK[ref["tone"]]
            dirs = [
                d for d, ok in (("밝게", max(ranks) > mine), ("어둡게", min(ranks) < mine)) if ok
            ]
            if not dirs or ref["color"] in NON_TARGET_COLORS:
                return None
            d = str(rng.choice(dirs))
            if d == "밝게":
                return "더 밝은 색으로", {"hue": ref["hue"], "tone_above": ref["tone"]}
            return "더 어두운 색으로", {"hue": ref["hue"], "tone_below": ref["tone"]}

        def category_q(
            ref: pd.Series, rng: np.random.Generator
        ) -> tuple[str, dict[str, Any]] | None:
            options = swaps.get(ref["category"], [])
            if not options:
                return None
            category = str(rng.choice(options))
            return with_josa(category), {"category": category}

        def audience_q(
            ref: pd.Series, rng: np.random.Generator
        ) -> tuple[str, dict[str, Any]] | None:
            if pd.isna(ref["audience"]):
                return None
            audience = str(rng.choice([a for a in AUDIENCE_TEXT if a != ref["audience"]]))
            return AUDIENCE_TEXT[audience], {"audience": audience}

        def sleeve_q(ref: pd.Series, rng: np.random.Generator) -> tuple[str, dict[str, Any]] | None:
            if pd.isna(ref["sleeve"]) or ref["category"] not in settings.sleeve_categories:
                return None
            sleeve = str(rng.choice([s for s in SLEEVE_TEXT if s != ref["sleeve"]]))
            return SLEEVE_TEXT[sleeve], {"sleeve": sleeve}

        def hood_q(ref: pd.Series, rng: np.random.Generator) -> tuple[str, dict[str, Any]] | None:
            if ref["hood"] or ref["category"] not in settings.hood_categories:
                return None
            return "후드 달린 걸로", {"hood": True}

        def price_q(ref: pd.Series, rng: np.random.Generator) -> tuple[str, dict[str, Any]] | None:
            return "더 저렴한 걸로", {
                "max_price": round(float(ref["price"]) * settings.price_ratio)
            }

        def color_sleeve_q(
            ref: pd.Series, rng: np.random.Generator
        ) -> tuple[str, dict[str, Any]] | None:
            c = color_q(ref, rng)
            s = sleeve_q(ref, rng)
            if c is None or s is None:
                return None
            color, sleeve = c[1]["color"], s[1]["sleeve"]
            return f"{color}, {SLEEVE_TEXT[sleeve]}", {"color": color, "sleeve": sleeve}

        makers = {
            "color": color_q,
            "tone": tone_q,
            "category": category_q,
            "audience": audience_q,
            "sleeve": sleeve_q,
            "hood": hood_q,
            "price": price_q,
            "color_sleeve": color_sleeve_q,
        }
        for kind in QUERY_TYPES:
            b.add(kind, makers[kind], pool)
        queries += b.queries
    return [replace(q, paraphrase=paraphrase(q, attrs.loc[q.ref_id])) for q in queries]


def paraphrase(query: ComposedQuery, ref: pd.Series) -> str:
    """정형 문구와 같은 목표를 다른 말로. 동의어가 없으면 정형 문구를 쓴다."""
    rng = make_rng(f"composed-paraphrase:{query.query_id}")

    def pick(options: Sequence[str], default: str) -> str:
        return str(rng.choice(list(options))) if options else default

    t = query.target
    color = pick(COLOR_ALIASES.get(t.get("color", ""), ()), t.get("color", ""))
    if query.kind == "color":
        return with_josa(color)
    if query.kind == "tone":
        return TONE_PARAPHRASE["밝게" if "tone_above" in t else "어둡게"]
    if query.kind == "category":
        before = pick(CATEGORY_ALIASES.get(ref["category"], ()), ref["category"])
        after = pick(CATEGORY_ALIASES.get(t["category"], ()), t["category"])
        return f"{before} 말고 {with_josa(after)}"
    if query.kind == "audience":
        return AUDIENCE_PARAPHRASE[t["audience"]]
    if query.kind == "sleeve":
        return SLEEVE_PARAPHRASE[t["sleeve"]]
    if query.kind == "hood":
        return HOOD_PARAPHRASE
    if query.kind == "price":
        return PRICE_PARAPHRASE
    if query.kind == "color_sleeve":
        return f"{color} {SLEEVE_PARAPHRASE[t['sleeve']]}"
    return query.text


def save_testset(queries: Sequence[ComposedQuery], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(q) for q in queries], ensure_ascii=False, indent=1), encoding="utf-8"
    )


def load_testset(path: Path) -> list[ComposedQuery]:
    return [ComposedQuery(**q) for q in json.loads(path.read_text(encoding="utf-8"))]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = get_config()
    settings = ComposedBenchmarkSettings.from_config(config)
    products = pd.read_parquet(get_path("products", config))
    attrs = product_attributes(products)
    queries = build_composed_testset(attrs, settings)
    out = get_path("composed_testset", config)
    save_testset(queries, out)
    counts = pd.Series([(q.split, q.kind) for q in queries]).value_counts().sort_index()
    logger.info("수정형 검색 질의 %d개 저장: %s\n%s", len(queries), out, counts.to_string())


if __name__ == "__main__":
    main()

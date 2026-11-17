"""검색 평가 테스트셋 생성 (decisions.md "검색 테스트셋").

    uv run --env-file .env python -m src.search.testset

정답은 사람이 상품마다 고르지 않고 규칙으로 정한다. 조건(색상·카테고리)이 맞는 카탈로그 상품은
모두 정답이라 정답 누락이 없고, 카탈로그가 바뀌면 같은 명령으로 다시 만든다.

검색어 종류 (kind):
- attribute: 카탈로그 값 그대로 ("검은색 스웨터")
- paraphrase: attribute와 정답이 같고 말만 바꾼 것 ("블랙 니트"). 단어 일치(BM25)로는 못 찾는다
- natural: 사람이 쓴 상황 검색어 (src/search/queries.py)
- image: 상품 사진을 변형해 넣고 그 상품을 찾는다
- hybrid: 상품 사진 + 다른 색상 이름. 같은 카테고리의 그 색상 상품이 정답

split은 정답 조건 단위로 valid/test를 나눈다. 튜닝은 valid로만 한다 (AGENTS.md 8장).
"""

import hashlib
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from src.common.config import get_config, get_path
from src.common.seed import make_rng
from src.contracts.schemas import Product
from src.search.images import product_image_file
from src.search.queries import (
    CATEGORY_EQUIVALENTS,
    CATEGORY_SYNONYMS,
    COLOR_SYNONYMS,
    GROUP_SYNONYMS,
    NATURAL_QUERIES,
    NaturalQuery,
)

logger = logging.getLogger(__name__)

Kind = Literal["attribute", "paraphrase", "natural", "image", "hybrid"]
Split = Literal["valid", "test"]
KINDS: tuple[Kind, ...] = ("attribute", "paraphrase", "natural", "image", "hybrid")

# 검색어로 쓰기 애매한 카탈로그 값
_VAGUE_VALUES = {"", "알 수 없음", "그 외", "기타"}

# (l1 또는 None, 색상, 카테고리). 카테고리는 l2·l3 중 하나와 맞으면 된다
GroupKey = tuple[str | None, str, str]


@dataclass(frozen=True)
class SearchQuery:
    query_id: str
    split: Split
    kind: Kind
    text: str | None
    image_product_id: str | None
    relevant_ids: tuple[str, ...]


@dataclass(frozen=True)
class SearchTestsetSettings:
    valid_ratio: float
    min_relevant: int
    max_relevant_ratio: float
    n_attribute: int
    n_paraphrase: int
    n_image: int
    n_hybrid: int

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SearchTestsetSettings":
        t = config["search"]["testset"]
        return cls(
            valid_ratio=float(t["valid_ratio"]),
            min_relevant=int(t["min_relevant"]),
            max_relevant_ratio=float(t["max_relevant_ratio"]),
            n_attribute=int(t["n_attribute"]),
            n_paraphrase=int(t["n_paraphrase"]),
            n_image=int(t["n_image"]),
            n_hybrid=int(t["n_hybrid"]),
        )


def _usable(value: str) -> bool:
    return value.strip() not in _VAGUE_VALUES and not value.startswith("그 외")


def _group_text(key: GroupKey) -> str:
    l1, color, category = key
    return " ".join(v for v in (l1, color, category) if v)


def _canonical(category: str) -> str:
    """같은 상품군으로 보는 카테고리를 대표 이름으로 바꾼다 (queries.CATEGORY_EQUIVALENTS)."""
    return CATEGORY_EQUIVALENTS.get(category, category)


def product_categories(p: Product) -> set[str]:
    """정답 판정에 쓰는 상품 카테고리: l1·l2·l3와 l3의 대표 카테고리."""
    return {p.category_l1, p.category_l2, p.category_l3, _canonical(p.category_l3)}


def catalog_categories(products: Sequence[Product]) -> frozenset[str]:
    """카탈로그에 실제로 있는 카테고리 이름 (l1·l2·l3)."""
    return frozenset(c for p in products for c in (p.category_l1, p.category_l2, p.category_l3))


def attribute_groups(products: Sequence[Product]) -> dict[GroupKey, list[str]]:
    """색상×카테고리(l2·l3), l1×색상×카테고리 조합별 정답 상품 ID.

    l3가 다른 카테고리와 같은 상품군이면(CATEGORY_EQUIVALENTS) 대표 카테고리의 정답에도 넣는다.
    """
    groups: dict[GroupKey, set[str]] = defaultdict(set)
    for p in products:
        if not _usable(p.color):
            continue
        for category in {p.category_l2, p.category_l3, _canonical(p.category_l3)}:
            if not _usable(category):
                continue
            groups[(None, p.color, category)].add(p.product_id)
            if _usable(p.category_l1) and p.category_l1 != category:
                groups[(p.category_l1, p.color, category)].add(p.product_id)
    return {k: sorted(v) for k, v in groups.items()}


def natural_relevant(query: NaturalQuery, products: Sequence[Product]) -> list[str]:
    def ok(p: Product) -> bool:
        categories = product_categories(p)
        if query.colors and p.color not in query.colors:
            return False
        return all(categories & c for c in query.categories)

    return sorted(p.product_id for p in products if ok(p))


def paraphrase_text(
    key: GroupKey,
    rng: np.random.Generator,
    catalog: Collection[str] = frozenset(),
) -> str | None:
    """조합의 값을 동의어로 바꾼 검색어. 바꿀 수 있는 값이 하나도 없으면 None.

    catalog: 카탈로그의 카테고리 이름. 동의어가 다른 상품군의 카테고리 이름이면
    (예: "모자/비니"→"비니"인데 '비니'가 따로 있는 경우) 정답이 어긋나므로 쓰지 않는다.
    """
    l1, color, category = key
    parts: list[str] = []
    changed = False
    for value, table in ((l1, GROUP_SYNONYMS), (color, COLOR_SYNONYMS),
                         (category, CATEGORY_SYNONYMS)):  # fmt: skip
        if value is None:
            continue
        # 원래 값과 글자가 겹치는 동의어("카키색"→"카키")는 단어 일치로도 찾을 수 있어 뺀다
        synonyms = [
            s
            for s in table.get(value, ())
            if s not in value
            and value not in s
            and (s not in catalog or _canonical(s) == _canonical(value))
        ]
        if synonyms:
            parts.append(synonyms[int(rng.integers(len(synonyms)))])
            changed = True
        else:
            parts.append(value)
    return " ".join(parts) if changed else None


def assign_split(key: str, seed: int, valid_ratio: float) -> Split:
    """정답 조건(key)마다 고정된 split. 같은 조건의 다른 종류 검색어도 같은 split이 된다."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return "valid" if int.from_bytes(digest[:8], "big") / 2**64 < valid_ratio else "test"


def _split_key(key: GroupKey) -> str:
    # l1을 빼서 "여성복 검은색 스웨터"와 "검은색 스웨터"가 같은 split에 들어가게 한다
    return f"{key[1]}|{key[2]}"


def build_testset(
    products: Sequence[Product],
    settings: SearchTestsetSettings,
    has_image: Callable[[Product], bool],
    seed: int,
) -> list[SearchQuery]:
    max_relevant = max(settings.min_relevant, int(settings.max_relevant_ratio * len(products)))

    def eligible(n: int) -> bool:
        return settings.min_relevant <= n <= max_relevant

    rng = make_rng("search.testset", seed)
    groups = attribute_groups(products)
    keys = sorted((k for k, ids in groups.items() if eligible(len(ids))), key=_split_key)
    rows: list[tuple[Kind, str, str | None, str | None, list[str]]] = []

    for i in rng.permutation(len(keys))[: settings.n_attribute]:
        key = keys[i]
        rows.append(("attribute", _split_key(key), _group_text(key), None, groups[key]))

    catalog = catalog_categories(products)
    paraphrased = 0
    for i in rng.permutation(len(keys)):
        if paraphrased >= settings.n_paraphrase:
            break
        key = keys[i]
        text = paraphrase_text(key, rng, catalog)
        if text is not None:
            rows.append(("paraphrase", _split_key(key), text, None, groups[key]))
            paraphrased += 1

    for nq in NATURAL_QUERIES:
        relevant = natural_relevant(nq, products)
        if eligible(len(relevant)):
            rows.append(("natural", f"natural|{nq.text}", nq.text, None, relevant))
        else:
            logger.info("자연어 검색어 제외 (정답 %d개): %s", len(relevant), nq.text)

    with_image = sorted((p for p in products if has_image(p)), key=lambda p: p.product_id)
    for i in rng.permutation(len(with_image))[: settings.n_image]:
        p = with_image[i]
        rows.append(("image", f"image|{p.product_id}", None, p.product_id, [p.product_id]))

    colors_by_category: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        if key[0] is None:
            colors_by_category[key[2]].append(key[1])
    hybrids = 0
    for i in rng.permutation(len(with_image)):
        if hybrids >= settings.n_hybrid:
            break
        p = with_image[i]
        targets = [c for c in colors_by_category.get(p.category_l3, []) if c != p.color]
        if not targets:
            continue
        key = (None, targets[int(rng.integers(len(targets)))], p.category_l3)
        rows.append(("hybrid", _split_key(key), key[1], p.product_id, groups[key]))
        hybrids += 1

    counters: Counter[str] = Counter()
    queries = []
    for kind, split_key, text, image_id, relevant in rows:
        counters[kind] += 1
        queries.append(
            SearchQuery(
                query_id=f"{kind}-{counters[kind]:04d}",
                split=assign_split(split_key, seed, settings.valid_ratio),
                kind=kind,
                text=text,
                image_product_id=image_id,
                relevant_ids=tuple(relevant),
            )
        )
    return queries


def augment_query_image(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """이미지 쿼리용 변형: 75~95% 무작위 자르기, 좌우 반전(50%), 밝기 ±20%."""
    w, h = image.size
    scale = float(rng.uniform(0.75, 0.95))
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    out = image.convert("RGB").crop((x, y, x + cw, y + ch)).resize((w, h))
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    return ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.8, 1.2)))


def save_testset(queries: Sequence[SearchQuery], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "query_id": [q.query_id for q in queries],
            "split": [q.split for q in queries],
            "kind": [q.kind for q in queries],
            "text": [q.text for q in queries],
            "image_product_id": [q.image_product_id for q in queries],
            "relevant_ids": [list(q.relevant_ids) for q in queries],
        }
    )
    df.to_parquet(path, index=False)


def load_testset(path: Path) -> list[SearchQuery]:
    df = pd.read_parquet(path)
    return [
        SearchQuery(
            query_id=str(r["query_id"]),
            split=cast(Split, r["split"]),
            kind=cast(Kind, r["kind"]),
            text=None if pd.isna(r["text"]) else str(r["text"]),
            image_product_id=None if pd.isna(r["image_product_id"]) else str(r["image_product_id"]),
            relevant_ids=tuple(str(x) for x in r["relevant_ids"]),
        )
        for r in df.to_dict("records")
    ]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from src.serving.catalog import load_catalog  # 카탈로그 로더는 서빙과 같은 것을 쓴다

    config = get_config()
    products = load_catalog(config).all()
    image_root = get_path("data_dir", config)
    queries = build_testset(
        products,
        SearchTestsetSettings.from_config(config),
        has_image=lambda p: product_image_file(image_root, p.image_path).is_file(),
        seed=int(config["seed"]),
    )
    out = get_path("search_testset", config)
    save_testset(queries, out)
    counts = Counter((q.kind, q.split) for q in queries)
    for kind in KINDS:
        logger.info(
            "%-10s valid %4d  test %4d", kind, counts[(kind, "valid")], counts[(kind, "test")]
        )
    if not any(q.kind == "image" for q in queries):
        logger.warning("이미지 파일이 있는 상품이 없어 image·hybrid 검색어를 만들지 않았다.")
    logger.info("검색 테스트셋 저장: %s (%d개)", out, len(queries))


if __name__ == "__main__":
    main()

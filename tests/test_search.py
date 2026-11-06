"""B 검색 모듈 테스트. 실제 CLIP 모델 대신 결정적인 가짜 임베더를 쓴다."""

import hashlib
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from PIL import Image

from src.common.config import get_config
from src.contracts.schemas import Product
from src.search.bm25 import Bm25SearchEngine
from src.search.build import build_product_vectors
from src.search.embedding import l2_normalize
from src.search.engine import ClipSearchEngine
from src.search.index import VectorIndex, build_index

DIM = 32


def _vec(key: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


class FakeEmbedder:
    """텍스트는 단어 벡터의 합, 이미지는 픽셀 색으로 정해지는 벡터."""

    dim = DIM

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return l2_normalize(np.stack([sum(_vec(w) for w in t.split()) for t in texts]))

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return l2_normalize(
            np.stack([_vec(str(im.convert("RGB").getpixel((0, 0)))) for im in images])
        )


def _product(i: int, name: str, color: str, l2: str, desc: str = "") -> Product:
    return Product(
        product_id=f"P{i}",
        name_ko=name,
        name_en=name,
        desc_ko=desc or f"{color} {name}",
        category_l1="상의",
        category_l2=l2,
        category_l3=l2,
        color=color,
        price=10000 * i,
        image_path=f"images/P{i}.png",
        registered_at=datetime(2026, 11, 1, tzinfo=ZoneInfo("Asia/Seoul")),
    )


PRODUCTS = [
    _product(1, "라운드넥 니트", "검정", "니트", "부드러운 울 소재의 검정 니트입니다."),
    _product(2, "옥스포드 셔츠", "흰색", "셔츠", "깔끔한 흰색 셔츠입니다."),
    _product(3, "롱 코트", "베이지", "코트", "따뜻한 베이지 롱 코트입니다."),
    _product(4, "브이넥 니트", "회색", "니트", "회색 브이넥 니트입니다."),
]
COLORS = {"P1": (0, 0, 0), "P2": (255, 255, 255), "P3": (200, 180, 140), "P4": (128, 128, 128)}


@pytest.fixture
def config() -> dict[str, Any]:
    cfg = get_config()
    cfg["search"] |= {"ivf_nlist": 4, "pq_m": 4, "hnsw_m": 8, "nprobe": 4}
    return cfg


@pytest.fixture
def image_root(tmp_path: Path) -> Path:
    (tmp_path / "images").mkdir()
    for pid, rgb in COLORS.items():
        if pid != "P4":  # P4는 이미지 없음 → 텍스트 벡터만
            Image.new("RGB", (8, 8), rgb).save(tmp_path / "images" / f"{pid}.png")
    return tmp_path


@pytest.fixture
def engine(config: dict[str, Any], image_root: Path) -> ClipSearchEngine:
    embedder = FakeEmbedder()
    vectors, n_images = build_product_vectors(PRODUCTS, embedder, image_root, 0.5, batch_size=2)
    assert n_images == 3
    index = build_index(vectors, [p.product_id for p in PRODUCTS], config, {"clip_model": "fake"})
    return ClipSearchEngine(embedder, index, hybrid_text_weight=0.5)


def test_product_vectors_are_normalized(image_root: Path) -> None:
    vectors, _ = build_product_vectors(PRODUCTS, FakeEmbedder(), image_root, 0.5, batch_size=2)
    assert vectors.shape == (len(PRODUCTS), DIM)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


def test_text_search(engine: ClipSearchEngine) -> None:
    hits = engine.search("검정 라운드넥 니트", None, k=3)
    assert len(hits) == 3
    assert hits[0].product_id == "P1"
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_image_search_finds_same_image(engine: ClipSearchEngine) -> None:
    hits = engine.search(None, Image.new("RGB", (8, 8), COLORS["P3"]), k=2)
    assert hits[0].product_id == "P3"


def test_hybrid_search(engine: ClipSearchEngine) -> None:
    image = Image.new("RGB", (8, 8), COLORS["P2"])
    hits = engine.search("흰색 옥스포드 셔츠", image, k=4)
    assert hits[0].product_id == "P2"
    query = engine.encode_query("흰색 옥스포드 셔츠", image)
    assert query.shape == (1, DIM)
    np.testing.assert_allclose(np.linalg.norm(query), 1.0, rtol=1e-5)


def test_search_input_rules(engine: ClipSearchEngine) -> None:
    with pytest.raises(ValueError):
        engine.search(None, None, k=5)
    assert engine.search("니트", None, k=0) == []
    assert len(engine.search("니트", None, k=100)) == len(PRODUCTS)


@pytest.mark.parametrize(("index_type", "n", "expected"), [
    ("ivf_pq", 50, "flat"),     # 학습 벡터 부족 → flat
    ("ivf_pq", 400, "ivf_pq"),
    ("hnsw", 50, "hnsw"),
])  # fmt: skip
def test_build_index_types(
    config: dict[str, Any], tmp_path: Path, index_type: str, n: int, expected: str
) -> None:
    config["search"]["index_type"] = index_type
    vectors = l2_normalize(np.stack([_vec(f"v{i}") for i in range(n)]))
    ids = [f"P{i}" for i in range(n)]
    index = build_index(vectors, ids, config, {"clip_model": "fake"})
    assert index.meta["index"] == expected
    assert index.search(vectors[:1], 5)[0][0][0] == "P0"

    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path, config)
    assert loaded.product_ids == ids
    assert loaded.meta == index.meta
    assert loaded.search(vectors[:1], 5) == index.search(vectors[:1], 5)


def test_build_index_rejects_unknown_type(config: dict[str, Any]) -> None:
    config["search"]["index_type"] = "lsh"
    with pytest.raises(ValueError):
        build_index(np.zeros((2, DIM), np.float32), ["P1", "P2"], config, {})


def test_bm25_korean_query() -> None:
    engine = Bm25SearchEngine(PRODUCTS)
    hits = engine.search("검정색 니트를 찾아요", None, k=10)
    assert hits[0].product_id == "P1"
    assert {h.product_id for h in hits} <= {"P1", "P4"}  # 니트·검정이 없는 상품은 점수 0이라 제외
    assert engine.search("는을가", None, k=5) == []
    with pytest.raises(ValueError):
        engine.search(None, Image.new("RGB", (8, 8)), k=5)

"""상품 임베딩과 FAISS 인덱스 빌드 (오프라인 1회 실행, decisions.md "학습·빌드 분리").

    uv run python -m src.search.build
    uv run python -m src.search.build --save-vectors   # 인덱스 비교용 원본 벡터도 저장

search.fusion.enabled면 BM25 인덱스도 같은 디렉터리의 bm25/에 저장한다 (서빙 시작 시간 단축).

paths.products의 상품을 읽어 이미지(paths.data_dir 기준 image_path)와 텍스트를 임베딩하고,
search.product_text_weight로 섞은 벡터를 paths.index_dir에 저장한다.
이미지 파일이 없는 상품은 텍스트 벡터만 쓴다.
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.common.config import get_config, get_path
from src.contracts.schemas import Product
from src.search.bm25 import BM25_DIR, Bm25SearchEngine
from src.search.embedding import ClipEmbedder, Embedder, l2_normalize
from src.search.fusion import FusionSettings
from src.search.images import product_image_file
from src.search.index import VECTORS_FILE, VectorIndex, build_index
from src.search.text import product_title

logger = logging.getLogger(__name__)


def build_product_vectors(
    products: Sequence[Product],
    embedder: Embedder,
    image_root: Path,
    text_weight: float,
    batch_size: int,
) -> tuple[np.ndarray, int]:
    """상품별 벡터 (len(products), dim)와 이미지를 찾은 상품 수를 돌려준다."""
    vectors = embedder.encode_texts([product_title(p) for p in products])
    files = [product_image_file(image_root, p.image_path) for p in products]
    with_image = [i for i, f in enumerate(files) if f.is_file()]
    for start in range(0, len(with_image), batch_size):
        rows = with_image[start : start + batch_size]
        images = []
        for i in rows:
            with Image.open(files[i]) as im:
                images.append(im.convert("RGB"))
        image_vecs = embedder.encode_images(images)
        vectors[rows] = l2_normalize(text_weight * vectors[rows] + (1 - text_weight) * image_vecs)
        logger.info(
            "이미지 임베딩 %d / %d", min(start + batch_size, len(with_image)), len(with_image)
        )
    return vectors, len(with_image)


def build(
    config: dict[str, Any], output_dir: Path | None = None, save_vectors: bool = False
) -> VectorIndex:
    from src.serving.catalog import load_catalog  # 카탈로그 로더는 서빙과 같은 것을 쓴다

    products = load_catalog(config).all()
    search = config["search"]
    vectors, n_images = build_product_vectors(
        products,
        ClipEmbedder.from_config(config, cpu_precision="float32"),  # 상품 벡터는 float32로 고정
        image_root=get_path("data_dir", config),
        text_weight=float(search["product_text_weight"]),
        batch_size=int(search["image_batch_size"]),
    )
    if n_images < len(products):
        logger.warning("이미지가 없는 상품 %d개는 텍스트 벡터만 쓴다.", len(products) - n_images)
    meta = {
        "clip_model": str(search["clip_model"]),
        "dim": int(vectors.shape[1]),
        "n_products": len(products),
        "n_with_image": n_images,
        "product_text_weight": float(search["product_text_weight"]),
    }
    index = build_index(vectors, [p.product_id for p in products], config, meta)
    out = output_dir or get_path("index_dir", config)
    index.save(out)
    logger.info("검색 인덱스 저장: %s", out)
    if FusionSettings.from_config(config).enabled:
        Bm25SearchEngine(products).save(out / BM25_DIR)
        logger.info("BM25 인덱스 저장: %s", out / BM25_DIR)
    if save_vectors:
        # 인덱스 종류를 바꿔 비교할 때 상품을 다시 임베딩하지 않도록 원본 벡터를 남긴다
        np.save(out / VECTORS_FILE, vectors)
        logger.info("상품 벡터 저장: %s", out / VECTORS_FILE)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--save-vectors",
        action="store_true",
        help="인덱스 비교(src.search.compare_index)용 상품 벡터도 저장",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    build(get_config(), args.output_dir, save_vectors=args.save_vectors)


if __name__ == "__main__":
    main()

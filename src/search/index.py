"""FAISS 벡터 인덱스. 내적(정규화 벡터라 코사인 유사도) 기준으로 상품 ID를 찾는다."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)

INDEX_FILE = "products.faiss"
IDS_FILE = "product_ids.json"
META_FILE = "meta.json"
VECTORS_FILE = "vectors.npy"  # build --save-vectors: 인덱스 비교용 상품 벡터 (product_ids 순서)
_IVF_MIN_POINTS_PER_LIST = 39  # FAISS k-means가 경고 없이 학습하는 최소 배수


@dataclass
class VectorIndex:
    index: faiss.Index
    product_ids: list[str]
    meta: dict[str, Any]

    def search(self, queries: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        """쿼리 행마다 (product_id, score) 목록을 점수 내림차순으로 돌려준다."""
        k = min(k, len(self.product_ids))
        scores, idx = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return [
            [(self.product_ids[i], float(s)) for i, s in zip(row_i, row_s, strict=True) if i >= 0]
            for row_i, row_s in zip(idx, scores, strict=True)
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        (directory / IDS_FILE).write_text(json.dumps(self.product_ids), encoding="utf-8")
        (directory / META_FILE).write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, config: dict[str, Any]) -> "VectorIndex":
        index = faiss.read_index(str(directory / INDEX_FILE))
        product_ids = json.loads((directory / IDS_FILE).read_text(encoding="utf-8"))
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if index.ntotal != len(product_ids):
            raise ValueError(f"인덱스 벡터 수({index.ntotal})와 상품 ID 수가 다르다: {directory}")
        _apply_search_params(index, config)
        return cls(index=index, product_ids=product_ids, meta=meta)


def build_index(
    vectors: np.ndarray, product_ids: list[str], config: dict[str, Any], meta: dict[str, Any]
) -> VectorIndex:
    """config의 search.index_type(ivf_pq | hnsw | flat)으로 인덱스를 만든다.

    ivf_pq는 학습할 벡터가 ivf_nlist × 39개보다 적으면 정확 검색(flat)으로 대신한다.
    flat은 근사 없는 정확 검색으로, 인덱스 비교(compare_index.py)의 기준선이다.
    서빙 설정은 명세대로 ivf_pq 또는 hnsw를 쓴다.
    """
    if len(vectors) != len(product_ids):
        raise ValueError("벡터 수와 상품 ID 수가 다르다.")
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    search = config["search"]
    index_type = str(search["index_type"])
    dim = x.shape[1]

    index: faiss.Index
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, int(search["hnsw_m"]), faiss.METRIC_INNER_PRODUCT)
    elif index_type == "ivf_pq":
        nlist = int(search["ivf_nlist"])
        if len(x) < nlist * _IVF_MIN_POINTS_PER_LIST:
            logger.warning("벡터 %d개는 IVF-PQ 학습에 부족해 flat 인덱스를 쓴다.", len(x))
            index_type = "flat"
            index = faiss.IndexFlatIP(dim)
        else:
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFPQ(
                quantizer, dim, nlist, int(search["pq_m"]), 8, faiss.METRIC_INNER_PRODUCT
            )
            index.train(x)
    else:
        raise ValueError(f"지원하지 않는 search.index_type: {index_type}")

    index.add(x)
    _apply_search_params(index, config)
    logger.info("FAISS 인덱스 생성: %s, 벡터 %d개, dim %d", index_type, len(x), dim)
    return VectorIndex(
        index=index, product_ids=list(product_ids), meta=meta | {"index": index_type}
    )


def _apply_search_params(index: faiss.Index, config: dict[str, Any]) -> None:
    search = config["search"]
    if isinstance(index, faiss.IndexIVF):
        index.nprobe = int(search["nprobe"])
    elif isinstance(index, faiss.IndexHNSW):
        index.hnsw.efSearch = int(search["hnsw_ef_search"])

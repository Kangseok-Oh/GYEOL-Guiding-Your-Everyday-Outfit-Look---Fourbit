"""FAISS indexes for Two-Tower v2 item embeddings (명세: FAISS IVF+PQ 또는 HNSW).

hnsw  primary serving index: IndexHNSWFlat, inner product, M / efConstruction /
      efSearch from configs two_tower.faiss. Vectors are added single-threaded so the
      graph is reproducible for a given input order (product_id order).
flat  IndexFlatIP: exact inner product, used as the evaluation oracle and in tests.
Row i of every index is item_ids[i]; FAISS row ids map back to product IDs through the
artifact's item order. No torch import (macOS OpenMP conflict with torch).
"""

from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from src.recommendation.candidate.settings import FaissSettings, IndexType

F32 = NDArray[np.float32]


def build_index(vectors: F32, kind: IndexType, settings: FaissSettings) -> faiss.Index:
    if vectors.ndim != 2 or vectors.dtype != np.float32 or not vectors.flags.c_contiguous:
        raise ValueError("FAISS vectors must be a C-contiguous float32 [N, d] array.")
    if not np.isfinite(vectors).all():
        raise ValueError("FAISS vectors must be finite.")
    dim = vectors.shape[1]
    if kind == "flat":
        flat = faiss.IndexFlatIP(dim)
        flat.add(vectors)
        return flat
    hnsw = faiss.IndexHNSWFlat(dim, settings.hnsw_m, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = settings.hnsw_ef_construction
    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)  # deterministic graph construction
    try:
        hnsw.add(vectors)
    finally:
        faiss.omp_set_num_threads(threads)
    hnsw.hnsw.efSearch = settings.hnsw_ef_search
    return hnsw


def configure(index: faiss.Index, settings: FaissSettings) -> None:
    """Apply search-time parameters after loading (efSearch for HNSW)."""
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = settings.hnsw_ef_search


def search(index: faiss.Index, query: F32, k: int) -> tuple[NDArray[np.int64], F32]:
    """Top-k rows for one [1, d] query; FAISS padding (-1) removed."""
    if query.shape != (1, index.d) or query.dtype != np.float32:
        raise ValueError("Query must be float32 [1, d].")
    scores, rows = index.search(np.ascontiguousarray(query), k)
    keep = rows[0] >= 0
    return rows[0][keep].astype(np.int64), scores[0][keep].astype(np.float32)


def write_index(index: faiss.Index, path: Path) -> None:
    faiss.write_index(index, str(path))


def read_index(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))


def index_kind(index: faiss.Index) -> IndexType:
    if isinstance(index, faiss.IndexHNSWFlat):
        return "hnsw"
    if isinstance(index, faiss.IndexFlatIP):
        return "flat"
    raise ValueError(f"Unsupported FAISS index type: {type(index).__name__}")

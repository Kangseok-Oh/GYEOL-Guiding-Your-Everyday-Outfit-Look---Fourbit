"""검색 인덱스 종류 비교: 정확 검색(flat) 대비 IVF-PQ·HNSW의 정확도·속도 (valid 전용).

    uv run --env-file .env python -m src.search.build --save-vectors   # 1회: 상품 벡터 저장
    uv run --env-file .env python -m src.search.compare_index --out data/eval/index_compare.json

- 상품 벡터는 build가 저장한 `vectors.npy`를 다시 쓴다. 인덱스 종류만 바꿔 같은 벡터로 만든다.
- 정확도: 검색 테스트셋 valid split의 MRR·NDCG@10 (src/evaluation/metrics.py)과,
  근사 손실을 직접 보는 overlap@k (정확 검색 top-k와 겹치는 비율).
- 속도: 쿼리 벡터 검색 시간 p95 (쿼리 인코딩 제외, warm-up 10회 제외).
- 인덱스 종류를 고르는 것도 튜닝이라 valid만 쓴다 (AGENTS.md 8장).
"""

import argparse
import copy
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.common.config import get_config, get_path
from src.common.latency import summarize_ms
from src.search.evaluate import MetricFn, QueryVectors, run_vectors, score, set_search_params
from src.search.index import IDS_FILE, VECTORS_FILE, build_index

logger = logging.getLogger(__name__)

_WARMUP = 10


@dataclass(frozen=True)
class IndexVariant:
    """비교할 인덱스 설정 하나. search 설정을 덮어쓰고, 검색 파라미터를 고정한다."""

    name: str
    index_type: str
    search_overrides: dict[str, Any] = field(default_factory=dict)
    nprobe: int | None = None
    ef_search: int | None = None


def default_variants(config: dict[str, Any], dim: int) -> list[IndexVariant]:
    """현재 설정 + 정확도를 높이는 후보들. flat은 항상 첫 번째(기준선)다.

    PQ 서브벡터 수는 임베딩 차원의 약수여야 해서, 맞지 않는 후보는 뺀다.
    """
    s = config["search"]
    pq_m, nprobe, hnsw_m = int(s["pq_m"]), int(s["nprobe"]), int(s["hnsw_m"])
    variants = [IndexVariant("flat (정확 검색)", "flat")]
    for m in dict.fromkeys((pq_m, dim // 4)):  # 현재 값, 서브벡터당 4차원(덜 압축)
        if m <= 0 or dim % m:
            continue
        for probe in dict.fromkeys((nprobe, nprobe * 4)):
            tag = " (현재 설정)" if (m, probe) == (pq_m, nprobe) else ""
            variants.append(
                IndexVariant(f"ivf_pq m={m} nprobe={probe}{tag}", "ivf_pq", {"pq_m": m}, probe)
            )
    for ef in (int(s["hnsw_ef_search"]), 256):
        variants.append(IndexVariant(f"hnsw M={hnsw_m} ef={ef}", "hnsw", {}, ef_search=ef))
    return variants


def overlap_at_k(ranked: Sequence[Sequence[str]], exact: Sequence[Sequence[str]], k: int) -> float:
    """근사 검색 top-k가 정확 검색 top-k와 겹치는 비율의 평균 (1.0이면 근사 손실 없음)."""
    if not exact:
        return 0.0
    shares = [
        len(set(r[:k]) & set(e[:k])) / max(1, min(k, len(e)))
        for r, e in zip(ranked, exact, strict=True)
    ]
    return float(np.mean(shares))


def compare(
    vectors: np.ndarray,
    product_ids: list[str],
    queries: Sequence[QueryVectors],
    config: dict[str, Any],
    variants: Sequence[IndexVariant],
    k: int = 10,
    metrics: dict[str, MetricFn] | None = None,
) -> list[dict[str, Any]]:
    """같은 상품 벡터로 인덱스를 종류별로 만들어 valid 쿼리로 비교한다.

    variants의 첫 번째를 정확 검색 기준선으로 보고 overlap@k를 잰다.
    """
    if not variants:
        raise ValueError("비교할 인덱스가 없다.")
    weight = float(config["search"]["hybrid_text_weight"])
    relevant = [q.relevant_ids for q in queries]
    rows: list[dict[str, Any]] = []
    exact: list[list[str]] = []
    for i, v in enumerate(variants):
        cfg = copy.deepcopy(config)
        cfg["search"] |= v.search_overrides | {"index_type": v.index_type}
        start = time.perf_counter()
        index = build_index(vectors, product_ids, cfg, meta={})
        build_s = time.perf_counter() - start
        set_search_params(index, nprobe=v.nprobe, ef_search=v.ef_search)

        ranked, lat_ms, kinds = run_vectors(index, queries, weight, k)
        if i == 0:
            exact = ranked
        r = score(ranked, relevant, kinds, lat_ms, metrics=metrics, k=k)
        samples = lat_ms[_WARMUP:] if len(lat_ms) > _WARMUP else lat_ms
        row = {
            "variant": v.name,
            "index": index.meta["index"],
            "mrr": r["mrr"],
            "ndcg_at_10": r["ndcg_at_10"],
            "overlap_at_k": overlap_at_k(ranked, exact, k),
            "p95_ms": summarize_ms(samples).p95_ms,
            "build_s": build_s,
            "size_mb": faiss.serialize_index(index.index).nbytes / 1e6,
            "per_query_type": r["per_query_type"],
        }
        rows.append(row)
        logger.info(
            "%-28s MRR %.3f NDCG %.3f overlap@%d %.3f p95 %.2fms 빌드 %.1fs %.0fMB",
            v.name,
            row["mrr"],
            row["ndcg_at_10"],
            k,
            row["overlap_at_k"],
            row["p95_ms"],
            build_s,
            row["size_mb"],
        )
    return rows


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="검색 인덱스 종류 비교 (valid)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None, help="결과 JSON 저장 경로")
    args = parser.parse_args()

    config = get_config()
    index_dir = get_path("index_dir", config)
    if not (index_dir / VECTORS_FILE).is_file():
        raise SystemExit(
            f"상품 벡터가 없다: {index_dir / VECTORS_FILE} — "
            "먼저 python -m src.search.build --save-vectors"
        )
    vectors = np.load(index_dir / VECTORS_FILE)
    product_ids = json.loads((index_dir / IDS_FILE).read_text(encoding="utf-8"))

    from src.search.embedding import ClipEmbedder
    from src.search.evaluate import encode_queries, query_inputs
    from src.search.testset import load_testset
    from src.serving.catalog import load_catalog

    queries = [q for q in load_testset(get_path("search_testset", config)) if q.split == "valid"]
    if not queries:
        raise SystemExit("valid split 쿼리가 없다. 먼저 python -m src.search.testset")
    products_by_id = {p.product_id: p for p in load_catalog(config).all()}
    inputs = query_inputs(queries, products_by_id, get_path("data_dir", config))
    query_vectors = encode_queries(inputs, ClipEmbedder.from_config(config))

    variants = default_variants(config, int(vectors.shape[1]))
    rows = compare(vectors, product_ids, query_vectors, config, variants, args.k)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("비교 결과 저장: %s", args.out)


if __name__ == "__main__":
    main()

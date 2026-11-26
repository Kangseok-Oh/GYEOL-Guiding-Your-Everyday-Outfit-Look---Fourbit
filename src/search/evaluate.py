"""검색 테스트셋 평가·튜닝 (decisions.md "검색 테스트셋", AGENTS.md 8장).

    uv run python -m src.search.evaluate --split test           # 최종 지표 + --out JSON
    uv run python -m src.search.evaluate --tune                  # valid로 nprobe·가중치 스윕
    uv run python -m src.search.evaluate --split test --bm25     # BM25 베이스라인과 비교

- 튜닝(--tune)은 valid split만 쓴다. test는 최종 보고 전용이다.
- 최종 평가의 `p95_ms`는 서빙과 같은 검색 엔진의 `search()` 한 건 전체 시간이다 (쿼리 인코딩 +
  벡터 검색 + BM25 + 결합). 대시보드가 이 값을 응답 시간 목표와 비교한다. 벡터 검색만 잰 시간은
  `vector_p95_ms`에 따로 남긴다. 스윕(--tune)의 `p95_ms`는 벡터 검색 시간이다.
- 최종 평가는 서빙과 같은 규칙을 따른다: 텍스트 전용 쿼리는 BM25와 결합하고(search.fusion),
  사진 + 문구 쿼리는 문구에서 속성 변경을 읽으면 수정형 검색으로 찾는다(search.composed).
- 쿼리 임베딩은 한 번만 계산해 두고 스윕에서는 인덱스 파라미터(nprobe·efSearch)와
  하이브리드 가중치만 바꾼다. product_text_weight는 상품 벡터를 바꾸므로
  인덱스를 다시 빌드해야 해서 이 스크립트 범위 밖이다.
- 지표는 src/evaluation/metrics.py(A)를 쓴다. A 구현이 오기 전엔 --metrics가
  필요한 부분이 ImportError로 멈춘다.
"""

import argparse
import itertools
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from src.common.config import get_config, get_path
from src.common.latency import LatencyReport, measure_latency, summarize_ms
from src.common.seed import make_rng
from src.contracts.schemas import Product
from src.contracts.search import SearchEngine
from src.search.composed import ComposedSearchEngine, ComposedSearcher, ComposedSettings
from src.search.embedding import Embedder, l2_normalize
from src.search.fusion import FusionSearchEngine, FusionSettings, rrf_fuse
from src.search.images import product_image_file
from src.search.index import VectorIndex
from src.search.testset import SearchQuery, augment_query_image, load_testset

if TYPE_CHECKING:
    from src.search.bm25 import Bm25SearchEngine

logger = logging.getLogger(__name__)

MetricFn = Callable[[Sequence[Sequence[str]], Sequence[Any], int], float]


@dataclass(frozen=True)
class QueryInput:
    """평가 1건. text·image 중 하나 이상이 있다 (SearchQuery와 같다)."""

    kind: str
    text: str | None
    image: Image.Image | None
    relevant_ids: tuple[str, ...]


@dataclass(frozen=True)
class QueryVectors:
    """쿼리 임베딩 결과. 스윕에서 재사용한다."""

    kind: str
    text_vec: np.ndarray | None  # (1, dim)
    image_vec: np.ndarray | None  # (1, dim)
    relevant_ids: tuple[str, ...]


def _metric_fns() -> dict[str, MetricFn]:
    """src/evaluation/metrics.py를 지연 로드한다 (A 구현이 머지되어야 import된다)."""
    import importlib

    metrics = importlib.import_module("src.evaluation.metrics")
    return {"mrr": metrics.mrr, "ndcg_at_10": metrics.ndcg_at_k}


def query_inputs(
    queries: Sequence[SearchQuery],
    products_by_id: Mapping[str, Product],
    image_root: Path,
) -> list[QueryInput]:
    """테스트셋 행을 엔진 입력으로 바꾼다. 이미지 쿼리는 query_id별 시드로 변형해 재현한다."""
    out: list[QueryInput] = []
    for q in queries:
        image = None
        if q.image_product_id is not None:
            product = products_by_id[q.image_product_id]
            raw = Image.open(product_image_file(image_root, product.image_path)).convert("RGB")
            image = augment_query_image(raw, make_rng(f"search-eval:{q.query_id}"))
        out.append(QueryInput(kind=q.kind, text=q.text, image=image, relevant_ids=q.relevant_ids))
    return out


def encode_queries(queries: Sequence[QueryInput], embedder: Embedder) -> list[QueryVectors]:
    """텍스트·이미지 쿼리 벡터를 배치로 한 번씩 계산한다."""
    text_idx = [i for i, q in enumerate(queries) if q.text is not None]
    image_idx = [i for i, q in enumerate(queries) if q.image is not None]
    texts = [queries[i].text for i in text_idx]
    images = [queries[i].image for i in image_idx]
    text_vecs = embedder.encode_texts(texts) if texts else None  # type: ignore[arg-type]
    image_vecs = embedder.encode_images(images) if images else None  # type: ignore[arg-type]
    tv = (
        {idx: text_vecs[j : j + 1] for j, idx in enumerate(text_idx)}
        if text_vecs is not None
        else {}
    )
    iv = (
        {idx: image_vecs[j : j + 1] for j, idx in enumerate(image_idx)}
        if image_vecs is not None
        else {}
    )
    return [
        QueryVectors(
            kind=q.kind,
            text_vec=tv.get(i),
            image_vec=iv.get(i),
            relevant_ids=q.relevant_ids,
        )
        for i, q in enumerate(queries)
    ]


def mix_query_vector(qv: QueryVectors, hybrid_text_weight: float) -> np.ndarray:
    """ClipSearchEngine.encode_query와 같은 규칙으로 쿼리 벡터를 섞는다."""
    if qv.text_vec is None:
        if qv.image_vec is None:
            raise ValueError("쿼리 벡터가 비어 있다.")
        return qv.image_vec
    if qv.image_vec is None:
        return qv.text_vec
    return l2_normalize(
        hybrid_text_weight * qv.text_vec + (1.0 - hybrid_text_weight) * qv.image_vec
    )


def set_search_params(
    index: VectorIndex, *, nprobe: int | None = None, ef_search: int | None = None
) -> None:
    """런타임 검색 파라미터를 덮어쓴다 (src/search/index.py _apply_search_params와 같은 조건)."""
    raw = index.index
    if nprobe is not None and hasattr(raw, "nprobe"):
        raw.nprobe = nprobe
    if ef_search is not None and hasattr(raw, "hnsw"):
        raw.hnsw.efSearch = ef_search


def run_vectors(
    index: VectorIndex, vectors: Sequence[QueryVectors], hybrid_text_weight: float, k: int
) -> tuple[list[list[str]], list[float], list[str]]:
    """쿼리마다 인덱스를 검색한다. (ranked_ids, 걸린 ms 목록, kind 목록)을 돌려준다."""
    ranked: list[list[str]] = []
    lat_ms: list[float] = []
    kinds: list[str] = []
    for qv in vectors:
        query = mix_query_vector(qv, hybrid_text_weight)
        start = time.perf_counter()
        hits = index.search(query, k)[0]
        lat_ms.append((time.perf_counter() - start) * 1000.0)
        ranked.append([pid for pid, _ in hits])
        kinds.append(qv.kind)
    return ranked, lat_ms, kinds


def measure_search_latency(
    engine: SearchEngine,
    queries: Sequence[QueryInput],
    k: int,
    warmup_calls: int,
    measured_calls: int,
) -> LatencyReport:
    """검색 엔진 `search()` 한 건 전체 시간을 잰다 (쿼리 인코딩 + 벡터 검색 + BM25 + 결합).

    쿼리 종류가 한쪽으로 몰리지 않게 고정 시드로 섞은 순서로 돌려 쓴다. warm-up 호출은
    측정에서 뺀다 (src/common/latency.py, AGENTS.md 8장).
    """
    if not queries:
        raise ValueError("응답 시간을 잴 쿼리가 없다.")
    order = make_rng("search-eval-latency").permutation(len(queries))
    cycle = itertools.cycle(queries[int(i)] for i in order)

    def call() -> None:
        q = next(cycle)
        engine.search(q.text, q.image, k)

    return measure_latency(call, warmup_calls, measured_calls)


def score(
    ranked: Sequence[Sequence[str]],
    relevant: Sequence[tuple[str, ...]],
    kinds: Sequence[str],
    lat_ms: Sequence[float],
    *,
    metrics: dict[str, MetricFn] | None = None,
    k: int = 10,
) -> dict[str, Any]:
    """전체·종류별 지표와 지연 요약을 돌려준다 (dashboard/data.py의 search_eval.json 형식)."""
    fns = metrics or _metric_fns()
    rel = [set(r) for r in relevant]
    per_kind: dict[str, dict[str, float]] = {}
    for kind in sorted(set(kinds)):
        idx = [i for i, kd in enumerate(kinds) if kd == kind]
        per_kind[kind] = {
            "mrr": float(fns["mrr"]([ranked[i] for i in idx], [rel[i] for i in idx], k)),
            "ndcg_at_10": float(
                fns["ndcg_at_10"]([ranked[i] for i in idx], [rel[i] for i in idx], k)
            ),
        }
    return {
        "mrr": float(fns["mrr"](ranked, rel, k)),
        "ndcg_at_10": float(fns["ndcg_at_10"](ranked, rel, k)),
        "p95_ms": summarize_ms(lat_ms).p95_ms if lat_ms else 0.0,
        "per_query_type": per_kind,
    }


def sweep(
    index: VectorIndex,
    vectors: Sequence[QueryVectors],
    nprobes: Sequence[int | None],
    ef_searches: Sequence[int | None],
    hybrid_weights: Sequence[float],
    k: int,
    metrics: dict[str, MetricFn] | None = None,
) -> list[dict[str, Any]]:
    """valid 쿼리로 인덱스 파라미터×하이브리드 가중치 조합을 평가한다."""
    metrics = metrics or _metric_fns()
    relevant = [qv.relevant_ids for qv in vectors]
    rows: list[dict[str, Any]] = []
    for nprobe in nprobes or [None]:
        for ef in ef_searches or [None]:
            set_search_params(index, nprobe=nprobe, ef_search=ef)
            for w in hybrid_weights:
                ranked, lat_ms, kinds = run_vectors(index, vectors, w, k)
                r = score(ranked, relevant, kinds, lat_ms, metrics=metrics, k=k)
                rows.append({"nprobe": nprobe, "ef_search": ef, "hybrid_text_weight": w, **r})
                logger.info(
                    "nprobe=%s ef=%s w=%.2f → MRR %.3f NDCG %.3f p95 %.1fms",
                    nprobe,
                    ef,
                    w,
                    r["mrr"],
                    r["ndcg_at_10"],
                    r["p95_ms"],
                )
    return rows


def _load_bm25(index_dir: Path, products: Sequence[Product]) -> "Bm25SearchEngine":
    """빌드가 저장한 BM25 인덱스를 쓰고, 없으면 카탈로그로 새로 만든다."""
    from src.search.bm25 import BM25_DIR, Bm25SearchEngine

    if (index_dir / BM25_DIR).is_dir():
        return Bm25SearchEngine.load(index_dir / BM25_DIR)
    return Bm25SearchEngine(products)


def _parse_ints(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def _parse_floats(value: str) -> list[float]:
    return [float(x) for x in value.split(",") if x.strip()]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="검색 테스트셋 평가·튜닝")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--tune", action="store_true", help="valid로 파라미터 스윕")
    parser.add_argument("--nprobe", type=_parse_ints, default=None, help="예: 4,8,16,32")
    parser.add_argument("--ef-search", type=_parse_ints, default=None, help="예: 32,64,128")
    parser.add_argument("--hybrid-weight", type=_parse_floats, default=None, help="예: 0.3,0.5,0.7")
    parser.add_argument("--bm25", action="store_true", help="BM25 베이스라인도 평가")
    parser.add_argument("--out", type=Path, default=None, help="결과 JSON 저장 경로")
    args = parser.parse_args()

    if args.tune and args.split != "valid":
        parser.error("--tune은 valid로만 돌린다 (AGENTS.md 8장). --split valid를 함께 준다.")

    config = get_config()
    queries = [q for q in load_testset(get_path("search_testset", config)) if q.split == args.split]
    if not queries:
        raise SystemExit(f"{args.split} split 쿼리가 없다: {get_path('search_testset', config)}")

    from src.serving.catalog import load_catalog

    products = load_catalog(config).all()
    products_by_id = {p.product_id: p for p in products}
    inputs = query_inputs(queries, products_by_id, get_path("data_dir", config))
    relevant = [q.relevant_ids for q in inputs]
    kinds = [q.kind for q in inputs]

    if args.bm25:
        from src.search.bm25 import Bm25SearchEngine

        bm25 = Bm25SearchEngine(products)
        text_idx = [i for i, q in enumerate(inputs) if q.text is not None]
        ranked = [
            [h.product_id for h in bm25.search(inputs[i].text, None, args.k)] for i in text_idx
        ]
        report = score(
            ranked,
            [relevant[i] for i in text_idx],
            [kinds[i] for i in text_idx],
            [],
            k=args.k,
        )
        logger.info(
            "BM25 (텍스트 쿼리 %d개): MRR %.3f NDCG %.3f",
            len(ranked),
            report["mrr"],
            report["ndcg_at_10"],
        )

    from src.search.embedding import ClipEmbedder
    from src.search.engine import ClipSearchEngine
    from src.search.index import INDEX_FILE

    index_path = get_path("index_dir", config)
    if not (index_path / INDEX_FILE).is_file():
        if args.bm25:
            logger.warning("인덱스가 없어 CLIP 평가는 건너뛴다: %s", index_path)
            return
        raise SystemExit(f"인덱스가 없다: {index_path} — 먼저 python -m src.search.build")
    index = VectorIndex.load(index_path, config)
    if index.meta.get("clip_model") != config["search"]["clip_model"]:
        raise SystemExit(
            f"인덱스를 만든 모델({index.meta.get('clip_model')})과 설정이 다르다. "
            "인덱스를 다시 빌드한다: uv run python -m src.search.build"
        )
    embedder = ClipEmbedder.from_config(config)
    vectors = encode_queries(inputs, embedder)

    if args.tune:
        rows = sweep(
            index,
            vectors,
            args.nprobe or [None],
            args.ef_search or [None],
            args.hybrid_weight or [float(config["search"]["hybrid_text_weight"])],
            args.k,
        )
        best = max(rows, key=lambda r: (r["mrr"], -r["p95_ms"]))
        logger.info(
            "최적: nprobe=%s ef=%s w=%.2f → MRR %.3f NDCG %.3f p95 %.1fms",
            best["nprobe"],
            best["ef_search"],
            best["hybrid_text_weight"],
            best["mrr"],
            best["ndcg_at_10"],
            best["p95_ms"],
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    # 최종 평가: 지표는 미리 계산한 쿼리 벡터로 내고, 응답 시간은 서빙과 같은 엔진으로 따로 잰다
    w = float(config["search"]["hybrid_text_weight"])
    fusion = FusionSettings.from_config(config)
    n = max(fusion.candidates, args.k) if fusion.enabled else args.k
    vec_ranked, lat_ms, kinds_out = run_vectors(index, vectors, w, n)
    ranked = [r[: args.k] for r in vec_ranked]
    samples = lat_ms[10:] if len(lat_ms) > 10 else lat_ms
    engine: SearchEngine = ClipSearchEngine(embedder, index, w)
    if fusion.enabled:
        # 서빙과 같은 규칙: 텍스트 전용 쿼리만 BM25와 결합 (src/search/fusion.py)
        clip_only = score(ranked, relevant, kinds_out, [], k=args.k)
        logger.info("[%s] CLIP 단독 MRR %.3f NDCG %.3f", args.split,
                    clip_only["mrr"], clip_only["ndcg_at_10"])  # fmt: skip
        bm25 = _load_bm25(index_path, products)
        for i, q in enumerate(inputs):
            if q.text is not None and q.image is None:
                text_ids = [h.product_id for h in bm25.search(q.text, None, n)]
                hits = rrf_fuse(vec_ranked[i], text_ids, fusion.bm25_weight, fusion.rrf_k, args.k)
                ranked[i] = [h.product_id for h in hits]
        engine = FusionSearchEngine(engine, bm25, fusion)
    composed = ComposedSettings.from_config(config)
    if composed.enabled:
        # 서빙과 같은 규칙: 사진 + 문구에서 속성 변경을 읽으면 수정형 검색 (src/search/composed.py)
        import pandas as pd

        searcher = ComposedSearcher.from_products(
            index, pd.DataFrame([p.model_dump() for p in products]), composed
        )
        n_composed = 0
        for i, q in enumerate(inputs):
            image_vec = vectors[i].image_vec
            if q.text is None or image_vec is None:
                continue
            parsed = searcher.parse(q.text)
            if parsed:
                hits = searcher.search(image_vec, parsed, args.k)
                ranked[i] = [h.product_id for h in hits]
                n_composed += 1
        logger.info("[%s] 수정형 검색으로 처리한 쿼리 %d개", args.split, n_composed)
        clip_engine = ClipSearchEngine(embedder, index, w)
        engine = ComposedSearchEngine(
            engine, lambda image: clip_engine.encode_query(None, image), searcher
        )
    lat_cfg = config["latency"]
    latency = measure_search_latency(
        engine, inputs, args.k, int(lat_cfg["warmup_calls"]), int(lat_cfg["measured_calls"])
    )
    report = score(ranked, relevant, kinds_out, lat_ms, k=args.k)
    # 검색 종류마다 걸리는 시간이 크게 달라 (이미지 인코딩) 종류별 p95도 따로 남긴다
    for kind, kind_report in report["per_query_type"].items():
        kind_inputs = [q for q in inputs if q.kind == kind]
        kind_latency = measure_search_latency(
            engine,
            kind_inputs,
            args.k,
            int(lat_cfg["warmup_calls"]),
            int(lat_cfg["measured_calls"]),
        )
        kind_report["p95_ms"] = kind_latency.p95_ms
    report["p95_ms"] = latency.p95_ms
    report["p50_ms"] = latency.p50_ms
    report["vector_p95_ms"] = summarize_ms(samples).p95_ms
    report["fusion"] = fusion.enabled
    report["composed"] = composed.enabled
    logger.info(
        "[%s] MRR %.3f NDCG %.3f (%s, 검색 p95 %.1fms / p50 %.1fms, 벡터 검색만 p95 %.1fms)",
        args.split,
        report["mrr"],
        report["ndcg_at_10"],
        "BM25+CLIP 결합" if fusion.enabled else "CLIP",
        report["p95_ms"],
        report["p50_ms"],
        report["vector_p95_ms"],
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""수정형 검색 평가 (벤치마크: composed_testset.py).

    uv run --env-file .env python -m src.search.composed_eval --split valid
    uv run --env-file .env python -m src.search.composed_eval --split valid --grid   # 튜닝
    uv run --env-file .env python -m src.search.composed_eval --split test           # 최종 1회

비교 방법 (같은 질의, 같은 정답 점수):
- image_only: 사진만
- text_only: 문구만 (BM25+CLIP 결합 검색)
- hybrid: 현재 하이브리드 (텍스트·사진 벡터 가중합)
- composed: 수정형 검색 (src/search/composed.py)

문구는 정형 문구(text)와 바꿔 말한 문구(paraphrase)로 각각 잰다.
참조 사진은 상품 사진을 다시 읽지 않고 인덱스 벡터에서 복원한다. 상품 벡터는
normalize(텍스트 + 이미지)라서 이미지 벡터 = 2(m·t)m − t다 (m: 상품 벡터, t: 텍스트 벡터).
지표는 src/evaluation/metrics.py만 쓴다 (AGENTS.md 8장).
결과: data/eval/composed_eval_<split>.json
"""

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_config, get_path
from src.evaluation.metrics import graded_ndcg_at_k, hit_rate_at_k, recall_at_k
from src.search.composed import (
    ComposedSearchEngine,
    ComposedSearcher,
    ComposedSettings,
    Vocabulary,
)
from src.search.composed_testset import (
    ComposedBenchmarkSettings,
    ComposedQuery,
    gain_map,
    gains,
    load_testset,
    product_attributes,
)
from src.search.embedding import l2_normalize
from src.search.engine import ClipSearchEngine, load_search_engine
from src.search.index import VECTORS_FILE
from src.search.text import product_title

logger = logging.getLogger(__name__)

K = 50
PHRASINGS = ("text", "paraphrase")


def reference_image_vectors(
    clip: ClipSearchEngine, vectors: np.ndarray, pos: dict[str, int], titles: Sequence[str],
    ref_ids: Sequence[str],
) -> np.ndarray:  # fmt: skip
    """참조 상품의 이미지 벡터를 인덱스 벡터에서 복원한다."""
    t = clip._embedder.encode_texts(list(titles))
    m = np.stack([vectors[pos[r]] for r in ref_ids]).astype(np.float32)
    dot = (m * t).sum(axis=1, keepdims=True)
    return l2_normalize(2 * dot * m - t)


def score_runs(
    runs: dict[str, list[list[str]]],
    queries: Sequence[ComposedQuery],
    all_gains: Sequence[np.ndarray],
    ids: np.ndarray,
) -> list[dict[str, Any]]:
    """방법 × 질의 종류별 지표."""
    pos = {p: i for i, p in enumerate(ids)}
    groups: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(queries):
        groups[q.kind].append(i)
        groups["all"].append(i)
    rows = []
    for name, ranked in runs.items():
        for kind, idx in groups.items():
            r = [ranked[i] for i in idx]
            exact = [set(ids[all_gains[i] >= 2]) for i in idx]
            same_design = [set(ids[all_gains[i] >= 3]) for i in idx]
            relevant_at10 = [
                np.mean([all_gains[i][pos[p]] > 0 for p in ranked[i][:10]]) if ranked[i] else 0.0
                for i in idx
            ]
            rows.append(
                {
                    "method": name,
                    "kind": kind,
                    "n": len(idx),
                    "gndcg_at_10": graded_ndcg_at_k(
                        r, [gain_map(ranked[i], all_gains[i], ids, 10, pos) for i in idx], 10
                    ),
                    "gndcg_at_50": graded_ndcg_at_k(
                        r, [gain_map(ranked[i], all_gains[i], ids, 50, pos) for i in idx], 50
                    ),
                    "hit_at_10_exact": hit_rate_at_k(r, exact, 10),
                    "recall_at_10_same_design": (
                        recall_at_k(r, same_design, 10) if any(same_design) else None
                    ),
                    "relevant_ratio_at_10": float(np.mean(relevant_at10)),
                }
            )
    return rows


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="수정형 검색 평가")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--grid", action="store_true", help="후보 수·유지 보너스 조합 비교 (valid)")
    parser.add_argument(
        "--photo-dir",
        type=Path,
        default=None,
        help="참조 상품 사진 폴더(<앞 3자리>/<상품번호>.jpg). 주면 사진이 있는 질의만, "
        "복원 벡터·실제 사진·변형 사진(자르기·반전·밝기)으로 각각 잰다",
    )
    args = parser.parse_args()
    if args.photo_dir is not None:
        run_photo_check(args.split, args.photo_dir)
        return
    if args.grid and args.split != "valid":
        raise SystemExit("튜닝(--grid)은 valid로만 한다 (AGENTS.md 8장).")

    config = get_config()
    bench = ComposedBenchmarkSettings.from_config(config)
    base = replace(ComposedSettings.from_config(config), enabled=True)
    engine = load_search_engine(config)
    clip = _find_clip(engine)
    index = clip._index
    ids = np.array(index.product_ids)
    pos = {p: i for i, p in enumerate(ids)}
    from src.serving.catalog import load_catalog

    catalog = {p.product_id: p for p in load_catalog(config).all()}
    products = pd.DataFrame([p.model_dump() for p in catalog.values()])
    attrs = product_attributes(products).loc[ids]
    vectors = np.load(get_path("index_dir", config) / VECTORS_FILE, mmap_mode="r")
    queries = [
        q for q in load_testset(get_path("composed_testset", config)) if q.split == args.split
    ]
    logger.info("%s 질의 %d개", args.split, len(queries))

    image = reference_image_vectors(
        clip, vectors, pos, [product_title(catalog[q.ref_id]) for q in queries],
        [q.ref_id for q in queries],
    )  # fmt: skip
    all_gains = [gains(q, attrs, bench) for q in queries]
    w = float(config["search"]["hybrid_text_weight"])
    vocab = Vocabulary.from_catalog(
        sorted(products["color"].unique()), sorted(products["category_l3"].unique())
    )
    settings_list = (
        [
            replace(base, candidates=n, keep_bonus=b)
            for n in (300, 1000)
            for b in (0.0, 0.05, 0.1, 0.2)
        ]
        if args.grid
        else [base]
    )

    runs: dict[str, list[list[str]]] = {}
    started = time.perf_counter()
    runs_path = get_path("data_dir", config) / "eval" / f"composed_runs_{args.split}.json"
    runs["image_only"] = [[p for p, _ in r] for r in index.search(image, K)]
    timing: dict[str, float] = {}
    for phrasing in PHRASINGS:
        texts = [getattr(q, phrasing) for q in queries]
        text_vec = clip._embedder.encode_texts(texts)
        runs[f"text_only/{phrasing}"] = [
            [h.product_id for h in engine.search(t, None, K)] for t in texts
        ]
        hybrid = [
            [p for p, _ in r] for r in index.search(l2_normalize(w * text_vec + (1 - w) * image), K)
        ]
        runs[f"hybrid/{phrasing}"] = hybrid
        for s in settings_list:
            searcher = ComposedSearcher(index, attrs, vocab, s)
            t0 = time.perf_counter()
            out = []
            for i, t in enumerate(texts):
                parsed = searcher.parse(t)
                if not parsed:
                    out.append(hybrid[i])
                    continue
                hits = searcher.search(image[i : i + 1], parsed, K)
                out.append([h.product_id for h in hits])
            name = f"composed(n={s.candidates},bonus={s.keep_bonus})/{phrasing}"
            runs[name] = out
            timing[name] = (time.perf_counter() - t0) / len(texts) * 1000
    logger.info("검색 %.0f초", time.perf_counter() - started)
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs_path.write_text(
        json.dumps(runs, ensure_ascii=False), encoding="utf-8"
    )  # 다시 채점할 때 쓴다

    rows = score_runs(runs, queries, all_gains, ids)
    out_path = get_path("data_dir", config) / "eval" / f"composed_eval_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "split": args.split,
                "n_queries": len(queries),
                "rows": rows,
                "rerank_ms_per_query": timing,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    logger.info(
        "결과 저장: %s\n%s\n%s",
        out_path,
        table.pivot(index="method", columns="kind", values="gndcg_at_10").round(3).to_string(),
        table[table.kind == "all"].drop(columns=["kind"]).round(3).to_string(index=False),
    )


def _find_clip(engine: Any) -> ClipSearchEngine:
    """수정형·결합 엔진 안쪽의 CLIP 엔진."""
    for attr in ("_inner", "_vector"):
        while hasattr(engine, attr):
            engine = getattr(engine, attr)
    if not isinstance(engine, ClipSearchEngine):
        raise RuntimeError("CLIP 검색 엔진을 찾지 못했다. 인덱스를 확인한다.")
    return engine


def run_photo_check(split: str, photo_dir: Path) -> None:
    """참조 사진 조건 확인.

    복원 벡터가 실제 사진과 같은지, 사용자가 찍은 듯 변형하면 얼마나 떨어지는지 잰다.

    결과: data/eval/composed_photo_check_<split>.json
    """
    from PIL import Image

    from src.common.seed import make_rng
    from src.search.testset import augment_query_image
    from src.serving.catalog import load_catalog

    config = get_config()
    bench = ComposedBenchmarkSettings.from_config(config)
    engine = load_search_engine(config)
    if not isinstance(engine, ComposedSearchEngine):
        raise SystemExit("search.composed.enabled가 꺼져 있다.")
    clip = _find_clip(engine)
    searcher = engine.searcher
    index = clip._index
    ids = np.array(index.product_ids)
    pos = {p: i for i, p in enumerate(ids)}
    catalog = {p.product_id: p for p in load_catalog(config).all()}
    products = pd.DataFrame([p.model_dump() for p in catalog.values()])
    attrs = product_attributes(products).loc[ids]

    def photo_path(product_id: str) -> Path | None:
        m = re.search(r"(\d{10})", catalog[product_id].image_path)
        return photo_dir / m.group(1)[:3] / f"{m.group(1)}.jpg" if m else None

    queries = [
        q
        for q in load_testset(get_path("composed_testset", config))
        if q.split == split and (path := photo_path(q.ref_id)) is not None and path.is_file()
    ]
    if not queries:
        raise SystemExit(f"사진이 있는 {split} 질의가 없다: {photo_dir}")
    logger.info("사진이 있는 %s 질의 %d개", split, len(queries))
    vectors = np.load(get_path("index_dir", config) / VECTORS_FILE, mmap_mode="r")
    titles = [product_title(catalog[q.ref_id]) for q in queries]
    recovered = reference_image_vectors(clip, vectors, pos, titles, [q.ref_id for q in queries])

    def load(q: ComposedQuery) -> Image.Image:
        path = photo_path(q.ref_id)
        assert path is not None
        return Image.open(path).convert("RGB")

    real = np.concatenate([clip.encode_query(None, load(q)) for q in queries])
    augmented = np.concatenate(
        [
            clip.encode_query(None, augment_query_image(load(q), make_rng(f"photo:{q.query_id}")))
            for q in queries
        ]
    )
    w = float(config["search"]["hybrid_text_weight"])
    text_vec = clip._embedder.encode_texts([q.text for q in queries])
    runs: dict[str, list[list[str]]] = {}
    summary: dict[str, Any] = {
        "cosine_recovered_vs_real": float((recovered * real).sum(axis=1).mean())
    }
    for name, image in (("recovered", recovered), ("real", real), ("augmented", augmented)):
        hybrid = [
            [p for p, _ in r] for r in index.search(l2_normalize(w * text_vec + (1 - w) * image), K)
        ]
        runs[f"hybrid/{name}"] = hybrid
        out = []
        for i, q in enumerate(queries):
            parsed = searcher.parse(q.text)
            out.append(
                [h.product_id for h in searcher.search(image[i : i + 1], parsed, K)]
                if parsed
                else hybrid[i]
            )
        runs[f"composed/{name}"] = out
        top1 = index.search(image, 1)
        summary[f"anchor_is_reference/{name}"] = float(
            np.mean([r[0][0] == q.ref_id for r, q in zip(top1, queries, strict=True)])
        )
    rows = score_runs(runs, queries, [gains(q, attrs, bench) for q in queries], ids)
    out_path = get_path("data_dir", config) / "eval" / f"composed_photo_check_{split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"split": split, "n_queries": len(queries), "summary": summary, "rows": rows},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )  # fmt: skip
    table = pd.DataFrame(rows)
    logger.info(
        "결과 저장: %s\n%s\n%s",
        out_path,
        summary,
        table[table.kind == "all"].drop(columns=["kind"]).round(3).to_string(index=False),
    )


if __name__ == "__main__":
    main()

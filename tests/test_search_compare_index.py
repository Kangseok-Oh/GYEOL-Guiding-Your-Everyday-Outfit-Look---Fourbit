"""B 검색 인덱스 비교 테스트. 실제 CLIP 대신 무작위 벡터로 비교 절차를 확인한다."""

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.common.config import get_config
from src.search.build import build
from src.search.compare_index import IndexVariant, compare, default_variants, overlap_at_k
from src.search.embedding import l2_normalize
from src.search.evaluate import QueryVectors
from src.search.index import VECTORS_FILE, build_index

N, DIM = 2000, 32


def _mrr(ranked: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int) -> float:
    scores = []
    for r, rel in zip(ranked, relevant, strict=True):
        hit = next((i for i, pid in enumerate(r[:k], 1) if pid in rel), None)
        scores.append(1.0 / hit if hit else 0.0)
    return float(np.mean(scores))


METRICS = {"mrr": _mrr, "ndcg_at_10": _mrr}


@pytest.fixture
def config() -> dict[str, Any]:
    cfg = get_config()
    cfg["search"] |= {"ivf_nlist": 16, "pq_m": 4, "nprobe": 2, "hnsw_m": 8, "hnsw_ef_search": 16}
    return cfg


def _data() -> tuple[np.ndarray, list[str], list[QueryVectors]]:
    rng = np.random.default_rng(0)
    vectors = l2_normalize(rng.standard_normal((N, DIM)).astype(np.float32))
    ids = [f"P{i}" for i in range(N)]
    queries = []
    for i in range(0, N, 40):  # 상품 벡터에 잡음을 섞은 쿼리, 정답은 그 상품
        q = l2_normalize(vectors[i : i + 1] + 0.1 * rng.standard_normal((1, DIM)))
        queries.append(QueryVectors("text", q.astype(np.float32), None, (ids[i],)))
    return vectors, ids, queries


def test_overlap_at_k() -> None:
    exact = [["a", "b", "c"], ["d", "e", "f"]]
    assert overlap_at_k(exact, exact, 3) == 1.0
    assert overlap_at_k([["a", "x", "y"], ["d", "e", "z"]], exact, 3) == pytest.approx(0.5)


def test_flat_is_exact_and_approximations_lose_little(config: dict[str, Any]) -> None:
    vectors, ids, queries = _data()
    variants = [
        IndexVariant("flat", "flat"),
        IndexVariant("ivf_pq coarse", "ivf_pq", {"pq_m": 4}, nprobe=1),
        IndexVariant("hnsw", "hnsw", {}, ef_search=64),
    ]
    rows = compare(vectors, ids, queries, config, variants, k=10, metrics=METRICS)
    by = {r["variant"]: r for r in rows}
    assert by["flat"]["index"] == "flat" and by["flat"]["overlap_at_k"] == 1.0
    assert by["flat"]["mrr"] > 0.9  # 잡음이 작아 정확 검색은 거의 1등으로 찾는다
    # 크게 압축한 IVF-PQ는 정확 검색보다 겹침이 줄고, HNSW는 거의 같다
    assert by["ivf_pq coarse"]["overlap_at_k"] < by["hnsw"]["overlap_at_k"]
    assert by["hnsw"]["overlap_at_k"] > 0.9
    assert all(r["p95_ms"] >= 0 and r["size_mb"] > 0 for r in rows)


def test_default_variants_start_with_flat_and_fit_dimension(config: dict[str, Any]) -> None:
    variants = default_variants(config, dim=768)
    assert variants[0].index_type == "flat"
    assert {v.index_type for v in variants} == {"flat", "ivf_pq", "hnsw"}
    pq_ms = {v.search_overrides["pq_m"] for v in variants if v.index_type == "ivf_pq"}
    assert pq_ms == {4, 192} and all(768 % m == 0 for m in pq_ms)
    assert any("현재 설정" in v.name for v in variants)
    # 차원의 약수가 아닌 PQ 값은 뺀다
    assert all(30 % v.search_overrides.get("pq_m", 1) == 0 for v in default_variants(config, 30))


def test_flat_index_type_builds(config: dict[str, Any]) -> None:
    vectors, ids, _ = _data()
    config["search"]["index_type"] = "flat"
    index = build_index(vectors, ids, config, meta={})
    assert index.meta["index"] == "flat" and index.index.ntotal == N


def test_build_saves_vectors_only_when_asked(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_search import FakeEmbedder

    monkeypatch.setattr(
        "src.search.build.ClipEmbedder.from_config", lambda cfg, **kw: FakeEmbedder()
    )
    config["search"]["index_type"] = "flat"
    build(config, tmp_path / "a")
    assert not (tmp_path / "a" / VECTORS_FILE).exists()
    index = build(config, tmp_path / "b", save_vectors=True)
    saved = np.load(tmp_path / "b" / VECTORS_FILE)
    assert saved.shape == (index.index.ntotal, FakeEmbedder.dim)

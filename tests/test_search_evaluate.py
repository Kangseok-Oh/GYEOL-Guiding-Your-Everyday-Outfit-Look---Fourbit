"""src/search/evaluate.py 단위 테스트 — 인덱스·임베더·metrics.py 없이 순수 함수만 검증."""

import numpy as np
import pytest
from PIL import Image

from src.contracts.schemas import Product
from src.contracts.search import SearchHit
from src.search.evaluate import (
    QueryInput,
    QueryVectors,
    measure_search_latency,
    mix_query_vector,
    query_inputs,
    run_vectors,
    score,
    set_search_params,
    sweep,
)
from src.search.testset import SearchQuery


class FakeRawIndex:
    """faiss.Index 흉내 — nprobe/hnsw 속성과 고정 검색 결과."""

    def __init__(self, has_hnsw: bool = True) -> None:
        self.nprobe = 1
        self.seen_ef: list[int] = []
        self._has_hnsw = has_hnsw

    @property
    def hnsw(self) -> object:
        if not self._has_hnsw:
            raise AttributeError("hnsw 없음")

        class _H:
            efSearch = 8

        return _H()


class FakeIndex:
    """VectorIndex 흉내 — .index.raw와 search()."""

    def __init__(self, hits: list[tuple[str, float]]) -> None:
        self.index = FakeRawIndex()
        self._hits = hits

    def search(self, query: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        return [self._hits[:k]]


def _qv(kind: str, text: bool, image: bool, rel: tuple[str, ...] = ("P1",)) -> QueryVectors:
    return QueryVectors(
        kind=kind,
        text_vec=np.ones((1, 4), dtype=np.float32) if text else None,
        image_vec=np.ones((1, 4), dtype=np.float32) * 2 if image else None,
        relevant_ids=rel,
    )


def _metrics() -> dict:
    return {
        "mrr": lambda ranked, rel, k: float(len(ranked)),
        "ndcg_at_10": lambda ranked, rel, k: float(sum(len(r) for r in rel)),
    }


def test_mix_query_vector_single_modality_passthrough() -> None:
    qv = _qv("natural", text=True, image=False)
    np.testing.assert_array_equal(mix_query_vector(qv, 0.3), qv.text_vec)


def test_mix_query_vector_hybrid_is_normalized() -> None:
    qv = _qv("hybrid", text=True, image=True)
    out = mix_query_vector(qv, 0.25)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, atol=1e-6)
    expected = 0.25 * qv.text_vec + 0.75 * qv.image_vec
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_mix_query_vector_empty_raises() -> None:
    with pytest.raises(ValueError):
        mix_query_vector(_qv("natural", text=False, image=False), 0.5)


def test_set_search_params_respects_index_type() -> None:
    idx = FakeIndex([])
    set_search_params(idx, nprobe=32, ef_search=128)
    assert idx.index.nprobe == 32
    flat = FakeIndex([])
    flat.index._has_hnsw = False
    set_search_params(flat, ef_search=999)  # hnsw 없는 인덱스에서 조용히 무시


def test_run_vectors_returns_ranked_and_kinds() -> None:
    idx = FakeIndex([("P2", 0.9), ("P1", 0.8), ("P3", 0.7)])
    vectors = [_qv("natural", True, False), _qv("image", False, True)]
    ranked, lat, kinds = run_vectors(idx, vectors, 0.5, 2)
    assert ranked == [["P2", "P1"], ["P2", "P1"]]
    assert kinds == ["natural", "image"]
    assert len(lat) == 2 and all(x >= 0 for x in lat)


class RecordingEngine:
    """SearchEngine 흉내 — 호출된 검색어를 기록한다."""

    def __init__(self) -> None:
        self.texts: list[str | None] = []

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        self.texts.append(text)
        return []


def test_measure_search_latency_calls_engine_per_query() -> None:
    queries = [
        QueryInput(kind="natural", text=f"q{i}", image=None, relevant_ids=()) for i in range(3)
    ]
    engine = RecordingEngine()
    report = measure_search_latency(engine, queries, k=10, warmup_calls=2, measured_calls=5)
    assert report.n_calls == 5  # warm-up 2회는 측정에서 뺀다
    assert len(engine.texts) == 7
    assert set(engine.texts) == {"q0", "q1", "q2"}  # 쿼리를 돌려 가며 모두 쓴다
    assert report.p95_ms >= 0


def test_measure_search_latency_is_deterministic_and_rejects_empty() -> None:
    queries = [
        QueryInput(kind="natural", text=f"q{i}", image=None, relevant_ids=()) for i in range(5)
    ]
    first, second = RecordingEngine(), RecordingEngine()
    measure_search_latency(first, queries, k=10, warmup_calls=0, measured_calls=5)
    measure_search_latency(second, queries, k=10, warmup_calls=0, measured_calls=5)
    assert first.texts == second.texts  # 고정 시드로 섞어 순서가 재현된다
    with pytest.raises(ValueError):
        measure_search_latency(first, [], k=10, warmup_calls=0, measured_calls=1)


def test_score_groups_by_kind() -> None:
    ranked = [["P1"], ["P2"], ["P3"]]
    relevant = [("P1",), ("P1",), ("P3",)]
    kinds = ["natural", "natural", "image"]
    out = score(ranked, relevant, kinds, [1.0, 2.0, 3.0], metrics=_metrics(), k=10)
    assert out["mrr"] == 3.0
    assert out["per_query_type"]["natural"]["mrr"] == 2.0
    assert out["per_query_type"]["image"]["ndcg_at_10"] == 1.0
    assert out["p95_ms"] > 0


def test_sweep_iterates_params() -> None:
    idx = FakeIndex([("P1", 0.9)])
    vectors = [_qv("natural", True, False)]
    rows = sweep(idx, vectors, [8, 16], [None], [0.3, 0.7], 10, metrics=_metrics())
    assert len(rows) == 4
    assert {r["nprobe"] for r in rows} == {8, 16}
    assert idx.index.nprobe == 16  # 마지막 적용 값이 남는다


def test_query_inputs_loads_and_augment_image(tmp_path) -> None:
    path = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(path)
    product = Product(
        product_id="P1",
        name_ko="검은 자켓",
        name_en="Black Jacket",
        desc_ko="설명",
        category_l1="c1",
        category_l2="c2",
        category_l3="c3",
        color="검정",
        price=10000,
        image_path="img.jpg",
        registered_at="2024-01-01T00:00:00+09:00",
    )
    q = SearchQuery(
        query_id="q1",
        split="valid",
        kind="image",
        text=None,
        image_product_id="P1",
        relevant_ids=("P1",),
    )
    inputs = query_inputs([q], {"P1": product}, tmp_path)
    assert inputs[0].image is not None
    assert inputs[0].kind == "image"

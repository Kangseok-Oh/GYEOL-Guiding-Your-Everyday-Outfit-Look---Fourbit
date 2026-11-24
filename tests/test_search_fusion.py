"""B BM25+CLIP 결합 검색 테스트. 실제 CLIP 모델 대신 가짜 임베더를 쓴다."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from src.common.config import get_config
from src.contracts.search import SearchHit
from src.search import engine as engine_module
from src.search.bm25 import BM25_DIR, Bm25SearchEngine
from src.search.engine import ClipSearchEngine, load_search_engine
from src.search.fusion import FusionSearchEngine, FusionSettings, rrf_fuse
from src.search.index import build_index
from src.serving.catalog import load_catalog
from tests.test_search import DIM, PRODUCTS, FakeEmbedder

SETTINGS = FusionSettings(enabled=True, bm25_weight=0.3, rrf_k=60, candidates=100)


class _Fixed:
    """항상 같은 순위 목록을 돌려주는 SearchEngine. 마지막 호출 인자를 기록한다."""

    def __init__(self, ids: list[str]) -> None:
        self._ids = ids
        self.calls: list[tuple[str | None, bool, int]] = []

    def search(self, text: str | None, image: Image.Image | None, k: int) -> list[SearchHit]:
        self.calls.append((text, image is not None, k))
        return [SearchHit(product_id=p, score=1.0) for p in self._ids[:k]]


def test_rrf_prefers_items_found_by_both_and_scales_to_one() -> None:
    hits = rrf_fuse(["P1", "P2", "P3"], ["P1", "P9"], bm25_weight=0.3, rrf_k=60, k=10)
    assert [h.product_id for h in hits][0] == "P1"  # 두 목록 모두 1위
    assert hits[0].score == pytest.approx(1.0)  # 최댓값 1로 맞춘다
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:], strict=False))
    assert {h.product_id for h in hits} == {"P1", "P2", "P3", "P9"}


def test_rrf_weight_decides_who_wins_disagreements() -> None:
    vector_first = rrf_fuse(["P1"], ["P2"], bm25_weight=0.3, rrf_k=60, k=2)
    text_first = rrf_fuse(["P1"], ["P2"], bm25_weight=0.7, rrf_k=60, k=2)
    assert vector_first[0].product_id == "P1" and text_first[0].product_id == "P2"
    # 점수가 같으면 상품 ID 순 (결정적)
    assert [h.product_id for h in rrf_fuse(["P2"], ["P1"], 0.5, 60, 2)] == ["P1", "P2"]


def test_fusion_engine_fuses_text_only_queries() -> None:
    vector, text = _Fixed(["P1", "P2"]), _Fixed(["P3", "P1"])
    engine = FusionSearchEngine(vector, text, SETTINGS)
    hits = engine.search("검정 니트", None, 2)
    assert [h.product_id for h in hits] == ["P1", "P2"]
    assert vector.calls == [("검정 니트", False, 100)] and text.calls == [("검정 니트", False, 100)]
    assert engine.search("검정 니트", None, 0) == []


def test_fusion_engine_uses_vector_only_when_image_given() -> None:
    vector, text = _Fixed(["P1"]), _Fixed(["P3"])
    engine = FusionSearchEngine(vector, text, SETTINGS)
    image = Image.new("RGB", (4, 4))
    assert [h.product_id for h in engine.search(None, image, 5)] == ["P1"]
    assert [h.product_id for h in engine.search("흰색", image, 5)] == ["P1"]
    assert text.calls == []


def test_fusion_settings_from_config_and_validation() -> None:
    cfg = get_config()
    s = FusionSettings.from_config(cfg)
    assert 0.0 <= s.bm25_weight <= 1.0 and s.candidates > 0
    cfg["search"]["fusion"] = {"enabled": True, "bm25_weight": 1.5}
    with pytest.raises(ValueError):
        FusionSettings.from_config(cfg)
    cfg["search"].pop("fusion")
    assert FusionSettings.from_config(cfg).enabled is False  # 설정이 없으면 끈다


def test_bm25_save_load_roundtrip(tmp_path: Path) -> None:
    engine = Bm25SearchEngine(PRODUCTS)
    engine.save(tmp_path / "bm25")
    loaded = Bm25SearchEngine.load(tmp_path / "bm25")
    assert loaded.product_ids == engine.product_ids
    assert loaded.search("검정 니트", None, 3) == engine.search("검정 니트", None, 3)


# --- load_search_engine (서빙 연결) ---


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(engine_module.ClipEmbedder, "from_config", lambda config: FakeEmbedder())
    cfg = get_config()
    cfg["paths"]["index_dir"] = str(tmp_path / "faiss")
    cfg["search"]["fusion"] = {"enabled": True, "bm25_weight": 0.3, "rrf_k": 60, "candidates": 20}
    cfg["search"]["composed"]["enabled"] = False  # 결합 단계만 본다 (수정형은 별도 테스트)
    return cfg


def _save(config: dict[str, Any], product_ids: list[str]) -> Path:
    vectors = np.random.default_rng(0).standard_normal((len(product_ids), DIM)).astype(np.float32)
    meta = {"clip_model": config["search"]["clip_model"]}
    out = Path(config["paths"]["index_dir"])
    build_index(vectors, product_ids, config, meta).save(out)
    return out


def test_load_uses_fusion_when_bm25_index_exists(config: dict[str, Any]) -> None:
    products = load_catalog(config).all()
    out = _save(config, [p.product_id for p in products])
    Bm25SearchEngine(products).save(out / BM25_DIR)
    engine = load_search_engine(config)
    assert isinstance(engine, FusionSearchEngine)
    hits = engine.search("검정 니트", None, 5)
    assert len(hits) == 5 and hits[0].score <= 1.0


def test_load_falls_back_to_clip_without_bm25_index(config: dict[str, Any]) -> None:
    _save(config, [p.product_id for p in load_catalog(config).all()])
    assert isinstance(load_search_engine(config), ClipSearchEngine)
    config["search"]["fusion"]["enabled"] = False
    assert isinstance(load_search_engine(config), ClipSearchEngine)


def test_load_fails_when_bm25_and_vector_products_differ(config: dict[str, Any]) -> None:
    products = load_catalog(config).all()
    out = _save(config, [p.product_id for p in products])
    Bm25SearchEngine(products[:-1]).save(out / BM25_DIR)
    with pytest.raises(ValueError, match="상품 목록이 다르다"):
        load_search_engine(config)

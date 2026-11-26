from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.common.config import get_config
from src.search import engine as engine_module
from src.search.composed import ComposedSearchEngine
from src.search.engine import ClipSearchEngine
from src.search.index import build_index
from src.serving.catalog import Catalog, load_catalog
from src.serving.container import build_search_engine
from src.serving.stubs import StubSearchEngine
from tests.test_search import DIM, FakeEmbedder


@pytest.fixture
def config(tmp_path: Path) -> dict[str, Any]:
    cfg = get_config()
    cfg["paths"]["index_dir"] = str(tmp_path / "faiss")
    return cfg


@pytest.fixture
def catalog(config: dict[str, Any]) -> Catalog:
    return load_catalog(config)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    # 실제 CLIP 모델을 받지 않는다
    monkeypatch.setattr(engine_module.ClipEmbedder, "from_config", lambda config: FakeEmbedder())


def _save_index(
    config: dict[str, Any], product_ids: list[str], clip_model: str | None = None
) -> None:
    vectors = np.random.default_rng(0).standard_normal((len(product_ids), DIM)).astype(np.float32)
    meta = {"clip_model": clip_model or config["search"]["clip_model"]}
    index = build_index(vectors, product_ids, config, meta)
    index.save(Path(config["paths"]["index_dir"]))


def test_missing_index_uses_stub(config: dict[str, Any], catalog: Catalog) -> None:
    assert isinstance(build_search_engine(config, catalog), StubSearchEngine)


def test_index_loads_clip_engine(config: dict[str, Any], catalog: Catalog) -> None:
    pids = [p.product_id for p in catalog.all()]
    _save_index(config, pids)
    engine = build_search_engine(config, catalog)
    # search.composed.enabled면 수정형 검색이 CLIP 엔진을 감싼다 (src/search/composed.py)
    assert isinstance(engine, (ClipSearchEngine, ComposedSearchEngine))
    hits = engine.search("검정 니트", None, 5)
    assert len(hits) == 5 and all(h.product_id in catalog for h in hits)


def test_index_with_unknown_products_fails(config: dict[str, Any], catalog: Catalog) -> None:
    _save_index(config, [p.product_id for p in catalog.all()] + ["P999999999"])
    with pytest.raises(ValueError, match="카탈로그에 없다"):
        build_search_engine(config, catalog)


def test_index_from_other_model_fails(config: dict[str, Any], catalog: Catalog) -> None:
    _save_index(config, [p.product_id for p in catalog.all()], clip_model="other/model")
    with pytest.raises(ValueError, match="다시 빌드"):
        build_search_engine(config, catalog)


def test_partial_index_fails(config: dict[str, Any], catalog: Catalog) -> None:
    _save_index(config, [p.product_id for p in catalog.all()])
    (Path(config["paths"]["index_dir"]) / "product_ids.json").unlink()
    with pytest.raises(FileNotFoundError):
        build_search_engine(config, catalog)

"""시뮬레이터 카탈로그 읽기 (src/simulator/catalog.py)."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.common.config import get_config, get_simulator_config
from src.simulator.catalog import load_catalog
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
SIM_END = datetime(2019, 11, 1, tzinfo=KST)


@pytest.fixture(autouse=True)
def _no_popularity_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """인기도 파일 없이 만든다 (모든 상품 인기도 0 → 기존 반응과 같다)."""
    monkeypatch.setattr(SyntheticUserSimulator, "_load_popularity", lambda self, path: {})


def _row(i: int, l1: str, l3: str, registered_at: datetime, product_id: str = "") -> dict:
    return {
        "product_id": product_id or f"P{i + 1:010d}",
        "name_ko": "상품",
        "name_en": "item",
        "desc_ko": "설명",
        "category_l1": l1,
        "category_l2": l1,
        "category_l3": l3,
        "color": "검정",
        "price": 10_000 + 100 * i,
        "image_path": "x.jpg",
        "registered_at": registered_at,
    }


def _catalog_frame() -> pd.DataFrame:
    l1_to_l3 = {"여성복": ["상의", "스웨터"], "남성복": ["상의", "바지"], "스포츠웨어": ["운동화"]}
    rows = []
    for i in range(60):
        l1 = list(l1_to_l3)[i % 3]
        l3s = l1_to_l3[l1]
        rows.append(_row(i, l1, l3s[i % len(l3s)], SIM_END - timedelta(days=100 + i)))
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "products.parquet"
    frame.to_parquet(path, index=False)
    return path


def test_excludes_products_registered_after_sim_end(tmp_path: Path) -> None:
    frame = _catalog_frame()
    late = _row(100, "여성복", "신규 소분류", SIM_END + timedelta(days=5), "P9000000001")
    path = _write(pd.concat([frame, pd.DataFrame([late])], ignore_index=True), tmp_path)
    ids = {p.product_id for p in load_catalog(path, SIM_END, KST)}
    assert "P9000000001" not in ids
    assert len(ids) == len(frame)


def test_duplicate_product_id_keeps_earliest_registration(tmp_path: Path) -> None:
    frame = _catalog_frame()
    dup = frame.iloc[0].to_dict() | {"registered_at": SIM_END - timedelta(days=500)}
    path = _write(pd.concat([frame, pd.DataFrame([dup])], ignore_index=True), tmp_path)
    products = load_catalog(path, SIM_END, KST)
    first = [p for p in products if p.product_id == dup["product_id"]]
    assert len(first) == 1
    assert first[0].registered_at == pd.Timestamp(dup["registered_at"])


def test_missing_columns_raise(tmp_path: Path) -> None:
    path = _write(_catalog_frame().drop(columns=["price"]), tmp_path)
    with pytest.raises(ValueError, match="price"):
        load_catalog(path, SIM_END, KST)


def test_post_sim_end_category_does_not_change_user_preferences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A/B 시뮬레이터(_load_products)와 배치(load_catalog)의 사용자 선호가 같아야 한다.

    sim_end 이후에만 있는 소분류가 카탈로그에 섞여 있어도, 두 경로 모두 그 상품을 빼므로
    선호가 같다. 예전에는 _load_products가 전체 카탈로그를 읽어 선호가 달라졌다.
    """
    frame = _catalog_frame()
    late = [
        _row(200 + i, "여성복", "신규 소분류", SIM_END + timedelta(days=5), f"P90000000{i:02d}")
        for i in range(10)
    ]
    path = _write(pd.concat([frame, pd.DataFrame(late)], ignore_index=True), tmp_path)
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 200
    sim_config["date"]["sim_date"] = SIM_END.date().isoformat()
    config = get_config()
    config["paths"]["products"] = str(path)

    batch_path = SyntheticUserSimulator(
        config=config,
        simulator_config=sim_config,
        products=load_catalog(path, SIM_END, KST),
        id_namespace="batch",
    )
    abtest_path = SyntheticUserSimulator(config=config, simulator_config=sim_config)
    assert abtest_path.preferences_fingerprint() == batch_path.preferences_fingerprint()

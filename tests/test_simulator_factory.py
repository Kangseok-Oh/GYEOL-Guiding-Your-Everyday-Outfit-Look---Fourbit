"""A/B 실험용 시뮬레이터 factory (src/simulator/factory.py)."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.abtest.experiment import build_simulator
from src.common.config import get_config, get_simulator_config
from src.contracts.schemas import Product
from src.simulator.factory import SimulatorUserMismatchError, build_for_abtest
from src.simulator.generator import SyntheticUserSimulator

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2019, 10, 1, 12, 0, tzinfo=KST)
FACTORY_NAME = "src.simulator.factory:build_for_abtest"


def _products() -> list[Product]:
    l1_to_l3 = {
        "여성복": ["상의", "스웨터"],
        "남성복": ["상의", "바지"],
        "스포츠웨어": ["운동화", "가방"],
    }
    return [
        Product(
            product_id=f"P{i + 1:010d}",
            name_ko="상품",
            name_en="item",
            desc_ko="설명",
            category_l1=(l1 := list(l1_to_l3)[i % 3]),
            category_l2=l1,
            category_l3=l1_to_l3[l1][i % 2],
            color="검정",
            price=10_000 + 1_000 * i,
            image_path="x.jpg",
            registered_at=NOW - timedelta(days=100 + i),
        )
        for i in range(60)
    ]


@pytest.fixture(autouse=True)
def _small_catalog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """products.parquet 없이도 시뮬레이터가 만들어지게 카탈로그 읽기를 대체한다.

    generation_meta.json도 tmp_path로 돌려, 실제 배치 데이터가 있는 PC에서도 테스트가
    그 메타와 비교하지 않게 한다. 돌려주는 경로에 파일을 쓰면 선호 확인을 시험할 수 있다.
    """
    monkeypatch.setattr(SyntheticUserSimulator, "_load_products", lambda self: _products())
    monkeypatch.setattr(SyntheticUserSimulator, "_load_popularity", lambda self, path: {})
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 20
    monkeypatch.setattr("src.simulator.factory.get_simulator_config", lambda: dict(sim_config))
    meta_path = tmp_path / "generation_meta.json"
    monkeypatch.setattr("src.simulator.factory.generation_meta_path", lambda config: meta_path)
    return meta_path


def _users_frame() -> pd.DataFrame:
    """배치 때 만들었을 users.parquet에 해당하는 표."""
    sim = SyntheticUserSimulator(config=get_config(), simulator_config=_sim_config())
    return pd.DataFrame(
        [
            {
                "user_id": u.user_id,
                "age_group": u.age_group,
                "gender": u.gender,
                "signup_at": u.signup_at,
                "persona": u.persona.value,
            }
            for u in sim.users
        ]
    )


def _sim_config() -> dict:
    sim_config = get_simulator_config()
    sim_config["scale"]["n_users"] = 20
    return sim_config


def test_build_returns_working_simulator_when_users_match() -> None:
    users = _users_frame()
    simulator = build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), users)
    ids = [p.product_id for p in _products()][:10]
    events = simulator.respond(users["user_id"].iloc[0], ids, NOW)
    assert [e.event_type.value for e in events[:10]] == ["impression"] * 10


def test_events_and_products_arguments_are_ignored() -> None:
    users = _users_frame()
    narrow = pd.DataFrame({"product_id": ["P0000000001"], "category_l2": ["여성복"]})
    assert build_for_abtest(get_config(), pd.DataFrame(), narrow, users) is not None


def test_different_persona_raises_with_user_and_field() -> None:
    users = _users_frame()
    first = users["persona"].iloc[0]
    users.loc[0, "persona"] = "trendsetter" if first != "trendsetter" else "pragmatist"
    with pytest.raises(SimulatorUserMismatchError, match="persona"):
        build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), users)


def test_user_missing_from_simulator_raises() -> None:
    users = _users_frame()
    users.loc[0, "user_id"] = "U999999"
    with pytest.raises(SimulatorUserMismatchError, match="U999999"):
        build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), users)


def test_fewer_users_in_parquet_than_simulator_is_allowed() -> None:
    users = _users_frame().iloc[:10]
    assert build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), users) is not None


def test_abtest_runner_can_load_it_by_module_path() -> None:
    users = _users_frame()
    simulator = build_simulator(FACTORY_NAME, get_config(), pd.DataFrame(), pd.DataFrame(), users)
    assert hasattr(simulator, "respond")


def _write_meta(path: Path, **values: object) -> None:
    # 실제 배치 메타처럼 지금 설정의 매력도 세기를 기록한다 (매력도 검사는 test_simulator_appeal)
    values.setdefault("item_appeal", {"sigma": get_simulator_config()["item_appeal"]["sigma"]})
    path.write_text(json.dumps(values), encoding="utf-8")


def test_matching_preferences_fingerprint_passes(_small_catalog: Path) -> None:
    sim = SyntheticUserSimulator(config=get_config(), simulator_config=_sim_config())
    _write_meta(_small_catalog, preferences_fingerprint=sim.preferences_fingerprint())
    assert build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), _users_frame())


def test_different_preferences_raise_even_if_attributes_match(_small_catalog: Path) -> None:
    # 속성(연령·성별·페르소나·가입일)은 같아도 선호가 다르면 멈춰야 한다.
    _write_meta(_small_catalog, preferences_fingerprint="0" * 64)
    with pytest.raises(SimulatorUserMismatchError, match="선호"):
        build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), _users_frame())


def test_meta_without_fingerprint_is_allowed_with_warning(
    _small_catalog: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_meta(_small_catalog, n_users=20)  # 예전 배치 메타
    assert build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), _users_frame())
    assert "preferences_fingerprint" in caplog.text


def test_fingerprint_compares_only_batch_users(_small_catalog: Path) -> None:
    # 배치를 사용자 10명으로 돌렸고 A/B 시뮬레이터는 20명이어도, 앞 10명이 같으면 통과한다.
    sim_config = _sim_config()
    sim_config["scale"]["n_users"] = 10
    batch = SyntheticUserSimulator(config=get_config(), simulator_config=sim_config)
    _write_meta(_small_catalog, n_users=10, preferences_fingerprint=batch.preferences_fingerprint())
    users = _users_frame().iloc[:10]
    assert build_for_abtest(get_config(), pd.DataFrame(), pd.DataFrame(), users)

"""A/B 실험(src/abtest/experiment.py)이 부르는 시뮬레이터 factory.

abtest.simulator를 "src.simulator.factory:build_for_abtest"로 두면 실험 러너가
build_for_abtest(config, events, products, users)를 호출하고, 돌려받은 객체의
respond()로 가상 사용자 반응을 얻는다 (contracts/simulator.py UserSimulator).

SyntheticUserSimulator는 사용자를 users.parquet에서 읽지 않고 시드로 다시 만든다. 그래서
실험이 쓰는 users.parquet과 같은 사용자인지 여기서 확인하고, 다르면 실험을 시작하기 전에
멈춘다. 같은 user_id가 다른 페르소나·선호로 조용히 돌아가는 것을 막기 위해서다.

확인은 네 가지다.
1. users.parquet의 속성(연령대·성별·페르소나·가입일) 비교
2. 선호(대분류·소분류)는 users.parquet에 없으므로, 배치가 generation_meta.json에 남긴
   preferences_fingerprint와 비교한다. 카탈로그 구성이 배치와 다르면 속성은 같아도 선호만
   달라질 수 있어 1번만으로는 잡히지 않는다.
3. 상품 인기도 지문(popularity_fingerprint)
4. 상품 고유 매력도 세기(item_appeal.sigma). 매력도 값은 시드와 sigma로 정해지므로 sigma만
   비교한다. 메타에 기록이 없으면 매력도가 생기기 전 배치라 0으로 본다.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import get_path, get_simulator_config
from src.contracts.simulator import UserSimulator
from src.simulator.catalog import catalog_fingerprint
from src.simulator.generator import SyntheticUserSimulator, to_aware_datetime

logger = logging.getLogger(__name__)

MAX_EXAMPLES = 5  # 오류 메시지에 보여 줄 불일치 사용자 수
COMPARED_FIELDS = ("age_group", "gender", "persona", "signup_at")


class SimulatorUserMismatchError(ValueError):
    """시뮬레이터가 만든 사용자가 users.parquet과 다를 때."""


def build_for_abtest(
    config: dict[str, Any],
    events: pd.DataFrame,
    products: pd.DataFrame,
    users: pd.DataFrame,
) -> UserSimulator:
    """SyntheticUserSimulator를 만들어 돌려준다.

    config:   configs/config.yaml 내용. seed와 paths.products를 읽는다.
    events:   쓰지 않는다 (러너의 인자 형식을 맞추기 위해 받는다).
    products: 쓰지 않는다. 러너는 product_id·category_l2만 넘기는데 시뮬레이터는 전체 컬럼이
              필요해서 paths.products에서 직접 읽는다.
    users:    paths.users(users.parquet). 시뮬레이터 사용자와 같은지 확인하는 데만 쓴다.
    """
    simulator = SyntheticUserSimulator(config=config, simulator_config=get_simulator_config())
    check_users_match(simulator, users)
    meta_path = generation_meta_path(config)
    check_preferences_match(simulator, meta_path)
    check_popularity_match(simulator, meta_path)
    check_appeal_match(simulator, meta_path)
    return simulator


def generation_meta_path(config: dict[str, Any]) -> Path:
    """배치가 events.parquet 옆에 쓰는 generation_meta.json 경로."""
    return get_path("events", config).parent / "generation_meta.json"


def check_preferences_match(simulator: SyntheticUserSimulator, meta_path: Path) -> None:
    """사용자 선호가 배치 때와 같은지 generation_meta.json의 지문으로 확인한다. 다르면 예외.

    메타 파일이나 지문이 없으면(예전 배치) 확인할 수 없으므로 경고만 남기고 진행한다.
    """
    if not meta_path.exists():
        logger.warning("%s가 없어 사용자 선호가 배치와 같은지 확인하지 못했습니다.", meta_path)
        return
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = json.load(stream)
    expected = meta.get("preferences_fingerprint")
    if not expected:
        logger.warning(
            "%s에 preferences_fingerprint가 없어(예전 배치) 사용자 선호를 확인하지 못했습니다. "
            "배치를 다시 만들면 확인됩니다.",
            meta_path,
        )
        return
    # 배치 사용자 수만큼 앞에서부터 비교 (배치를 --n-users로 다르게 돌렸어도 비교 가능)
    n_users = int(meta.get("n_users") or len(simulator.users))
    if len(simulator.users) < n_users:
        raise SimulatorUserMismatchError(
            f"시뮬레이터 사용자({len(simulator.users):,}명)가 배치 사용자({n_users:,}명)보다 "
            "적습니다. simulator.yaml의 scale.n_users를 확인하세요."
        )
    if simulator.preferences_fingerprint(n_users) == expected:
        return
    catalog_note = ""
    expected_catalog = meta.get("catalog_fingerprint")
    if expected_catalog and catalog_fingerprint(simulator.products) != expected_catalog:
        catalog_note = (
            " 상품 카탈로그 구성도 배치 때와 다릅니다 "
            f"(배치 {meta.get('n_products', '?')}개, 지금 {len(simulator.products):,}개). "
            "products.parquet이나 date.sim_date가 바뀌었는지 확인하세요."
        )
    raise SimulatorUserMismatchError(
        "시뮬레이터 사용자의 선호(대분류·소분류)가 배치 데이터를 만들 때와 다릅니다 "
        f"({meta_path}의 preferences_fingerprint 불일치).{catalog_note} "
        "같은 시드·simulator.yaml·코드·카탈로그로 실행했는지 확인하고, 다르면 배치 데이터를 "
        "다시 만드세요."
    )


def check_popularity_match(simulator: SyntheticUserSimulator, meta_path: Path) -> None:
    """상품 인기도 점수가 배치 때와 같은지 generation_meta.json의 지문으로 확인한다. 다르면 예외.

    인기도가 다르면 같은 추천에도 반응이 달라져, 배치 로그로 학습한 모델을 다른 사용자로
    평가하게 된다. 메타 파일이나 지문이 없으면(예전 배치) 경고만 남긴다.
    """
    if not meta_path.exists():
        return  # check_preferences_match가 이미 경고했다
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = json.load(stream)
    expected = meta.get("popularity_fingerprint")
    if not expected:
        logger.warning(
            "%s에 popularity_fingerprint가 없어(예전 배치) 상품 인기도를 확인하지 못했습니다. "
            "배치를 다시 만들면 확인됩니다.",
            meta_path,
        )
        return
    if simulator.popularity_fingerprint() != expected:
        raise SimulatorUserMismatchError(
            "시뮬레이터의 상품 인기도가 배치 데이터를 만들 때와 다릅니다 "
            f"({meta_path}의 popularity_fingerprint 불일치). simulator.yaml의 popularity "
            "설정이나 인기도 파일(popularity.path)이 바뀌었는지 확인하고, 바뀌었다면 배치 "
            "데이터를 다시 만드세요."
        )


def batch_appeal_sigma(meta: dict[str, Any]) -> float:
    """배치가 쓴 item_appeal.sigma. 기록이 없으면 매력도가 생기기 전 배치라 0."""
    return float((meta.get("item_appeal") or {}).get("sigma", 0.0))


def check_appeal_match(simulator: SyntheticUserSimulator, meta_path: Path) -> None:
    """상품 고유 매력도 세기가 배치 때와 같은지 확인한다. 다르면 예외.

    매력도가 다르면 같은 추천에도 반응이 달라진다 (예: 매력도 없는 11/20 데이터 위에서 새
    설정으로 A/B를 돌리는 경우). 메타 파일이 없으면 check_preferences_match가 이미 경고했다.
    """
    if not meta_path.exists():
        return
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = json.load(stream)
    expected = batch_appeal_sigma(meta)
    if not math.isclose(simulator.appeal_sigma, expected, abs_tol=1e-12):
        raise SimulatorUserMismatchError(
            f"시뮬레이터의 상품 매력도 세기(item_appeal.sigma={simulator.appeal_sigma})가 배치 "
            f"데이터를 만들 때({expected})와 다릅니다 ({meta_path}). simulator.yaml의 "
            "item_appeal을 배치 때 값으로 맞추거나 배치 데이터를 다시 만드세요."
        )


def check_users_match(simulator: SyntheticUserSimulator, users: pd.DataFrame) -> None:
    """users의 모든 사용자가 시뮬레이터에 있고 속성이 같은지 확인한다. 다르면 예외."""
    expected = {user.user_id: user for user in simulator.users}
    missing: list[str] = []
    different: dict[str, list[str]] = {}
    for row in users.to_dict("records"):
        user_id = str(row["user_id"])
        user = expected.get(user_id)
        if user is None:
            missing.append(user_id)
            continue
        signup = to_aware_datetime(row["signup_at"], simulator.timezone)
        actual = {
            "age_group": str(row["age_group"]),
            "gender": str(row["gender"]),
            "persona": str(row["persona"]),
            "signup_at": signup,
        }
        wanted = {
            "age_group": user.age_group,
            "gender": user.gender,
            "persona": user.persona.value,
            "signup_at": to_aware_datetime(user.signup_at, simulator.timezone),
        }
        fields = [name for name in COMPARED_FIELDS if actual[name] != wanted[name]]
        if fields:
            different[user_id] = fields

    if missing or different:
        examples = [f"{uid}: {', '.join(fields)}" for uid, fields in list(different.items())]
        raise SimulatorUserMismatchError(
            "시뮬레이터가 시드로 만든 사용자가 users.parquet과 다릅니다 "
            f"(시뮬레이터에 없는 사용자 {len(missing):,}명, 속성이 다른 사용자 "
            f"{len(different):,}명 / 전체 {len(users):,}명). "
            f"없는 사용자 예: {missing[:MAX_EXAMPLES]}, "
            f"다른 사용자 예: {examples[:MAX_EXAMPLES]}. "
            "users.parquet을 만들 때와 같은 시드·simulator.yaml·코드로 실행했는지 확인하고, "
            "다르면 배치 데이터를 다시 만드세요."
        )
    if len(expected) != len(users):
        logger.warning(
            "시뮬레이터 사용자(%s명)가 users.parquet(%s명)보다 많습니다. 앞의 사용자는 모두 같아 "
            "계속 진행합니다.",
            f"{len(expected):,}",
            f"{len(users):,}",
        )

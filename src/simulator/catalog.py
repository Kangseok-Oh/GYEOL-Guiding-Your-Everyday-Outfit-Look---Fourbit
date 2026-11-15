"""시뮬레이터 상품 카탈로그 읽기와 사용자 선호 지문.

배치 로그 생성(scripts/generate_simulator_data_from_respond.py)과 A/B 실험용 시뮬레이터
(src/simulator/factory.py → SyntheticUserSimulator._load_products)가 반드시 같은 카탈로그를
쓰도록 한 곳에 둔다. 사용자 선호(선호 대분류·소분류)는 카탈로그에 있는 분류를 보고 정해지므로,
카탈로그가 다르면 같은 시드라도 선호가 달라진다.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.contracts.schemas import Product

logger = logging.getLogger(__name__)


def load_catalog(path: Path, sim_end: datetime, tz: ZoneInfo) -> list[Product]:
    """시뮬레이션에 쓸 상품 목록을 읽는다.

    - sim_end 이후에 등록됐거나 등록일이 없는 상품은 제외한다 (아직 없는 상품).
    - 등록일 순으로 정렬하고, 중복 product_id는 가장 먼저 등록된 행을 남긴다.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"상품 카탈로그가 없습니다: {path}. 전처리 결과를 "
            "configs/config.yaml의 paths.products 위치에 저장하세요."
        )

    frame = pd.read_parquet(path)
    required = list(Product.model_fields)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path}에 Product 스키마 컬럼이 없습니다: {missing}")

    frame["registered_at"] = pd.to_datetime(frame["registered_at"])
    if frame["registered_at"].dt.tz is None:
        frame["registered_at"] = frame["registered_at"].dt.tz_localize(tz)
    else:
        frame["registered_at"] = frame["registered_at"].dt.tz_convert(tz)

    n_before = len(frame)
    frame = frame[
        frame["registered_at"].notna() & (frame["registered_at"] <= pd.Timestamp(sim_end))
    ].copy()
    if len(frame) < n_before:
        logger.warning(
            "등록일이 없거나 sim_end(%s) 이후인 상품 %s개를 제외했습니다.",
            sim_end.isoformat(),
            f"{n_before - len(frame):,}",
        )
    if frame.empty:
        raise ValueError("시뮬레이션 기준일까지 등록된 상품이 없습니다.")

    frame = frame.sort_values("registered_at", kind="stable")
    frame = frame.drop_duplicates("product_id", keep="first")
    return [Product.model_validate(row) for row in frame[required].to_dict("records")]


def catalog_fingerprint(products: Iterable[Product]) -> str:
    """카탈로그 구성(상품 ID와 분류)의 지문. 순서와 무관하다."""
    lines = sorted(f"{p.product_id}|{p.category_l1}|{p.category_l3}" for p in products)
    return _sha256(lines)


def preferences_fingerprint(preferences: Mapping[str, Mapping[str, Any]]) -> str:
    """사용자별 선호 대분류·소분류의 지문. user_id 순서와 무관하다.

    users.parquet에는 선호가 저장되지 않으므로, 배치가 이 값을 generation_meta.json에 남기고
    A/B 시뮬레이터가 같은 값인지 비교한다.
    """
    lines = sorted(
        f"{user_id}|{pref['category_l1']}|{','.join(sorted(pref['category_l3']))}"
        for user_id, pref in preferences.items()
    )
    return _sha256(lines)


def _sha256(lines: list[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()

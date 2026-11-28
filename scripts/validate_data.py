"""Validate generated data the way a reviewer would (batch log, splits, training data).

Run from the repository root, after the pipeline:
    uv run python -m scripts.generate_simulator_data_from_respond
    uv run python -m scripts.build_splits
    uv run python -m scripts.generate_two_tower_data
    uv run python -m scripts.build_ranking_samples
    uv run python -m scripts.validate_data            # 결과 확인
    uv run python -m scripts.validate_data --strict   # FAIL이 있으면 종료 코드 1

검사 묶음 (각 항목은 PASS / FAIL / WARN / SKIP)
  1. 계약      : users·events가 schemas.User/Event를 지키는지 (컬럼, ID, 타입별 필드, 시각 순서)
  2. 설정 일치 : 설정한 비율·규모가 데이터에 그대로 나오는지
  3. 행동      : 의도한 반응 효과가 "조건을 맞춘 비교"에서 나오는지
                 (사용자 선호, 페르소나 like_cat, 노출 순위, 페르소나별 구매율·비중)
  4. 세션 구조 : 세션 모델이 배울 수 있는 세션인지 (세션당 추천 목록·조회 수),
                 사용자별 방문 빈도가 설정(batch.visit_frequency)대로 다른지
  5. 분할·누수 : meta.json 한 곳의 경계를 모든 데이터가 쓰는지, 구간끼리 시각이 겹치지 않는지
  6. 메타 일관성: generation_meta.json의 숫자가 실제 파일과 같은지

비율은 분자와 분모를 같은 범위로 센다 (예: 노출 대비 구매율 = 추천 노출에서 나온 구매 / 노출).
기준값은 configs/simulator.yaml의 checks, 비율 설정은 configs/에서만 읽는다.
결과는 paths.events와 같은 폴더의 validation_report.json에도 저장한다.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.common.config import get_config, get_path, get_simulator_config
from src.contracts.schemas import Event, RankingSample, SplitMeta, TwoTowerSample, User
from src.simulator.catalog import load_catalog
from src.simulator.factory import batch_appeal_sigma
from src.simulator.generator import SyntheticUserSimulator, to_aware_datetime

LOG = logging.getLogger("validate_data")

# 인기도 비교 구간 (검사 방법의 일부이며 판정 기준값이 아니다)
POPULARITY_BINS = 5  # like_cat 비교에서 인기도를 맞출 구간 수
POPULARITY_TAIL = 0.2  # 인기도 효과 검사에서 비교할 상위·하위 비율

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


@dataclass
class Check:
    section: str
    name: str
    status: str
    detail: str
    values: dict[str, Any] = field(default_factory=dict)


class Report:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(
        self,
        section: str,
        name: str,
        ok: bool | None,
        detail: str,
        warn: bool = False,
        values: dict[str, Any] | None = None,
    ) -> None:
        if ok is None:
            status = SKIP
        elif ok:
            status = PASS
        else:
            status = WARN if warn else FAIL
        self.checks.append(Check(section, name, status, detail, values or {}))

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)


# ------------------------------------------------------------------ helpers
def _clean(record: dict[Any, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_key, value in record.items():
        key = str(raw_key)
        missing = value is None or value is pd.NA or value is pd.NaT
        if missing or (isinstance(value, float) and np.isnan(value)):
            out[key] = None
        elif isinstance(value, np.integer):
            out[key] = int(value)
        else:
            out[key] = value
    if out.get("position") is not None:
        out["position"] = int(out["position"])
    return out


def sample_errors(frame: pd.DataFrame, model: type[BaseModel], n: int) -> list[str]:
    """frame에서 n행을 뽑아 pydantic으로 검증하고 실패한 행의 요약을 돌려준다."""
    errors = []
    sample = frame.sample(n=min(n, len(frame)), random_state=0)
    for record in sample.to_dict("records"):
        try:
            model.model_validate(_clean(record))
        except Exception as exc:  # pydantic ValidationError 등
            errors.append(f"{record}: {str(exc).splitlines()[0]}")
    return errors


def distribution_gap(actual: pd.Series, expected: dict[str, float]) -> dict[str, float]:
    """항목별 (실제 비율 - 설정 비율). 설정 비율은 합으로 나눠 분포로 만든다."""
    total = sum(float(v) for v in expected.values())
    return {
        str(k): round(float(actual.get(k, 0.0)) - float(v) / total, 4) for k, v in expected.items()
    }


def allowed_gap(expected: float, n: int, tol: float) -> float:
    """무작위 배정 비율의 허용 차이.

    설정값(tol)과 표본 오차의 3배(3·sqrt(p(1-p)/n)) 중 큰 값. 사용자 1만 명처럼 표본이 크면
    tol이 그대로 쓰이고, 작은 시험 실행에서 우연한 흔들림을 FAIL로 판정하지 않는다.
    """
    if n <= 0:
        return tol
    return max(tol, 3.0 * float(np.sqrt(expected * (1.0 - expected) / n)))


def event_fingerprint(frame: pd.DataFrame) -> int:
    """(event_id, timestamp) 묶음의 지문. 행 순서와 무관하다."""
    hashes = pd.util.hash_pandas_object(frame[["event_id", "timestamp"]], index=False)
    return int(hashes.sum())


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return value if isinstance(value, dict) else None


# ------------------------------------------------------------------ 1. 계약
def check_contract(
    report: Report,
    users: pd.DataFrame,
    events: pd.DataFrame,
    simulator: SyntheticUserSimulator,
    sample_rows: int,
) -> None:
    sec = "1. 계약"
    report.add(
        sec, "users 컬럼", list(users.columns) == list(User.model_fields), str(list(users.columns))
    )
    report.add(
        sec,
        "events 컬럼",
        list(events.columns) == list(Event.model_fields),
        str(list(events.columns)),
    )
    report.add(
        sec,
        "user_id 중복 없음",
        users["user_id"].is_unique,
        f"{users['user_id'].nunique():,}/{len(users):,}",
    )
    report.add(
        sec,
        "event_id 중복 없음",
        events["event_id"].is_unique,
        f"{events['event_id'].nunique():,}/{len(events):,}",
    )

    errors = sample_errors(users, User, sample_rows) + sample_errors(events, Event, sample_rows)
    report.add(
        sec,
        "pydantic 샘플 검증",
        not errors,
        f"실패 {len(errors)}건" + (f" 예: {errors[0]}" if errors else ""),
    )

    is_search = events["event_type"] == "search"
    is_impression = events["event_type"] == "impression"
    rules = {
        "product_id는 search일 때만 없음": int((is_search != events["product_id"].isna()).sum()),
        "query는 search일 때만 있음": int((is_search != events["query"].notna()).sum()),
        "position은 impression일 때만 있음": int(
            (is_impression != events["position"].notna()).sum()
        ),
    }
    report.add(
        sec, "event_type별 필드 규칙", not any(rules.values()), f"위반 행: {rules}", values=rules
    )

    sessions_per_user = events.groupby("session_id")["user_id"].nunique()
    report.add(
        sec,
        "세션은 한 사용자만",
        bool((sessions_per_user == 1).all()),
        f"여러 사용자 세션 {int((sessions_per_user > 1).sum())}개",
    )

    tz = simulator.timezone
    sim_end = pd.Timestamp(simulator.sim_end())
    signup = users.set_index("user_id")["signup_at"]
    registered = pd.Series(
        {
            p.product_id: pd.Timestamp(to_aware_datetime(p.registered_at, tz))
            for p in simulator.products
        }
    )
    has_product = events["product_id"].notna()
    product_reg = events.loc[has_product, "product_id"].map(registered)
    timing = {
        "sim_end 이후": int((events["timestamp"] > sim_end).sum()),
        "가입 전": int((events["timestamp"] < events["user_id"].map(signup)).sum()),
        "상품 등록 전": int((events.loc[has_product, "timestamp"] < product_reg).sum()),
        "카탈로그에 없는 상품": int(product_reg.isna().sum()),
    }
    report.add(
        sec,
        "시각 순서 (가입·상품 등록 이후, sim_end 이전)",
        not any(timing.values()),
        f"위반 이벤트: {timing}",
        values=timing,
    )


# ------------------------------------------------------------------ 2. 설정 일치
def check_config_match(
    report: Report,
    users: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
    sim_config: dict[str, Any],
    gen_meta: dict[str, Any] | None,
    tol: float,
) -> None:
    sec = "2. 설정 일치"
    customer = sim_config["customer"]
    targets = {
        "페르소나": ("persona", {k: v["ratio"] for k, v in sim_config["personas"].items()}),
        "연령대": ("age_group", customer["age_group_distribution"]),
        "성별": ("gender", customer["gender_distribution"]),
    }
    n_users = len(users)
    for label, (column, expected) in targets.items():
        gaps = distribution_gap(users[column].value_counts(normalize=True), expected)
        total = sum(float(v) for v in expected.values())
        over = {
            k: v
            for k, v in gaps.items()
            if abs(v) > allowed_gap(float(expected[k]) / total, n_users, tol)
        }
        worst = max(abs(v) for v in gaps.values())
        widest = max(allowed_gap(float(v) / total, n_users, tol) for v in expected.values())
        report.add(
            sec,
            f"{label} 비율",
            not over,
            f"최대 차이 {worst:.3f} (허용 최대 {widest:.3f}, 사용자 {n_users:,}명) {gaps}",
            values={"gaps": gaps},
        )

    scale = sim_config["scale"]
    if gen_meta:
        n_users_ok = int(gen_meta["n_users"]) == len(users)
        report.add(
            sec,
            "사용자 수 = generation_meta",
            n_users_ok,
            f"{len(users):,} vs {gen_meta['n_users']:,}",
        )
        report.add(
            sec,
            "이벤트 수 = generation_meta",
            int(gen_meta["n_events"]) == len(events),
            f"{len(events):,} vs {gen_meta['n_events']:,}",
        )
        if int(gen_meta["n_users"]) != int(scale["n_users"]) or int(gen_meta["n_events"]) != int(
            scale["n_events"]
        ):
            report.add(
                sec,
                "규모 = simulator.yaml scale",
                False,
                "배치가 CLI로 규모를 바꿔 실행됨 "
                f"(데이터 {gen_meta['n_users']:,}명·{gen_meta['n_events']:,}건, "
                f"설정 {scale['n_users']:,}명·{scale['n_events']:,}건)",
                warn=True,
            )
        if int(gen_meta.get("seed", config["seed"])) != int(config["seed"]):
            report.add(
                sec,
                "배치 시드 = config.yaml seed",
                False,
                f"배치 {gen_meta['seed']} / config {config['seed']}: A/B 시뮬레이터(config 시드)와 "
                "사용자가 달라집니다",
                warn=True,
            )
        sessions = gen_meta.get("n_sessions_started")
        if sessions:
            actual = gen_meta["n_search_sessions"] / sessions
            expected = float(sim_config["transitions"]["search_session_ratio"])
            allowed = allowed_gap(expected, int(sessions), tol)
            report.add(
                sec,
                "검색 세션 비율",
                abs(actual - expected) <= allowed,
                f"{actual:.3f} vs 설정 {expected} (허용 {allowed:.3f})",
            )
        else:
            report.add(
                sec, "검색 세션 비율", None, "generation_meta에 n_sessions_started 없음 (예전 배치)"
            )
    else:
        report.add(sec, "generation_meta.json", None, "파일 없음: 규모·검색 비율 검사 건너뜀")


# ------------------------------------------------------------------ 3. 행동 / 4. 세션 구조
def impression_frame(events: pd.DataFrame, simulator: SyntheticUserSimulator) -> pd.DataFrame:
    """노출 1건 = 1행. 같은 세션에서 노출 뒤 조회했는지와 비교에 쓸 조건을 붙인다."""
    impressions = events[events["event_type"] == "impression"].copy()
    views = events[events["event_type"] == "view"]
    first_view = views.groupby(["session_id", "product_id"])["timestamp"].min()
    key = pd.MultiIndex.from_frame(impressions[["session_id", "product_id"]])
    view_at = pd.Series(first_view.reindex(key).to_numpy(), index=impressions.index)
    impressions["viewed"] = view_at.notna() & (view_at > impressions["timestamp"])

    l1 = {p.product_id: p.category_l1 for p in simulator.products}
    l3 = {p.product_id: p.category_l3 for p in simulator.products}
    persona = {u.user_id: u.persona.value for u in simulator.users}
    prefs = {u.user_id: simulator.preferences(u.user_id) for u in simulator.users}
    like = {name: b["like_cat"] for name, b in simulator.behaviors.items()}
    uids, pids = impressions["user_id"].to_list(), impressions["product_id"].to_list()
    impressions["persona"] = [persona[u] for u in uids]
    impressions["pref_l1"] = [
        l1[p] == prefs[u]["category_l1"] for u, p in zip(uids, pids, strict=True)
    ]
    impressions["pref_l3"] = [
        l3[p] in prefs[u]["category_l3"] for u, p in zip(uids, pids, strict=True)
    ]
    impressions["like_cat"] = [l3[p] in like[persona[u]] for u, p in zip(uids, pids, strict=True)]
    color = {p.product_id: p.color for p in simulator.products}
    band = {p.product_id: simulator._price_band_of(p.price) for p in simulator.products}
    impressions["pref_price"] = [
        band[p] == prefs[u]["price_band"] for u, p in zip(uids, pids, strict=True)
    ]
    impressions["pref_color"] = [
        color[p] in prefs[u].get("colors", ()) for u, p in zip(uids, pids, strict=True)
    ]

    # like_cat 비교에서 맞춰야 할 다른 점수 조건: 신상품 여부, 페르소나 가격 view 점수
    registered = {p.product_id: simulator._registered_at(p) for p in simulator.products}
    reg_at = pd.to_datetime(pd.Series([registered[p] for p in pids], index=impressions.index))
    age = impressions["timestamp"] - reg_at
    impressions["is_new"] = (
        reg_at.notna() & (age >= pd.Timedelta(0)) & (age <= simulator.new_item_window)
    )
    price = {p.product_id: getattr(p, "price", None) for p in simulator.products}
    impressions["price_view"] = [
        simulator._price_scores(simulator.behaviors[persona[u]], price[p])["view"]
        for u, p in zip(uids, pids, strict=True)
    ]
    # 상품 인기도 점수 s와 그 구간(같은 값이 많으면 구간 수가 줄어든다)
    impressions["popularity"] = [simulator.popularity[p] for p in pids]
    impressions["pop_bin"] = pd.qcut(
        impressions["popularity"], POPULARITY_BINS, labels=False, duplicates="drop"
    )
    return impressions


def stratified_rates(part: pd.DataFrame, flag: str) -> tuple[float, float]:
    """인기도 구간마다 flag 상품과 그 외의 조회율을 구해, flag 상품 수로 가중 평균한다.

    인기도는 상품마다 달라 like_cat 상품과 그 외 상품의 인기도 분포가 다르면 비교가 흐려진다.
    같은 인기도 구간끼리만 비교해 그 차이를 없앤다.
    """
    weights, a_sum, b_sum = 0.0, 0.0, 0.0
    for _, group in part.groupby("pop_bin"):
        yes, no = group[group[flag]], group[~group[flag]]
        if yes.empty or no.empty:
            continue
        w = float(len(yes))
        weights += w
        a_sum += w * float(yes["viewed"].mean())
        b_sum += w * float(no["viewed"].mean())
    if weights == 0:
        return float("nan"), float("nan")
    return a_sum / weights, b_sum / weights


def has_pref_l3_scores(behavior: dict[str, Any]) -> bool:
    return any(behavior[f"pref_l3_{stage}"] > 0 for stage in ("view", "cart", "purchase"))


def check_pref_l3_focus(
    report: Report,
    sec: str,
    purchases: pd.DataFrame,
    impressions: pd.DataFrame,
    simulator: SyntheticUserSimulator,
    min_n: int,
) -> None:
    """pref_l3_score가 있는 페르소나(brand_loyal 등)가 선호 소분류에 집중하는지 확인한다.

    - 구매 중 선호 소분류 비중이 다른 페르소나 평균보다 높다 (검색 구매 포함)
    - 선호 소분류 밖 상품의 조회율이 다른 페르소나보다 낮다
    """
    targets = [n for n, b in simulator.behaviors.items() if has_pref_l3_scores(b)]
    if not targets:
        return
    l3 = {p.product_id: p.category_l3 for p in simulator.products}
    persona = {u.user_id: u.persona.value for u in simulator.users}
    prefs = {u.user_id: simulator.preferences(u.user_id)["category_l3"] for u in simulator.users}
    bought = purchases[["user_id", "product_id"]].copy()
    bought["persona"] = bought["user_id"].map(persona)
    bought["pref_l3"] = [
        l3[p] in prefs[u]
        for u, p in zip(bought["user_id"].to_list(), bought["product_id"].to_list(), strict=True)
    ]
    for name in targets:
        mine, others = bought[bought["persona"] == name], bought[bought["persona"] != name]
        imp_mine = impressions[(impressions["persona"] == name) & ~impressions["pref_l3"]]
        imp_others = impressions[(impressions["persona"] != name) & ~impressions["pref_l3"]]
        if min(len(mine), len(others), len(imp_mine), len(imp_others)) < min_n:
            report.add(sec, f"선호 소분류 집중 ({name})", None, "표본 부족")
            continue
        a, b = float(mine["pref_l3"].mean()), float(others["pref_l3"].mean())
        report.add(
            sec,
            f"선호 소분류 구매 집중 ({name})",
            a > b,
            f"구매 중 선호 소분류 {a:.1%} vs 다른 페르소나 {b:.1%}",
        )
        va, vb = float(imp_mine["viewed"].mean()), float(imp_others["viewed"].mean())
        report.add(
            sec,
            f"선호 소분류 밖 조회 적음 ({name})",
            va < vb,
            f"선호 소분류 밖 노출의 조회율 {va:.3f} vs 다른 페르소나 {vb:.3f}",
        )


def check_popularity_effect(
    report: Report,
    sec: str,
    events: pd.DataFrame,
    impressions: pd.DataFrame,
    simulator: SyntheticUserSimulator,
) -> None:
    """인기도 상위 상품이 하위 상품보다 더 조회·구매되는지 (노출 1건당)."""
    rm = simulator.response_model
    if all(rm[f"popularity_{stage}"] == 0 for stage in ("view", "cart", "purchase")):
        report.add(sec, "인기도 효과", None, "response_model.popularity_* = 0")
        return
    values = impressions["popularity"]
    low, high = values.quantile(POPULARITY_TAIL), values.quantile(1 - POPULARITY_TAIL)
    if low >= high:
        report.add(sec, "인기도 효과", None, "노출 상품의 인기도가 모두 같음 (인기도 파일 확인)")
        return
    top, bottom = impressions[values >= high], impressions[values <= low]
    view_top, view_bottom = float(top["viewed"].mean()), float(bottom["viewed"].mean())
    report.add(
        sec,
        "인기 상위 상품 조회율 > 하위",
        view_top > view_bottom,
        f"상위 {POPULARITY_TAIL:.0%} {view_top:.3f} vs "
        f"하위 {POPULARITY_TAIL:.0%} {view_bottom:.3f}",
    )
    purchased = events.loc[events["event_type"] == "purchase", "product_id"].value_counts()

    def per_impression(part: pd.DataFrame) -> float:
        shown = part["product_id"].value_counts()
        return float(purchased.reindex(shown.index).fillna(0).sum()) / max(len(part), 1)

    buy_top, buy_bottom = per_impression(top), per_impression(bottom)
    report.add(
        sec,
        "인기 상위 상품 노출당 구매 > 하위",
        buy_top > buy_bottom,
        f"{buy_top:.4f} vs {buy_bottom:.4f} (검색 구매 포함)",
    )


def check_behavior(
    report: Report,
    events: pd.DataFrame,
    impressions: pd.DataFrame,
    simulator: SyntheticUserSimulator,
    checks: dict[str, Any],
) -> None:
    sec = "3. 행동"

    def rate(mask: pd.Series) -> float:
        return float(impressions.loc[mask, "viewed"].mean()) if mask.any() else float("nan")

    for level in ("l3", "l1"):
        mask = impressions[f"pref_{level}"]
        pref_rate, other_rate = rate(mask), rate(~mask)
        report.add(
            sec,
            f"사용자 선호 {level} 조회율 > 그 외",
            pref_rate > other_rate,
            f"{pref_rate:.3f} vs {other_rate:.3f}",
        )

    # 선호 색상: 같은 선호 소분류 여부끼리 비교한다 (노출 규칙이 선호 소분류에 몰려 있어서)
    if simulator.response_model["user_pref_color_view"] > 0:
        gaps = []
        for in_l3 in (True, False):
            part = impressions[impressions["pref_l3"] == in_l3]
            colored = part["pref_color"]
            if colored.any() and (~colored).any():
                gaps.append(
                    (
                        "선호 소분류" if in_l3 else "그 외 소분류",
                        float(part.loc[colored, "viewed"].mean()),
                        float(part.loc[~colored, "viewed"].mean()),
                    )
                )
        report.add(
            sec,
            "선호 색상 조회율 > 그 외",
            bool(gaps) and all(a > b for _, a, b in gaps),
            ", ".join(f"{name} {a:.3f} vs {b:.3f}" for name, a, b in gaps) or "비교할 노출 없음",
        )
    else:
        report.add(sec, "선호 색상 효과", None, "response_model.user_pref_color_view = 0")

    if simulator.response_model["user_pref_price_view"] > 0:
        mask = impressions["pref_price"]
        a, b = rate(mask), rate(~mask)
        report.add(sec, "선호 가격대 조회율 > 그 외", a > b, f"{a:.3f} vs {b:.3f}")
    else:
        report.add(sec, "선호 가격대 효과", None, "response_model.user_pref_price_view = 0")
    # 페르소나 가격 점수와 어긋나는 선호 가격대가 없어야 한다
    # (예: 싼 것을 좋아하는 페르소나에 비싼 가격대)
    wrong = [
        u.user_id
        for u in simulator.users
        if simulator.preferences(u.user_id)["price_band"]
        not in simulator._persona_price_bands[u.persona.value]
    ]
    report.add(
        sec,
        "선호 가격대가 페르소나 가격 성향과 맞음",
        not wrong,
        f"어긋난 사용자 {len(wrong)}명"
        + "".join(
            f", {name}: 가격대 {bands}"
            for name, bands in simulator._persona_price_bands.items()
            if len(bands) < simulator.n_price_bands
        ),
    )

    # like_cat 효과: like_cat 말고 view 점수에 영향을 주는 조건을 모두 같게 맞춘 뒤 비교한다.
    # (사용자 선호 대분류·소분류 밖, 신상품 아님, 가격 view 점수 0, 같은 인기도 구간.
    #  순위는 노출 때 섞여 있다)
    # 소분류 이름은 여러 대분류에 있을 수 있어서, 선호 대분류 밖이어도 선호 소분류 점수를 받는
    # 상품이 있다. 이 조건을 맞추지 않으면 like_cat_score가 작은 페르소나는 결과가 뒤집힐 수 있다.
    neutral = impressions[
        ~impressions["pref_l1"]
        & ~impressions["pref_l3"]
        & ~impressions["is_new"]
        & (impressions["price_view"] == 0)
    ]
    raw_pool = impressions[~impressions["pref_l1"]]
    min_n = 200
    for name, behavior in simulator.behaviors.items():
        part = neutral[neutral["persona"] == name]
        liked, other = part[part["like_cat"]], part[~part["like_cat"]]
        if not behavior["like_cat"] or behavior["like_cat_score"] == 0:
            # 고정 like_cat 대신 사용자 선호 소분류를 따르는 페르소나는 '선호 소분류 집중'에서 본다
            if not has_pref_l3_scores(behavior):
                report.add(
                    sec, f"like_cat 효과 ({name})", None, "like_cat 또는 like_cat_score 없음"
                )
            continue
        if len(liked) < min_n or len(other) < min_n:
            report.add(
                sec,
                f"like_cat 효과 ({name})",
                None,
                f"표본 부족 (like_cat {len(liked)}, 그 외 {len(other)})",
            )
            continue
        a, b = stratified_rates(part, "like_cat")
        raw = raw_pool[raw_pool["persona"] == name]
        raw_a = float(raw.loc[raw["like_cat"], "viewed"].mean())
        raw_b = float(raw.loc[~raw["like_cat"], "viewed"].mean())
        expect_higher = behavior["like_cat_score"] > 0
        report.add(
            sec,
            f"like_cat 효과 ({name})",
            (a > b) == expect_higher,
            f"조건 맞춤 like_cat {a:.3f} vs 그 외 {b:.3f} (n={len(liked):,}/{len(other):,}, "
            f"score {behavior['like_cat_score']:+}) | 참고: 선호 대분류 밖 전체 "
            f"{raw_a:.3f} vs {raw_b:.3f}",
        )

    check_popularity_effect(report, sec, events, impressions, simulator)

    if simulator.position_eta > 0:
        by_pos = impressions.groupby("position")["viewed"].mean()
        corr = float(np.corrcoef(by_pos.index.to_numpy(dtype=float), by_pos.to_numpy())[0, 1])
        ok = by_pos.iloc[0] > by_pos.iloc[-1] and corr < 0
        report.add(
            sec,
            "순위가 높을수록 조회율 높음",
            bool(ok),
            f"1위 {by_pos.iloc[0]:.3f} → {int(by_pos.index[-1])}위 {by_pos.iloc[-1]:.3f}, "
            f"상관 {corr:.2f}",
        )
    else:
        report.add(sec, "순위 효과", None, "position_eta = 0")

    # 구매율·비중: 추천 노출에서 나온 구매만 (같은 세션에서 노출 뒤 같은 상품 구매)
    purchases = events[events["event_type"] == "purchase"]
    first_imp = impressions.groupby(["session_id", "product_id"])["timestamp"].min()
    pkey = pd.MultiIndex.from_frame(purchases[["session_id", "product_id"]])
    imp_at = pd.Series(first_imp.reindex(pkey).to_numpy(), index=purchases.index)
    from_rec = imp_at.notna() & (purchases["timestamp"] > imp_at)
    persona = {u.user_id: u.persona.value for u in simulator.users}
    rec_by_persona = purchases.loc[from_rec, "user_id"].map(persona).value_counts()
    imp_by_persona = impressions["persona"].value_counts()
    rates = {
        str(k): round(float(rec_by_persona.get(k, 0) / v), 4) for k, v in imp_by_persona.items()
    }
    total = int(rec_by_persona.sum())
    shares = {
        str(k): round(float(rec_by_persona.get(k, 0) / total), 4) if total else 0.0
        for k in imp_by_persona.index
    }
    low, high = (float(x) for x in checks["persona_purchase_rate_range"])

    def outside(name: str, value: float) -> bool:
        # 노출 수가 적으면 우연한 흔들림(표본 오차 3배)까지는 범위 안으로 본다
        margin = 3.0 * float(np.sqrt(value * (1.0 - value) / max(1, int(imp_by_persona[name]))))
        return not low - margin <= value <= high + margin

    out = {k: v for k, v in rates.items() if outside(k, v)}
    report.add(
        sec,
        f"페르소나별 노출 대비 추천 구매율 {low:.0%}~{high:.0%}",
        not out,
        f"{rates}" + (f" 벗어남 {out}" if out else ""),
        values={"rates": rates},
    )
    max_share = float(checks["max_persona_purchase_share"])
    top = max(shares.items(), key=lambda x: x[1])
    report.add(
        sec,
        f"한 페르소나 구매 비중 ≤ {max_share:.0%}",
        top[1] <= max_share,
        f"최대 {top[0]} {top[1]:.1%} {shares}",
        values={"shares": shares},
    )
    check_pref_l3_focus(report, sec, purchases, impressions, simulator, min_n)

    search_share = float((~from_rec).mean()) if len(purchases) else 0.0
    report.add(
        sec,
        "검색 등 추천 외 구매 (참고)",
        True,
        f"{int((~from_rec).sum()):,}건, 전체 구매의 {search_share:.1%} (구매율 분자에서 제외)",
    )


def check_visits(
    report: Report, events: pd.DataFrame, users: pd.DataFrame, sim_config: dict[str, Any]
) -> None:
    """사용자별 방문(세션) 수 분포와 페르소나별 방문 빈도 순서."""
    sec = "4. 세션 구조"
    visit = (sim_config.get("batch") or {}).get("visit_frequency")
    per_user = events.groupby("user_id")["session_id"].nunique()
    per_user = per_user.reindex(users["user_id"], fill_value=0)
    visited = per_user[per_user > 0]
    report.add(
        sec,
        "방문 수 분포 (참고)",
        True,
        f"사용자 {len(per_user):,}명 중 {len(visited):,}명 방문 "
        f"({len(visited) / len(per_user):.0%}), "
        f"방문자당 세션 중앙값 {visited.median():.0f}, 상위 10% {visited.quantile(0.9):.0f}, "
        f"최대 {visited.max()}",
    )
    if not isinstance(visit, dict):
        report.add(sec, "페르소나별 방문 빈도", None, "batch.visit_frequency 설정 없음")
        return
    persona = users.set_index("user_id")["persona"].astype(str)
    observed = per_user.groupby(persona.reindex(per_user.index)).mean()
    expected = pd.Series({str(k): float(v) for k, v in visit["persona_mean"].items()})
    common = observed.index.intersection(expected.index)
    corr = float(observed[common].rank().corr(expected[common].rank()))
    report.add(
        sec,
        "페르소나별 방문 빈도 순서 = 설정",
        bool(corr > 0.5),
        f"순위 상관 {corr:.2f}, 사용자당 평균 세션 "
        + str({k: round(float(v), 2) for k, v in observed[common].sort_values().items()}),
    )


def check_sessions(report: Report, events: pd.DataFrame, checks: dict[str, Any]) -> None:
    sec = "4. 세션 구조"
    imp = events[events["event_type"] == "impression"]
    lists = imp[imp["position"] == 1].groupby("session_id").size()
    lists = lists.reindex(events["session_id"].unique(), fill_value=0)
    views = events[events["event_type"] == "view"].groupby("session_id").size()
    views = views.reindex(events["session_id"].unique(), fill_value=0)
    min_lists = float(checks["min_lists_per_session"])
    max_low = float(checks["max_low_view_session_share"])
    report.add(
        sec,
        f"세션당 추천 목록 평균 ≥ {min_lists}",
        lists.mean() >= min_lists,
        f"평균 {lists.mean():.2f}, 2개 이상 세션 {(lists >= 2).mean():.1%}",
    )
    low = float((views <= 1).mean())
    report.add(
        sec,
        f"조회 1번 이하 세션 ≤ {max_low:.0%}",
        low <= max_low,
        f"{low:.1%} (세션당 조회 평균 {views.mean():.2f})",
    )


# ------------------------------------------------------------------ 5. 분할·누수
def check_splits(
    report: Report,
    events: pd.DataFrame,
    config: dict[str, Any],
    splits_dir: Path,
    tol: float,
    sample_rows: int,
) -> None:
    sec = "5. 분할·누수"
    raw = read_json(splits_dir / "meta.json")
    if raw is None:
        report.add(sec, "meta.json", None, f"{splits_dir / 'meta.json'} 없음: 분할 검사 건너뜀")
        return
    try:
        meta = SplitMeta.model_validate(raw)
    except Exception as exc:
        report.add(sec, "meta.json = SplitMeta", False, str(exc).splitlines()[0])
        return
    report.add(
        sec, "meta.json = SplitMeta", True, f"train < {meta.train_end} <= valid < {meta.valid_end}"
    )
    train_end, valid_end = pd.Timestamp(meta.train_end), pd.Timestamp(meta.valid_end)

    def in_range(ts: pd.Series, name: str) -> tuple[bool, str]:
        lo, hi = {
            "train": (None, train_end),
            "valid": (train_end, valid_end),
            "test": (valid_end, None),
        }[name]
        bad = pd.Series(False, index=ts.index)
        if lo is not None:
            bad |= ts < lo
        if hi is not None:
            bad |= ts >= hi
        return not bad.any(), f"구간 밖 {int(bad.sum())}행"

    split_cfg = config["data"]["split"]
    counts = {}
    split_keys = []
    for name in ("train", "valid", "test"):
        path = splits_dir / f"{name}.parquet"
        if not path.exists():
            report.add(sec, f"{name}.parquet", False, "파일 없음")
            continue
        part = pd.read_parquet(path, columns=["event_id", "timestamp"])
        split_keys.append(part)
        counts[name] = len(part)
        ok, detail = in_range(part["timestamp"], name)
        report.add(sec, f"{name}.parquet 시각이 구간 안", ok, detail)
    if len(counts) == 3:
        n = {"train": meta.n_train, "valid": meta.n_valid, "test": meta.n_test}
        report.add(sec, "행 수 = meta.json n_*", counts == n, f"파일 {counts} / meta {n}")
        report.add(
            sec,
            "세 구간 합 = 전체 이벤트",
            sum(counts.values()) == len(events),
            f"{sum(counts.values()):,} vs {len(events):,}",
        )
        # 행 수가 같아도 배치를 다시 돌린 뒤 분할을 안 했으면 내용이 다르다 → 이벤트 단위로 비교
        joined = pd.concat(split_keys, ignore_index=True)
        fresh = len(joined) == len(events) and event_fingerprint(joined) == event_fingerprint(
            events
        )
        report.add(
            sec,
            "분할 파일이 지금 events.parquet으로 만든 것",
            fresh,
            "일치" if fresh else "다름: 배치를 다시 만든 뒤 build_splits부터 다시 실행하세요",
        )
        total = sum(counts.values())
        gaps = {k: round(counts[k] / total - float(split_cfg[k]), 4) for k in counts}
        report.add(
            sec, "분할 비율 = data.split", max(abs(v) for v in gaps.values()) <= tol, f"차이 {gaps}"
        )

    # Two-Tower
    tt_meta = read_json(splits_dir / "two_tower_meta.json")
    if tt_meta:
        same = (
            pd.Timestamp(tt_meta["train_end"]) == train_end
            and pd.Timestamp(tt_meta["valid_end"]) == valid_end
        )
        report.add(
            sec,
            "Two-Tower 경계 = meta.json",
            same,
            f"{tt_meta['train_end']} / {tt_meta['valid_end']}",
        )
    ratio = int(config["data"]["negative_sampling"]["two_tower_ratio"])
    for name in ("train", "valid", "test"):
        path = splits_dir / f"two_tower_{name}.parquet"
        if not path.exists():
            report.add(sec, f"two_tower_{name}", None, "파일 없음")
            continue
        frame = pd.read_parquet(path)
        ok, detail = in_range(frame["timestamp"], name)
        report.add(sec, f"two_tower_{name} 시각이 구간 안", ok, detail)
        pos = int((frame["label"] == 1).sum())
        neg_per_pos = (len(frame) - pos) / pos if pos else 0.0
        report.add(
            sec,
            f"two_tower_{name} 음성:양성 = 약 {ratio}:1",
            abs(neg_per_pos - ratio) <= ratio * tol * 5,
            f"{neg_per_pos:.2f}:1",
        )
        errs = sample_errors(frame, TwoTowerSample, sample_rows)
        report.add(sec, f"two_tower_{name} = TwoTowerSample", not errs, f"실패 {len(errs)}건")

    # 랭킹
    rk_meta = read_json(splits_dir / "ranking_meta.json")
    if rk_meta:
        same = (
            pd.Timestamp(rk_meta["train_end"]) == train_end
            and pd.Timestamp(rk_meta["valid_end"]) == valid_end
        )
        report.add(
            sec, "랭킹 경계 = meta.json", same, f"{rk_meta['train_end']} / {rk_meta['valid_end']}"
        )
    for name in ("train", "valid"):
        path = splits_dir / f"ranking_{name}.parquet"
        if not path.exists():
            report.add(sec, f"ranking_{name}", None, "파일 없음")
            continue
        frame = pd.read_parquet(path)
        ok, detail = in_range(frame["timestamp"], name)
        report.add(sec, f"ranking_{name} 시각이 구간 안", ok, detail)
        errs = sample_errors(frame, RankingSample, sample_rows)
        report.add(sec, f"ranking_{name} = RankingSample", not errs, f"실패 {len(errs)}건")


# ------------------------------------------------------------------ 6. 메타 일관성
def check_meta(
    report: Report,
    events: pd.DataFrame,
    gen_meta: dict[str, Any] | None,
    simulator: SyntheticUserSimulator,
) -> None:
    sec = "6. 메타 일관성"
    if not gen_meta:
        report.add(sec, "generation_meta.json", None, "파일 없음")
        return
    actual = {str(k): int(v) for k, v in events["event_type"].value_counts().items()}
    report.add(
        sec,
        "event_type_counts = 실제",
        actual == gen_meta.get("event_type_counts"),
        f"실제 {actual}",
    )
    fp = gen_meta.get("preferences_fingerprint")
    if fp:
        same = simulator.preferences_fingerprint(int(gen_meta["n_users"])) == fp
        report.add(
            sec, "사용자 선호 = 배치 때 (A/B 시뮬레이터와 같은 선호)", same, "선호 지문 비교"
        )
    else:
        report.add(sec, "사용자 선호 지문", None, "예전 배치라 지문 없음")
    pop_fp = gen_meta.get("popularity_fingerprint")
    if pop_fp:
        report.add(
            sec,
            "상품 인기도 = 배치 때",
            simulator.popularity_fingerprint() == pop_fp,
            "인기도 지문 비교 (popularity 설정·파일이 배치 뒤 바뀌었으면 FAIL)",
        )
    else:
        report.add(sec, "상품 인기도 지문", None, "예전 배치라 지문 없음")
    batch_sigma = batch_appeal_sigma(gen_meta)
    report.add(
        sec,
        "상품 매력도 세기 = 배치 때",
        math.isclose(simulator.appeal_sigma, batch_sigma, abs_tol=1e-12),
        f"item_appeal.sigma 지금 {simulator.appeal_sigma}, 배치 {batch_sigma} (기록 없으면 0)",
    )


# ------------------------------------------------------------------ main
def print_report(report: Report) -> None:
    # Windows 콘솔(cp949)에서도 깨지지 않게 ASCII 표시만 쓴다
    mark = {PASS: "[ OK ]", FAIL: "[FAIL]", WARN: "[WARN]", SKIP: "[SKIP]"}
    section = None
    for c in report.checks:
        if c.section != section:
            section = c.section
            print(f"\n■ {section}")
        print(f"  {mark[c.status]} {c.name}: {c.detail}")
    print(
        f"\n합계: PASS {report.count(PASS)}, FAIL {report.count(FAIL)}, "
        f"WARN {report.count(WARN)}, SKIP {report.count(SKIP)}"
    )


def use_safe_console() -> None:
    """콘솔 인코딩(Windows cp949 등)이 못 쓰는 글자가 있어도 멈추지 않고 ?로 바꿔 출력한다."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def rebuild_batch_simulator(
    config: dict[str, Any],
    sim_config: dict[str, Any],
    gen_meta: dict[str, Any] | None,
    n_users_fallback: int,
) -> SyntheticUserSimulator:
    """배치를 만들 때와 같은 시뮬레이터를 다시 만든다 (사용자 선호 복원용).

    사용자 선호는 users.parquet에 없으므로 배치와 같은 방식으로 시뮬레이터를 다시 만든다.
    배치가 실제로 쓴 시드·사용자 수로 복원한다 (CLI로 바꿔 실행했을 수 있다).
    """
    rebuild_config = copy.deepcopy(sim_config)
    rebuild_config["scale"]["n_users"] = (
        int(gen_meta["n_users"]) if gen_meta else int(n_users_fallback)
    )
    batch_config = copy.deepcopy(config)
    if gen_meta and "seed" in gen_meta:
        batch_config["seed"] = int(gen_meta["seed"])
    tz = ZoneInfo(sim_config["date"]["timezone"])
    sim_end = to_aware_datetime(sim_config["date"]["sim_date"], tz)
    return SyntheticUserSimulator(
        config=batch_config,
        simulator_config=rebuild_config,
        products=load_catalog(get_path("products", config), sim_end, tz),
        id_namespace="batch",
    )


def main() -> int:
    use_safe_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="FAIL이 있으면 종료 코드 1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    config = get_config()
    sim_config = get_simulator_config()
    checks = sim_config["checks"]
    tol = float(checks["ratio_tolerance"])
    sample_rows = int(checks["sample_rows"])
    events_path = get_path("events", config)
    users = pd.read_parquet(get_path("users", config))
    events = pd.read_parquet(events_path)
    gen_meta = read_json(events_path.parent / "generation_meta.json")

    simulator = rebuild_batch_simulator(config, sim_config, gen_meta, len(users))

    report = Report()
    check_contract(report, users, events, simulator, sample_rows)
    check_config_match(report, users, events, config, sim_config, gen_meta, tol)
    impressions = impression_frame(events, simulator)
    check_behavior(report, events, impressions, simulator, checks)
    check_sessions(report, events, checks)
    check_visits(report, events, users, sim_config)
    check_splits(report, events, config, get_path("splits_dir", config), tol, sample_rows)
    check_meta(report, events, gen_meta, simulator)

    print_report(report)
    out_path = events_path.parent / "validation_report.json"
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(
            [asdict(c) for c in report.checks], stream, ensure_ascii=False, indent=2, default=str
        )
    os.replace(tmp, out_path)
    print(f"결과 저장: {out_path}")
    return 1 if args.strict and report.count(FAIL) else 0


if __name__ == "__main__":
    sys.exit(main())

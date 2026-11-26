"""Generate synthetic users and simulator-response events (batch log).

Run from the repository root:
    uv run python -m scripts.generate_simulator_data_from_respond

This batch writer delegates ALL customer-response behavior to
SyntheticUserSimulator.respond() / respond_to_search(). It does not duplicate
funnel probabilities.

세션 단위로 생성한다 (GRU 등 세션 모델이 세션 안의 클릭 순서를 배울 수 있게).
- 세션 시작 시각만 무작위로 뽑고, 한 세션에서 simulator.yaml batch.calls_per_session만큼
  호출한다. 다음 호출은 직전 응답의 마지막 이벤트 batch.call_gap_minutes 뒤이므로
  시뮬레이터가 같은 세션으로 잇는다 (session_timeout_minutes 안).
- 세션의 첫 호출은 transitions.search_session_ratio 확률로 검색(respond_to_search),
  나머지는 추천(respond)이다. 같은 세션에서는 이미 노출한 상품을 다시 노출하지 않는다.
- 추천 목록 길이: configs/config.yaml의 recommendation.default_top_n

경로·시드·규모·비율은 configs/에서만 읽는다 (CLI 인자는 규모·시드를 덮어쓸 때만).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from src.common.config import get_config, get_path, get_simulator_config
from src.common.seed import make_rng
from src.contracts.schemas import Event, Product, User
from src.simulator.catalog import catalog_fingerprint, load_catalog
from src.simulator.generator import SyntheticUserSimulator, to_aware_datetime

LOG = logging.getLogger("generate_simulator_data")

# parquet에 나눠 쓰는 행 수 (메모리 사용량만 바꾸고 결과에는 영향이 없다)
WRITE_BATCH_ROWS = 50_000

Pool = tuple[list[Product], np.ndarray]  # (등록 시각 순 상품, 등록 시각 datetime64)
EMPTY_POOL: Pool = ([], np.empty(0, dtype="datetime64[ns]"))


def to_local_naive64(value: Any, tz: ZoneInfo) -> np.datetime64:
    """tz 기준 벽시계 시각의 datetime64 (풀 정렬·비교용)."""
    return np.datetime64(to_aware_datetime(value, tz).replace(tzinfo=None), "ns")


# -------------------------------------------------------------- products
def prepare_pool(products: list[Product], tz: ZoneInfo) -> Pool:
    if not products:
        return EMPTY_POOL
    dates = np.array([to_local_naive64(p.registered_at, tz) for p in products])
    order = np.argsort(dates, kind="stable")
    return [products[i] for i in order], dates[order]


def available_count(pool: Pool, at: np.datetime64) -> int:
    return int(np.searchsorted(pool[1], at, side="right"))


def build_pools(simulator: SyntheticUserSimulator, tz: ZoneInfo):
    """카테고리/페르소나 풀을 한 번만 정렬해 둔다."""
    l3_cache = {c: prepare_pool(items, tz) for c, items in simulator.by_l3.items()}
    l1_cache = {c: prepare_pool(items, tz) for c, items in simulator.by_l1.items()}
    like_cache = {
        persona: prepare_pool(items, tz) for persona, items in simulator.like_products.items()
    }

    per_user: dict[str, dict[str, Any]] = {}
    for user in simulator.users:
        pref = simulator.preferences(user.user_id)
        l3_names = sorted(c for c in pref["category_l3"] if c in l3_cache)
        per_user[user.user_id] = {
            "l3_names": l3_names,
            "l3": [l3_cache[c] for c in l3_names],
            "l1": l1_cache.get(pref["category_l1"], EMPTY_POOL),
            "like": like_cache.get(user.persona.value, EMPTY_POOL),
        }
    return per_user, l3_cache, prepare_pool(simulator.products, tz)


def sample_from_groups(
    groups: list[Pool],
    at: np.datetime64,
    n: int,
    rng: np.random.Generator,
    exclude: set[str],
) -> list[str]:
    """여러 풀을 이어 붙인 것처럼 보고, at까지 등록된 상품 중 n개를 중복 없이 뽑는다."""
    if n <= 0:
        return []
    counts = [available_count(pool, at) for pool in groups]
    total = sum(counts)
    if total == 0:
        return []
    # exclude와 겹칠 수 있으므로 여유 있게 뽑은 뒤 걸러낸다.
    take = min(total, n + len(exclude))
    ranks = rng.choice(total, size=take, replace=False)
    selected: list[str] = []
    seen = set(exclude)
    for rank in ranks:
        remaining = int(rank)
        for (items, _), count in zip(groups, counts, strict=True):
            if remaining < count:
                pid = items[remaining].product_id
                if pid not in seen:
                    seen.add(pid)
                    selected.append(pid)
                break
            remaining -= count
        if len(selected) >= n:
            break
    return selected


def choose_recommendations(
    pools: dict[str, Any],
    all_pool: Pool,
    at: np.datetime64,
    rng: np.random.Generator,
    k: int,
    like_exposure: float,
    random_exposure: float,
    exclude: set[str] | None = None,
) -> list[str]:
    """
    로그 생성용 임시 노출 규칙. 이미 등록된 상품 중 k개를 중복 없이 고른다.
    (팀 추천 모델이 아니라, 학습 로그를 만들기 위해 무엇을 보여 줄지 정하는 규칙)

    슬롯을 세 갈래로 나눈다 (다항 분포로 슬롯 수 결정):
    - like_exposure   (transitions.like_cat_exposure): 페르소나 like_cat 상품
    - random_exposure (transitions.random_exposure)  : 카탈로그 전체에서 무작위
    - 나머지                                         : 유저 선호 l3 -> 선호 l1 -> 전체
    한 풀에 상품이 모자라면 선호 -> 전체 순으로 채워 가능한 한 k개를 맞춘다.
    exclude(같은 세션에서 이미 노출한 상품)는 다시 고르지 않는다.
    """
    shown = set(exclude or ())
    preferred_share = max(0.0, 1.0 - like_exposure - random_exposure)
    n_like, n_random, n_preferred = (
        int(n) for n in rng.multinomial(k, [like_exposure, random_exposure, preferred_share])
    )

    selected = sample_from_groups([pools["like"]], at, n_like, rng, exclude=shown)
    selected += sample_from_groups([all_pool], at, n_random, rng, exclude=shown | set(selected))

    # 선호 슬롯 + 앞에서 못 채운 슬롯: 선호 l3 -> 선호 l1 순으로 후보가 있는 첫 풀
    for groups in (pools["l3"], [pools["l1"]]):
        rest = k - len(selected)
        if rest <= 0:
            break
        if sum(available_count(pool, at) for pool in groups) == 0:
            continue
        selected += sample_from_groups(groups, at, rest, rng, exclude=shown | set(selected))
        break

    # 그래도 모자라면 전체에서 채운다
    rest = k - len(selected)
    if rest > 0:
        selected += sample_from_groups([all_pool], at, rest, rng, exclude=shown | set(selected))

    # 갈래별 상품이 특정 순위에 몰리지 않도록 순서를 섞는다 (position = 노출 순위)
    return [selected[i] for i in rng.permutation(len(selected))]


def choose_search(
    pools: dict[str, Any],
    l3_cache: dict[str, Pool],
    at: np.datetime64,
    rng: np.random.Generator,
    k: int,
) -> tuple[str, list[str]] | None:
    """선호 l3 중 at까지 상품이 있는 카테고리를 검색어로 고르고 결과 k개를 뽑는다."""
    names = [c for c in pools["l3_names"] if available_count(l3_cache[c], at) > 0]
    if not names:
        return None
    query = names[int(rng.integers(0, len(names)))]
    results = sample_from_groups([l3_cache[query]], at, k, rng, exclude=set())
    return query, results


def random_event_time(
    lower: datetime,
    upper: datetime,
    rng: np.random.Generator,
) -> datetime:
    """[lower, upper] 사이 균등 시각. lower > upper면 upper."""
    if lower > upper:
        lower = upper
    seconds = int((upper - lower).total_seconds())
    offset = int(rng.integers(0, seconds + 1)) if seconds > 0 else 0
    return lower + timedelta(seconds=offset)


# -------------------------------------------------------------- parquet
KNOWN_EVENT_TYPES = {
    "event_id": pa.string(),
    "user_id": pa.string(),
    "session_id": pa.string(),
    "event_type": pa.string(),
    "product_id": pa.string(),
    "query": pa.string(),
    "position": pa.int32(),
}


def event_record(row: BaseModel) -> dict[str, Any]:
    """pydantic 행(Event/User)을 dict로 바꾸고 Enum은 값 문자열로 바꾼다."""
    record = row.model_dump(mode="python")
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in record.items()}


def build_event_schema(first_frame: pd.DataFrame, tz: ZoneInfo) -> pa.Schema:
    """Event 필드 순서대로 고정 스키마를 만든다. 알려지지 않은 필드는 첫 배치로 추론."""
    inferred = pa.Table.from_pandas(first_frame, preserve_index=False).schema
    fields = []
    for name in Event.model_fields:
        if name == "timestamp":
            typ = pa.timestamp("us", tz=str(tz))
        elif name in KNOWN_EVENT_TYPES:
            typ = KNOWN_EVENT_TYPES[name]
        else:
            typ = inferred.field(name).type
            if pa.types.is_null(typ):
                typ = pa.string()
        fields.append(pa.field(name, typ, nullable=True))
    return pa.schema(fields)


def session_settings(sim_config: dict[str, Any]) -> dict[str, int]:
    """simulator.yaml batch 설정 (세션당 호출 수, 호출 간격)."""
    batch = sim_config.get("batch")
    if not isinstance(batch, dict):
        raise ValueError(
            "simulator.yaml에 batch 설정이 필요합니다 (calls_per_session, call_gap_minutes)."
        )
    calls, gap = batch["calls_per_session"], batch["call_gap_minutes"]
    out = {
        "calls_min": int(calls["min"]),
        "calls_max": int(calls["max"]),
        "gap_min": int(gap["min"]),
        "gap_max": int(gap["max"]),
    }
    if not 1 <= out["calls_min"] <= out["calls_max"]:
        raise ValueError(f"batch.calls_per_session 범위가 잘못되었습니다: {calls}")
    if not 0 <= out["gap_min"] <= out["gap_max"]:
        raise ValueError(f"batch.call_gap_minutes 범위가 잘못되었습니다: {gap}")
    timeout = int(sim_config["session_timeout_minutes"])
    if out["gap_max"] >= timeout:
        raise ValueError(
            f"batch.call_gap_minutes.max({out['gap_max']})는 session_timeout_minutes({timeout})"
            "보다 작아야 같은 세션으로 이어집니다."
        )
    return out


def visit_settings(sim_config: dict[str, Any]) -> dict[str, Any]:
    """simulator.yaml batch.visit_frequency (사용자별 방문 빈도)."""
    visit = (sim_config.get("batch") or {}).get("visit_frequency")
    if not isinstance(visit, dict):
        raise ValueError(
            "simulator.yaml에 batch.visit_frequency 설정이 필요합니다 (gamma_shape, persona_mean)."
        )
    shape = float(visit["gamma_shape"])
    if not shape > 0:
        raise ValueError(f"batch.visit_frequency.gamma_shape는 0보다 커야 합니다: {shape}")
    persona_mean = {str(k): float(v) for k, v in dict(visit["persona_mean"]).items()}
    personas = set(sim_config["personas"])
    if set(persona_mean) != personas:
        raise ValueError(
            "batch.visit_frequency.persona_mean에 모든 페르소나가 정확히 있어야 합니다: "
            f"빠짐 {sorted(personas - set(persona_mean))}, "
            f"없는 이름 {sorted(set(persona_mean) - personas)}"
        )
    bad = {k: v for k, v in persona_mean.items() if not v > 0}
    if bad:
        raise ValueError(f"batch.visit_frequency.persona_mean은 0보다 커야 합니다: {bad}")
    return {"gamma_shape": shape, "persona_mean": persona_mean}


def visit_weights(users: list[Any], visit: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """사용자별 방문 가중치 = 페르소나 평균 × Gamma(shape, scale=1/shape) (평균 1)."""
    shape = visit["gamma_shape"]
    noise = rng.gamma(shape, 1.0 / shape, size=len(users))
    mean = np.array([visit["persona_mean"][u.persona.value] for u in users], dtype=np.float64)
    return mean * noise


def write_events_stream(
    simulator: SyntheticUserSimulator,
    n_events: int,
    sim_end: datetime,
    output_path: Path,
    rng: np.random.Generator,
    recommendation_k: int,
    session: dict[str, int],
    visit: dict[str, Any],
) -> dict[str, Any]:
    """Call respond()/respond_to_search() and stream exactly n_events to Parquet.

    Returns generation statistics for generation_meta.json.
    """
    if n_events < 1:
        raise ValueError("n_events는 1 이상이어야 합니다.")

    users = simulator.users
    if not users:
        raise ValueError("생성된 사용자가 없습니다.")

    tz = simulator.timezone
    like_exposure = simulator.transitions["like_cat_exposure"]
    random_exposure = simulator.transitions["random_exposure"]
    search_ratio = simulator.transitions["search_session_ratio"]

    user_pools, l3_cache, all_pool = build_pools(simulator, tz)
    first_product_at = to_aware_datetime(all_pool[0][0].registered_at, tz)
    # 반응 이벤트가 sim_end를 넘지 않도록 요청 시각 상한을 당긴다.
    latest_request = sim_end - simulator.max_response_span(recommendation_k)
    if latest_request < first_product_at:
        raise ValueError(
            "첫 상품 등록일과 sim_end 사이가 너무 짧아 이벤트를 만들 수 없습니다: "
            f"{first_product_at} ~ {latest_request}"
        )

    # 가입이 너무 늦어(sim_end 직전) 이벤트를 만들 시간이 없는 유저는 건너뛴다.
    active_users = [
        u
        for u in users
        if max(to_aware_datetime(u.signup_at, tz), first_product_at) <= latest_request
    ]
    if not active_users:
        raise ValueError("이벤트를 만들 수 있는 사용자가 없습니다 (모두 sim_end 직전 가입).")
    skipped_users = len(users) - len(active_users)
    if skipped_users:
        LOG.warning(
            "sim_end 직전 가입으로 이벤트가 없는 사용자 %s명을 건너뜁니다.",
            f"{skipped_users:,}",
        )
    users = active_users
    # 세션마다 방문할 사용자를 방문 가중치에 비례해 뽑는다. 자주 오는 사용자와 드물게 오는
    # 사용자가 생기고, 가중치가 작은 사용자는 한 번도 오지 않을 수 있다 (가입만 한 사용자).
    weights = visit_weights(users, visit, rng)
    cumulative = np.cumsum(weights)
    sessions_by_user = np.zeros(len(users), dtype=np.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    buffer: list[dict[str, Any]] = []
    written = 0
    calls = 0
    search_calls = 0
    sessions = 0
    started = time.perf_counter()

    def flush() -> None:
        nonlocal writer, schema, buffer
        if not buffer:
            return
        frame = pd.DataFrame.from_records(buffer, columns=list(Event.model_fields))
        if schema is None:
            schema = build_event_schema(frame, tz)
        table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, schema, compression="snappy")
        writer.write_table(table)
        buffer = []

    try:
        while written < n_events:
            pick = int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))
            pick = min(pick, len(users) - 1)
            user = users[pick]
            sessions_by_user[pick] += 1
            sessions += 1
            pools = user_pools[user.user_id]
            lower = max(to_aware_datetime(user.signup_at, tz), first_product_at)
            now = random_event_time(lower, latest_request, rng)
            n_calls = int(rng.integers(session["calls_min"], session["calls_max"] + 1))
            shown: set[str] = set()

            for call_index in range(n_calls):
                if written >= n_events or now > latest_request:
                    break
                at = to_local_naive64(now, tz)
                k = min(recommendation_k, n_events - written)
                calls += 1

                response_events = None
                if call_index == 0 and search_ratio > 0 and rng.random() < search_ratio:
                    search = choose_search(pools, l3_cache, at, rng, k)
                    if search is not None:
                        query, result_ids = search
                        response_events = simulator.respond_to_search(
                            user.user_id, query, result_ids, now, new_session=True
                        )
                        search_calls += 1

                if response_events is None:
                    recommendation_ids = choose_recommendations(
                        pools,
                        all_pool,
                        at,
                        rng,
                        k=k,
                        like_exposure=like_exposure,
                        random_exposure=random_exposure,
                        exclude=shown,
                    )
                    if not recommendation_ids:
                        if shown:
                            # 이 시각까지 등록된 상품을 이 세션에서 모두 보여 줬다 → 세션 종료
                            calls -= 1
                            break
                        raise RuntimeError(
                            "등록일 조건을 만족하는 추천 상품이 없습니다: "
                            f"user_id={user.user_id}, now={now}"
                        )
                    shown.update(recommendation_ids)
                    # The simulator is the single source of behavior logic.
                    response_events = simulator.respond(user.user_id, recommendation_ids, now)

                remaining = n_events - written
                # respond()는 impression을 먼저 내보낸다. 마지막 응답만 잘라서
                # 정확한 행 수를 맞춘다 (남은 반응 일부가 빠질 수 있음).
                retained = response_events[:remaining]
                buffer.extend(event_record(event) for event in retained)
                written += len(retained)

                # 다음 호출: 직전 응답의 마지막 이벤트 몇 분 뒤 (같은 세션으로 이어진다)
                last_at = max(
                    (to_aware_datetime(e.timestamp, tz) for e in response_events), default=now
                )
                gap = int(rng.integers(session["gap_min"], session["gap_max"] + 1))
                now = last_at + timedelta(minutes=gap)

            if len(buffer) >= WRITE_BATCH_ROWS:
                flush()

            if written and written % 100_000 < recommendation_k * session["calls_max"]:
                LOG.info(
                    "이벤트 저장: %s / %s (%.1f%%), 세션 %s, 호출 %s회(검색 %s), %.1f초",
                    f"{written:,}",
                    f"{n_events:,}",
                    written / n_events * 100,
                    f"{sessions:,}",
                    f"{calls:,}",
                    f"{search_calls:,}",
                    time.perf_counter() - started,
                )
        flush()
    except BaseException:
        if writer is not None:
            writer.close()
            writer = None
        if tmp_path.exists():
            tmp_path.unlink()  # 불완전한 결과 파일을 남기지 않는다
        raise
    finally:
        if writer is not None:
            writer.close()

    if written != n_events:
        raise AssertionError(f"이벤트 행 수 불일치: {written} != {n_events}")

    file_stats = verify_events(tmp_path, simulator, n_events, sim_end)
    os.replace(tmp_path, output_path)
    LOG.info(
        "이벤트 저장 완료: %s (%s rows, 검색 세션 %s), %.1f초",
        output_path,
        f"{n_events:,}",
        f"{search_calls:,}",
        time.perf_counter() - started,
    )
    visited = sessions_by_user[sessions_by_user > 0]
    persona_sessions: dict[str, float] = {}
    for name in visit["persona_mean"]:
        mask = np.array([u.persona.value == name for u in users])
        if mask.any():
            persona_sessions[name] = round(float(sessions_by_user[mask].mean()), 3)
    LOG.info(
        "방문: 사용자 %s명 중 %s명(%.1f%%) 방문, 방문자당 세션 중앙값 %d, 상위 10%% %d, 최대 %d",
        f"{len(users):,}",
        f"{len(visited):,}",
        len(visited) / len(users) * 100,
        int(np.median(visited)),
        int(np.quantile(visited, 0.9)),
        int(visited.max()),
    )
    return {
        "visit_frequency": visit,
        "visit_stats": {
            "users_with_sessions": int(len(visited)),
            "users_without_sessions": int(len(users) - len(visited)),
            "sessions_per_visitor": {
                "median": float(np.median(visited)),
                "p90": float(np.quantile(visited, 0.9)),
                "max": int(visited.max()),
                "mean": round(float(visited.mean()), 3),
            },
            "mean_sessions_per_user_by_persona": persona_sessions,
        },
        "n_sessions_started": sessions,
        "n_calls": calls,
        "n_recommendation_calls": calls - search_calls,
        "n_search_sessions": search_calls,
        "session_settings": session,
        "skipped_users_signup_too_late": skipped_users,
        **file_stats,
    }


def verify_events(
    path: Path, simulator: SyntheticUserSimulator, n_events: int, sim_end: datetime
) -> dict[str, Any]:
    """저장된 파일의 행 수·ID 중복·시각 제약을 검증하고 집계를 반환한다.

    실패하면 파일을 지운다.
    """
    try:
        meta = pq.ParquetFile(path).metadata
        if meta.num_rows != n_events:
            raise AssertionError(f"Parquet 저장 행 수 불일치: {meta.num_rows} != {n_events}")
        frame = pq.read_table(path).to_pandas()
        check_event_contract(frame)
        if frame["event_id"].duplicated().any():
            raise AssertionError("event_id가 중복되었습니다.")
        if (frame["timestamp"] > pd.Timestamp(sim_end)).any():
            raise AssertionError("sim_end 이후 이벤트가 있습니다.")

        signup = pd.Series(
            {
                u.user_id: pd.Timestamp(to_aware_datetime(u.signup_at, simulator.timezone))
                for u in simulator.users
            }
        )
        if (frame["timestamp"] < frame["user_id"].map(signup)).any():
            raise AssertionError("가입 전 이벤트가 있습니다.")

        registered = pd.Series(
            {
                p.product_id: pd.Timestamp(to_aware_datetime(p.registered_at, simulator.timezone))
                for p in simulator.products
            }
        )
        has_product = frame["product_id"].notna()
        reg = frame.loc[has_product, "product_id"].map(registered)
        if reg.isna().any():
            raise AssertionError("카탈로그에 없는 product_id가 있습니다.")
        if (frame.loc[has_product, "timestamp"] < reg).any():
            raise AssertionError("상품 등록 전 이벤트가 있습니다.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    # 이벤트 시점 기준 신상품(등록 new_item_window_days일 이내) 노출 수
    is_impression = frame["event_type"] == "impression"
    impression_registered = frame.loc[is_impression, "product_id"].map(registered)
    item_age = frame.loc[is_impression, "timestamp"] - impression_registered
    new_item_impressions = int(
        ((item_age >= pd.Timedelta(0)) & (item_age <= simulator.new_item_window)).sum()
    )
    return {
        "n_sessions": int(frame["session_id"].nunique()),
        "n_users_with_events": int(frame["user_id"].nunique()),
        "timestamp_min": frame["timestamp"].min().isoformat(),
        "timestamp_max": frame["timestamp"].max().isoformat(),
        "new_item_impressions": new_item_impressions,
        "event_type_counts": {
            str(k): int(v) for k, v in frame["event_type"].value_counts().items()
        },
    }


def new_item_ratio(simulator: SyntheticUserSimulator, sim_end: datetime) -> float:
    """sim_end 기준 최근 new_item_window_days일 안에 등록된 상품 비율.

    configs/simulator.yaml의 scale.new_item_ratio(null)를 실제 등록일로 계산한 값.
    """
    ages = [
        sim_end - to_aware_datetime(p.registered_at, simulator.timezone) for p in simulator.products
    ]
    is_new = [timedelta(0) <= age <= simulator.new_item_window for age in ages]
    return float(sum(is_new) / len(is_new))


def compute_response_checks(
    events_path: Path,
    simulator: SyntheticUserSimulator,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """생성 결과가 의도한 반응 구조를 따르는지 요약하고, 기준을 벗어나면 경고한다.

    - 페르소나별 노출 대비 구매율과 구매 비중 (추천 노출에서 나온 구매만. 검색 구매는 따로 기록)
    - 사용자 선호 소분류/대분류 상품 vs 그 외 상품의 노출 대비 조회율 (선호 쪽이 높아야 함)
    기준은 simulator.yaml의 checks (max_persona_purchase_share, persona_purchase_rate_range).
    """
    frame = pq.read_table(
        events_path, columns=["user_id", "session_id", "event_type", "product_id"]
    ).to_pandas()
    persona = {u.user_id: u.persona.value for u in simulator.users}
    preference = {u.user_id: simulator.preferences(u.user_id) for u in simulator.users}
    product_l1 = {p.product_id: p.category_l1 for p in simulator.products}
    product_l3 = {p.product_id: p.category_l3 for p in simulator.products}
    frame["persona"] = frame["user_id"].map(persona)

    impressions = frame[frame["event_type"] == "impression"].copy()
    purchases = frame[frame["event_type"] == "purchase"].copy()
    # 추천 노출에서 나온 구매만 노출 대비 구매율·구매 비중에 쓴다.
    # 같은 세션에서 그 상품이 노출된 적이 있으면 추천 구매, 아니면 검색 결과에서 나온 구매다.
    impressed = set(zip(impressions["session_id"], impressions["product_id"], strict=True))
    purchases["from_recommendation"] = [
        (s, p) in impressed
        for s, p in zip(purchases["session_id"], purchases["product_id"], strict=True)
    ]
    rec_purchases = purchases[purchases["from_recommendation"]]
    search_purchases = purchases[~purchases["from_recommendation"]]
    impressions_by_persona = impressions.groupby("persona").size()
    purchases_by_persona = rec_purchases.groupby("persona").size()
    total_purchases = int(purchases_by_persona.sum())
    purchase_rate = {
        str(name): round(float(purchases_by_persona.get(name, 0) / count), 4)
        for name, count in impressions_by_persona.items()
    }
    purchase_share = {
        str(name): round(float(purchases_by_persona.get(name, 0) / total_purchases), 4)
        if total_purchases
        else 0.0
        for name in impressions_by_persona.index
    }

    # 노출 뒤 같은 세션에서 같은 상품을 조회했는지 (모니터링용 근사)
    views = frame[frame["event_type"] == "view"]
    viewed = set(zip(views["session_id"], views["product_id"], strict=True))
    impressions["viewed"] = [
        (s, p) in viewed
        for s, p in zip(impressions["session_id"], impressions["product_id"], strict=True)
    ]
    impressions["pref_l3"] = [
        product_l3[p] in preference[u]["category_l3"]
        for u, p in zip(impressions["user_id"], impressions["product_id"], strict=True)
    ]
    impressions["pref_l1"] = [
        product_l1[p] == preference[u]["category_l1"]
        for u, p in zip(impressions["user_id"], impressions["product_id"], strict=True)
    ]

    def view_rate(mask: pd.Series) -> float:
        return round(float(impressions.loc[mask, "viewed"].mean()), 4) if mask.any() else 0.0

    result: dict[str, Any] = {
        "purchase_rate_by_persona": purchase_rate,
        "purchase_share_by_persona": purchase_share,
        "overall_purchase_rate": round(total_purchases / max(1, len(impressions)), 4),
        "purchase_basis": "추천 노출에 귀속된 구매 / 노출 수 (검색 세션 구매 제외)",
        "search_purchases": {
            "count": len(search_purchases),
            "share_of_all_purchases": round(len(search_purchases) / max(1, len(purchases)), 4),
            "by_persona": {
                str(k): int(v) for k, v in search_purchases.groupby("persona").size().items()
            },
        },
        "view_rate_user_pref_l3": {
            "preferred": view_rate(impressions["pref_l3"]),
            "other": view_rate(~impressions["pref_l3"]),
        },
        "view_rate_user_pref_l1": {
            "preferred": view_rate(impressions["pref_l1"]),
            "other": view_rate(~impressions["pref_l1"]),
        },
    }

    warnings: list[str] = []
    max_share = thresholds.get("max_persona_purchase_share")
    if max_share is not None:
        over = {k: v for k, v in purchase_share.items() if v > float(max_share)}
        if over:
            warnings.append(f"구매 비중이 {max_share:.0%}를 넘는 페르소나: {over}")
    rate_range = thresholds.get("persona_purchase_rate_range")
    if rate_range is not None:
        low, high = (float(x) for x in rate_range)
        out_of_range = {k: v for k, v in purchase_rate.items() if not low <= v <= high}
        if out_of_range:
            warnings.append(
                f"노출 대비 구매율이 {low:.0%}~{high:.0%} 밖인 페르소나: {out_of_range}"
            )
    for level in ("l3", "l1"):
        rates = result[f"view_rate_user_pref_{level}"]
        if rates["preferred"] <= rates["other"]:
            warnings.append(f"사용자 선호 {level} 상품 조회율이 그 외보다 높지 않습니다: {rates}")
    for message in warnings:
        LOG.warning("[반응 확인] %s", message)
    result["warnings"] = warnings
    result["thresholds"] = thresholds
    return result


def write_generation_meta(path: Path, meta: dict[str, Any]) -> None:
    """generation_meta.json을 임시 파일에 쓴 뒤 교체한다."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


CONTRACT_SAMPLE_ROWS = 2_000


def _sample_validate(frame: pd.DataFrame, model: type[BaseModel], name: str) -> None:
    """schemas.py 지침대로 대량 데이터는 샘플만 pydantic으로 검증한다."""
    sample = frame.sample(n=min(CONTRACT_SAMPLE_ROWS, len(frame)), random_state=0)
    for record in sample.to_dict("records"):
        clean = {
            k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else v)
            for k, v in record.items()
        }
        position = clean.get("position")
        if position is not None:
            clean["position"] = int(position)
        try:
            model.model_validate(clean)
        except Exception as exc:
            raise AssertionError(
                f"{name} 샘플이 schemas.{model.__name__}와 맞지 않습니다: {clean}"
            ) from exc


def check_event_contract(frame: pd.DataFrame) -> None:
    """schemas.Event 계약: 컬럼, event_type별 필드 규칙, 샘플 검증."""
    expected = list(Event.model_fields)
    if list(frame.columns) != expected:
        raise AssertionError(
            f"events 컬럼이 Event 스키마와 다릅니다: {list(frame.columns)} != {expected}"
        )
    is_search = frame["event_type"] == "search"
    is_impression = frame["event_type"] == "impression"
    if (is_search != frame["product_id"].isna()).any():
        raise AssertionError("product_id는 search일 때만 비어 있어야 합니다.")
    if (is_search != frame["query"].notna()).any():
        raise AssertionError("query는 search일 때만 있어야 합니다.")
    if (is_impression != frame["position"].notna()).any():
        raise AssertionError("position은 impression일 때만 있어야 합니다.")
    if (frame.loc[is_impression, "position"] < 1).any():
        raise AssertionError("position은 1 이상이어야 합니다.")
    _sample_validate(frame, Event, "events")


def check_user_contract(frame: pd.DataFrame) -> None:
    """schemas.User 계약: 컬럼과 샘플 검증."""
    expected = list(User.model_fields)
    if list(frame.columns) != expected:
        raise AssertionError(
            f"users 컬럼이 User 스키마와 다릅니다: {list(frame.columns)} != {expected}"
        )
    _sample_validate(frame, User, "users")


def list_live_files(live_dir: Path) -> list[Path]:
    """실시간 로그 폴더 안의 파일 목록 (숨김 파일 .gitkeep 등은 제외)."""
    if not live_dir.exists():
        return []
    return [p for p in live_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]


def clear_live_dir(live_dir: Path) -> None:
    """폴더는 남기고 안의 로그만 지운다 (.gitkeep 등 숨김 파일은 유지)."""
    for path in sorted(live_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_file() and not path.name.startswith("."):
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def resolve_scale(cli_value: int | None, yaml_value: Any, name: str) -> int:
    """CLI 인자가 있으면 그 값, 없으면 simulator.yaml scale 값. 둘 다 없으면 오류."""
    if cli_value is not None:
        value = cli_value
    elif yaml_value not in (None, ""):
        value = int(yaml_value)
    else:
        raise ValueError(f"simulator.yaml scale.{name}가 필요합니다.")
    if value < 1:
        raise ValueError(f"{name}는 1 이상이어야 합니다: {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="기본: config.yaml seed")
    parser.add_argument("--n-users", type=int, default=None, help="기본: simulator.yaml scale")
    parser.add_argument("--n-events", type=int, default=None, help="기본: simulator.yaml scale")
    parser.add_argument(
        "--clear-live",
        action="store_true",
        help="배치 생성에 성공하면 실시간 로그 폴더(paths.live_events의 폴더)를 비운다. "
        "실시간 로그가 남아 있으면 이 옵션 없이는 실행하지 않는다.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app_config = get_config()
    sim_config = get_simulator_config()

    scale = sim_config["scale"]
    n_users = resolve_scale(args.n_users, scale.get("n_users"), "n_users")
    n_events = resolve_scale(args.n_events, scale.get("n_events"), "n_events")
    # 시뮬레이터는 scale.n_users로 사용자를 만든다.
    scale["n_users"] = n_users

    seed = int(args.seed if args.seed is not None else app_config["seed"])
    app_config["seed"] = seed
    recommendation_k = int(app_config["recommendation"]["default_top_n"])
    if recommendation_k < 1:
        raise ValueError(f"recommendation.default_top_n은 1 이상이어야 합니다: {recommendation_k}")
    session = session_settings(sim_config)
    timezone = ZoneInfo(sim_config["date"]["timezone"])
    sim_end = to_aware_datetime(sim_config["date"]["sim_date"], timezone)

    products_path = get_path("products", app_config)
    users_path = get_path("users", app_config)
    events_path = get_path("events", app_config)
    live_dir = get_path("live_events", app_config).parent

    # 배치를 다시 만들면 이전 배치 기준으로 쌓인 실시간 로그는 무효가 된다
    # (같은 user_id가 다른 사용자가 될 수 있음). README 안내에만 맡기지 않고 여기서 막는다.
    live_files = list_live_files(live_dir)
    if live_files and not args.clear_live:
        raise SystemExit(
            f"실시간 로그가 남아 있습니다: {live_dir} ({len(live_files)}개 파일). "
            "배치를 다시 만들려면 --clear-live 옵션으로 실행하세요 "
            "(배치 생성에 성공한 뒤에 비웁니다)."
        )

    started = time.perf_counter()
    # A/B 시뮬레이터(src/simulator/factory.py)와 같은 규칙으로 읽는다 (src/simulator/catalog.py)
    products = load_catalog(products_path, sim_end, timezone)
    LOG.info("상품 로딩 완료: %s개", f"{len(products):,}")

    simulator = SyntheticUserSimulator(
        config=app_config,
        simulator_config=sim_config,
        products=products,
        id_namespace="batch",  # 시드 고정 순번 ID. 실시간 모드(기본 live)와 구간이 겹치지 않는다.
    )
    if len(simulator.users) != n_users:
        raise AssertionError(f"사용자 수 불일치: {len(simulator.users)} != {n_users}")

    users_path.parent.mkdir(parents=True, exist_ok=True)
    users_frame = pd.DataFrame(
        [event_record(user) for user in simulator.users], columns=list(User.model_fields)
    )
    users_frame.to_parquet(users_path, index=False, compression="snappy")
    saved_users = pd.read_parquet(users_path)
    if len(saved_users) != n_users:
        raise AssertionError("users.parquet 저장 행 수가 요청한 사용자 수와 다릅니다.")
    check_user_contract(saved_users)
    LOG.info("사용자 저장 완료: %s (%s rows)", users_path, f"{n_users:,}")

    # 반응은 시뮬레이터가 요청마다 정하는 난수로 만든다 (generator._request_rng).
    # 이 난수는 노출 상품 선택과 세션 시각만 정한다.
    rng = make_rng("batch_exposure", seed)
    stats = write_events_stream(
        simulator=simulator,
        n_events=n_events,
        sim_end=sim_end,
        output_path=events_path,
        rng=rng,
        recommendation_k=recommendation_k,
        session=session,
        visit=visit_settings(sim_config),
    )

    response_checks = compute_response_checks(
        events_path, simulator, sim_config.get("checks") or {}
    )
    meta_path = events_path.parent / "generation_meta.json"
    write_generation_meta(
        meta_path,
        {
            "seed": seed,
            "n_users": n_users,
            "n_events": n_events,
            "n_products": len(simulator.products),
            "recommendation_k": recommendation_k,
            "sim_date": sim_end.isoformat(),
            "timezone": str(timezone),
            "new_item_window_days": simulator.new_item_window.days,
            # simulator.yaml의 scale.new_item_ratio(null) 대신 실제 상품 등록일로 계산한 값
            "new_item_ratio_at_sim_date": new_item_ratio(simulator, sim_end),
            "like_cat_exposure": simulator.transitions["like_cat_exposure"],
            "random_exposure": simulator.transitions["random_exposure"],
            "transitions": simulator.transitions,
            "response_model": simulator.response_model,
            "popularity": {
                "path": str(simulator.popularity_config["path"]),
                "alpha": simulator.popularity_config["alpha"],
                "clip": simulator.popularity_config["clip"],
            },
            "item_appeal": {"sigma": simulator.appeal_sigma},
            "search_session_ratio": simulator.transitions["search_session_ratio"],
            "users_file": str(users_path),
            "events_file": str(events_path),
            # 배치는 E0000000001부터 순번. 실시간(live) ID는 E9...(23자리)라 겹치지 않는다.
            "id_namespace": "batch",
            # A/B 시뮬레이터가 배치와 같은 사용자 선호·카탈로그인지 확인하는 지문 (factory.py)
            "preferences_fingerprint": simulator.preferences_fingerprint(),
            "catalog_fingerprint": catalog_fingerprint(simulator.products),
            "popularity_fingerprint": simulator.popularity_fingerprint(),
            **stats,
            "response_checks": response_checks,
        },
    )
    LOG.info("메타 저장 완료: %s", meta_path)

    if live_files:
        clear_live_dir(live_dir)
        LOG.info("실시간 로그 폴더를 비웠습니다: %s (%s개 파일)", live_dir, len(live_files))

    LOG.info("전체 생성 및 저장 완료: %.1f초", time.perf_counter() - started)
    LOG.info("Users: %s", users_path)
    LOG.info("Events: %s", events_path)


if __name__ == "__main__":
    main()

"""Build Two-Tower training data (TwoTowerSample) from purchase events.

Run from the repository root (after scripts.build_splits):
    uv run python -m scripts.generate_two_tower_data

- 양성: 구매 이벤트 1건, 음성: configs/config.yaml의 data.negative_sampling.two_tower_ratio개
- 분할 경계는 scripts.build_splits가 쓴 paths.splits_dir/meta.json(SplitMeta)을 읽는다.
  이 스크립트는 경계를 정하지 않으므로 랭킹 데이터와 같은 경계를 쓴다.
- 경로·시드·비율은 configs/에서만 읽는다.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.config import get_config, get_path, get_simulator_config
from src.common.seed import make_rng
from src.contracts.schemas import SplitMeta

LOG = logging.getLogger("generate_two_tower_data")

# parquet에 나눠 쓰는 행 수 (메모리 사용량만 바꾸고 결과에는 영향이 없다)
WRITE_BATCH_ROWS = 100_000


# ============================================================
# Sampling helpers
# ============================================================


def to_local_naive_numpy(values: pd.Series, tz: str) -> np.ndarray:
    """Normalize timestamps to tz, then return timezone-naive datetime64[ns]."""
    values = pd.to_datetime(values)

    values = values.dt.tz_localize(tz) if values.dt.tz is None else values.dt.tz_convert(tz)

    return values.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def sample_unique_ranks(
    population_size: int, sample_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Floyd's algorithm: sample unique integer ranks without building the population."""
    if sample_size <= 0:
        return np.empty(0, dtype=np.int64)
    if sample_size > population_size:
        raise ValueError("sample_size cannot exceed population_size")

    chosen: set[int] = set()
    for j in range(population_size - sample_size, population_size):
        candidate = int(rng.integers(0, j + 1))
        chosen.add(j if candidate in chosen else candidate)

    result = np.fromiter(chosen, dtype=np.int64, count=sample_size)
    rng.shuffle(result)
    return result


def ranks_to_available_indices(
    ranks: np.ndarray,
    forbidden: np.ndarray,
    upper_bound: int,
) -> np.ndarray:
    """
    Map ranks in [0, upper_bound - len(forbidden)) to indices in
    [0, upper_bound) while skipping sorted unique forbidden indices.
    No full candidate array is constructed.
    """
    ranks = np.asarray(ranks, dtype=np.int64)
    forbidden = np.asarray(forbidden, dtype=np.int32)

    if len(ranks) == 0:
        return np.empty(0, dtype=np.int32)

    low = ranks.copy()
    high = np.minimum(ranks + len(forbidden), upper_bound - 1)

    while np.any(low < high):
        mid = (low + high) // 2
        forbidden_count = np.searchsorted(forbidden, mid, side="right")
        available_count = mid + 1 - forbidden_count
        move_right = available_count < (ranks + 1)
        low = np.where(move_right, mid + 1, low)
        high = np.where(move_right, high, mid)

    return low.astype(np.int32)


# ============================================================
# Split purchase events by the shared boundaries (meta.json)
# ============================================================


def load_split_meta(splits_dir: Path) -> SplitMeta:
    """scripts.build_splits가 쓴 meta.json을 읽는다. 없으면 직접 계산하지 않고 멈춘다."""
    meta_path = splits_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path}가 없습니다. 분할 경계는 한 곳에서만 정하므로 먼저 "
            "`uv run python -m scripts.build_splits`를 실행하세요."
        )
    with meta_path.open("r", encoding="utf-8") as stream:
        return SplitMeta.model_validate(json.load(stream))


def split_by_boundaries(
    purchases: pd.DataFrame, train_end: pd.Timestamp, valid_end: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train: < train_end, valid: train_end ~ valid_end, test: >= valid_end (SplitMeta)."""
    ordered = purchases.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)
    train = ordered[ordered["timestamp"] < train_end].copy()
    valid = ordered[(ordered["timestamp"] >= train_end) & (ordered["timestamp"] < valid_end)].copy()
    test = ordered[ordered["timestamp"] >= valid_end].copy()
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError(
            "분할 경계로 나눈 구매 이벤트 중 빈 구간이 있습니다 "
            f"(train {len(train):,}, valid {len(valid):,}, test {len(test):,}). "
            "meta.json이 지금 events.parquet으로 만든 것인지 확인하세요."
        )
    return train, valid, test


# ============================================================
# Negative sampling
# ============================================================


def make_split(
    positives: pd.DataFrame,
    sorted_product_ids: np.ndarray,
    sorted_registered_dates: np.ndarray,
    user_purchase_history: dict[str, tuple[np.ndarray, np.ndarray]],
    item_to_idx: dict[str, int],
    output_path: Path,
    rng: np.random.Generator,
    negative_ratio: int,
    tz: str,
) -> dict[str, Any]:
    """
    For every purchase event, emit one positive and up to `negative_ratio`
    negatives.

    Negative rules:
      1. product registered_at <= positive timestamp
      2. user has not purchased that product at or before this sample timestamp
      3. no duplicate negative product within one positive event

    Purchases that happen after the current sample timestamp are not used
    to exclude negative candidates (no future-history leakage).

    If fewer than `negative_ratio` eligible negatives exist, emit all available
    negatives and report the shortfall. Output schema follows TwoTowerSample:
    user_id, product_id, label, timestamp.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    positives = positives.copy()
    positives["item_idx"] = positives["product_id"].map(item_to_idx)
    missing = int(positives["item_idx"].isna().sum())
    if missing:
        LOG.warning("[%s] 상품 테이블에 없는 Positive 제외: %s", output_path.name, f"{missing:,}")
        positives = positives.dropna(subset=["item_idx"]).copy()

    if positives.empty:
        raise ValueError(f"{output_path.name}: 유효한 구매 Positive가 없습니다.")

    positives["item_idx"] = positives["item_idx"].astype(np.int32)
    positives = positives.sort_values(["timestamp", "event_id"], kind="stable").reset_index(
        drop=True
    )

    # Group positive rows by user once.
    user_codes, unique_users = pd.factorize(positives["user_id"], sort=False)
    order = np.argsort(user_codes, kind="stable")
    sorted_codes = user_codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    ends = np.r_[starts[1:], len(order)]

    writer = None
    batch_user: list[np.ndarray] = []
    batch_product: list[np.ndarray] = []
    batch_label: list[np.ndarray] = []
    batch_time: list[np.ndarray] = []
    positive_count = 0
    negative_count = 0
    shortfall_positive_count = 0
    no_candidate_positive_count = 0

    def flush() -> None:
        nonlocal writer
        if not batch_user:
            return

        frame = pd.DataFrame(
            {
                "user_id": np.concatenate(batch_user),
                "product_id": np.concatenate(batch_product),
                "label": np.concatenate(batch_label).astype(np.int8, copy=False),
                "timestamp": pd.to_datetime(np.concatenate(batch_time)).tz_localize(tz),
            }
        )

        table = pa.Table.from_pandas(frame, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema, compression="snappy")
        writer.write_table(table)

        batch_user.clear()
        batch_product.clear()
        batch_label.clear()
        batch_time.clear()

    try:
        total_users = len(starts)
        for user_number, (start, end) in enumerate(zip(starts, ends, strict=True), start=1):
            code = sorted_codes[start]
            user_id = str(unique_users[code])
            row_indices = order[start:end]

            user_rows = positives.iloc[row_indices]
            user_times = to_local_naive_numpy(user_rows["timestamp"], tz)
            user_item_indices = user_rows["item_idx"].to_numpy(dtype=np.int32)

            # Each product is paired with this user's first purchase time.
            # Future purchases must not affect negative sampling at this row.
            history_items, history_first_times = user_purchase_history.get(
                user_id,
                (
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype="datetime64[ns]"),
                ),
            )

            out_users = [np.full(len(user_rows), user_id, dtype=object)]
            out_products = [sorted_product_ids[user_item_indices]]
            out_labels = [np.ones(len(user_rows), dtype=np.int8)]
            out_times = [user_times]

            for purchase_time in user_times:
                # Number of products registered on or before this purchase.
                eligible_count = int(
                    np.searchsorted(sorted_registered_dates, purchase_time, side="right")
                )

                if eligible_count <= 0:
                    shortfall_positive_count += 1
                    no_candidate_positive_count += 1
                    continue

                # Exclude only products whose first purchase by this user
                # occurred at or before the current positive timestamp.
                known_by_sample_time = history_items[history_first_times <= purchase_time]

                # Product indices are ordered by registered_at, so only
                # items inside the currently registered prefix are eligible.
                eligible_purchased = known_by_sample_time[known_by_sample_time < eligible_count]

                available_count = eligible_count - len(eligible_purchased)
                take = min(negative_ratio, available_count)

                if take < negative_ratio:
                    shortfall_positive_count += 1
                if take == 0:
                    no_candidate_positive_count += 1
                    continue

                ranks = sample_unique_ranks(available_count, take, rng)
                negative_indices = ranks_to_available_indices(
                    ranks, eligible_purchased, eligible_count
                )

                out_users.append(np.full(take, user_id, dtype=object))
                out_products.append(sorted_product_ids[negative_indices])
                out_labels.append(np.zeros(take, dtype=np.int8))
                out_times.append(np.full(take, purchase_time, dtype="datetime64[ns]"))

                negative_count += take

            # Append this user's rows to the streaming output buffer.
            batch_user.extend(out_users)
            batch_product.extend(out_products)
            batch_label.extend(out_labels)
            batch_time.extend(out_times)
            positive_count += len(user_rows)

            if sum(len(x) for x in batch_user) >= WRITE_BATCH_ROWS:
                flush()

            if user_number % 500 == 0 or user_number == total_users:
                elapsed = time.perf_counter() - started
                rate = (positive_count + negative_count) / elapsed if elapsed else 0
                LOG.info(
                    "[%s] 사용자 %s/%s | Positive %s | Negative %s | %s rows/s",
                    output_path.name,
                    f"{user_number:,}",
                    f"{total_users:,}",
                    f"{positive_count:,}",
                    f"{negative_count:,}",
                    f"{rate:,.0f}",
                )
    finally:
        flush()
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - started
    LOG.info(
        "[%s] 완료: Positive %s, Negative %s, 최종 %s행, Negative 부족 Positive %s, "
        "후보 없는 Positive %s, %.2f초 → %s",
        output_path.name,
        f"{positive_count:,}",
        f"{negative_count:,}",
        f"{positive_count + negative_count:,}",
        f"{shortfall_positive_count:,}",
        f"{no_candidate_positive_count:,}",
        elapsed,
        output_path,
    )

    return {
        "positive": positive_count,
        "negative": negative_count,
        "rows": positive_count + negative_count,
        "shortfall_positive": shortfall_positive_count,
        "no_candidate_positive": no_candidate_positive_count,
        "seconds": round(elapsed, 3),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """임시 파일에 쓴 뒤 교체한다. 중간에 실패해도 깨진 JSON이 남지 않는다."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ============================================================
# Main
# ============================================================


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = get_config()
    tz = str(get_simulator_config()["date"]["timezone"])
    negative_ratio = int(config["data"]["negative_sampling"]["two_tower_ratio"])
    if negative_ratio < 1:
        raise ValueError(
            f"data.negative_sampling.two_tower_ratio는 1 이상이어야 합니다: {negative_ratio}"
        )
    events_path = get_path("events", config)
    products_path = get_path("products", config)
    output_dir = get_path("splits_dir", config)

    split_meta = load_split_meta(output_dir)
    train_end = pd.Timestamp(split_meta.train_end).tz_convert(tz)
    valid_end = pd.Timestamp(split_meta.valid_end).tz_convert(tz)

    LOG.info("이벤트와 상품 데이터를 읽는 중...")
    events = pd.read_parquet(events_path)
    products = pd.read_parquet(products_path)

    required_events = {"event_id", "user_id", "event_type", "product_id", "timestamp"}
    required_products = {"product_id", "registered_at"}

    missing_events = required_events - set(events.columns)
    missing_products = required_products - set(products.columns)
    if missing_events:
        raise ValueError(f"events.parquet 필수 컬럼 누락: {sorted(missing_events)}")
    if missing_products:
        raise ValueError(f"products.parquet 필수 컬럼 누락: {sorted(missing_products)}")

    events["timestamp"] = pd.to_datetime(events["timestamp"])
    products["registered_at"] = pd.to_datetime(products["registered_at"])

    if events["timestamp"].dt.tz is None:
        events["timestamp"] = events["timestamp"].dt.tz_localize(tz)
    else:
        events["timestamp"] = events["timestamp"].dt.tz_convert(tz)

    if products["registered_at"].dt.tz is None:
        products["registered_at"] = products["registered_at"].dt.tz_localize(tz)
    else:
        products["registered_at"] = products["registered_at"].dt.tz_convert(tz)

    purchases = (
        events.loc[
            events["event_type"].eq("purchase"),
            ["event_id", "user_id", "product_id", "timestamp"],
        ]
        .dropna(subset=["user_id", "product_id", "timestamp"])
        .copy()
    )

    if purchases.empty:
        raise ValueError("event_type == 'purchase'인 이벤트가 없습니다.")

    # One product ID must map to one registration date. Use its earliest date.
    product_info = (
        products.dropna(subset=["product_id", "registered_at"])
        .groupby("product_id", as_index=False)
        .agg(registered_at=("registered_at", "min"))
        .sort_values(["registered_at", "product_id"], kind="stable")
        .reset_index(drop=True)
    )

    sorted_product_ids = product_info["product_id"].to_numpy()
    sorted_registered_dates = to_local_naive_numpy(product_info["registered_at"], tz)
    item_to_idx = {product_id: idx for idx, product_id in enumerate(sorted_product_ids)}

    purchases = purchases[purchases["product_id"].isin(item_to_idx)].copy()
    if purchases.empty:
        raise ValueError("상품 테이블과 매칭되는 구매 이벤트가 없습니다.")

    # Build each user's first purchase timestamp per item. At sampling time,
    # only products first purchased at/before that sample are excluded.
    mapped = purchases[["user_id", "product_id", "timestamp"]].copy()
    mapped["item_idx"] = mapped["product_id"].map(item_to_idx).astype(np.int32)
    first_purchases = mapped.groupby(["user_id", "item_idx"], as_index=False, sort=False).agg(
        first_purchase_at=("timestamp", "min")
    )

    user_purchase_history: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for user_id, group in first_purchases.groupby("user_id", sort=False):
        group = group.sort_values("item_idx", kind="stable")
        user_purchase_history[str(user_id)] = (
            group["item_idx"].to_numpy(dtype=np.int32),
            to_local_naive_numpy(group["first_purchase_at"], tz),
        )
    del mapped, first_purchases

    # Defensive consistency check for the timestamp-aware exclusion index.
    for user_id, (history_items, history_times) in user_purchase_history.items():
        if len(history_items) != len(history_times):
            raise AssertionError(f"구매 이력 길이 불일치: user_id={user_id}")
        if len(history_items) > 1 and np.any(np.diff(history_items) <= 0):
            raise AssertionError(f"구매 이력 item_idx가 정렬/고유하지 않습니다: user_id={user_id}")

    train, valid, test = split_by_boundaries(purchases, train_end, valid_end)

    LOG.info(
        "입력 요약: 전체 이벤트 %s, 구매 %s, 상품 %s, 구매 사용자 %s",
        f"{len(events):,}",
        f"{len(purchases):,}",
        f"{len(sorted_product_ids):,}",
        f"{len(user_purchase_history):,}",
    )
    LOG.info(
        "분할(meta.json): train < %s <= valid < %s <= test | Positive train %s, valid %s, test %s",
        train_end,
        valid_end,
        f"{len(train):,}",
        f"{len(valid):,}",
        f"{len(test):,}",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, frame in [("train", train), ("valid", valid), ("test", test)]:
        summaries[name] = make_split(
            positives=frame,
            sorted_product_ids=sorted_product_ids,
            sorted_registered_dates=sorted_registered_dates,
            user_purchase_history=user_purchase_history,
            item_to_idx=item_to_idx,
            output_path=output_dir / f"two_tower_{name}.parquet",
            rng=make_rng(f"two_tower_negative:{name}"),
            negative_ratio=negative_ratio,
            tz=tz,
        )

    # 분할 경계(meta.json)는 scripts.build_splits만 쓴다. 여기서는 Two-Tower 부가 정보만 쓴다.
    write_json_atomic(
        output_dir / "two_tower_meta.json",
        {
            "split_meta_file": "meta.json",
            "train_end": train_end.isoformat(),
            "valid_end": valid_end.isoformat(),
            "negative_ratio": negative_ratio,
            "split_unit": "event_timestamp (scripts.build_splits)",
            "negative_exclusion": "products_purchased_by_user_at_or_before_sample_timestamp",
            "negative_registration_rule": "registered_at <= positive_timestamp",
            "positives": {"train": len(train), "valid": len(valid), "test": len(test)},
            "outputs": summaries,
        },
    )
    LOG.info("모든 데이터셋 생성 완료: %s", output_dir)


if __name__ == "__main__":
    main()

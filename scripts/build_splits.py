"""Split the event log chronologically into train / valid / test (SplitMeta).

Run from the repository root:
    uv run python -m scripts.build_splits

분할 경계는 이 스크립트 한 곳에서만 정한다. Two-Tower(scripts.generate_two_tower_data)와
랭킹(scripts.build_ranking_samples) 데이터는 여기서 쓴 meta.json의 경계를 읽기만 한다.

- 기준: 전체 이벤트 시각. 비율은 configs/config.yaml의 data.split (8:1:1)
- train: timestamp < train_end, valid: train_end <= timestamp < valid_end, test: 그 이후
  (schemas.SplitMeta). 같은 시각의 이벤트는 같은 구간에 들어간다.
- 출력: paths.splits_dir/{train,valid,test}.parquet (Event 컬럼), meta.json (SplitMeta)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import get_config, get_path
from src.common.seed import get_seed
from src.contracts.schemas import Event, SplitMeta

LOG = logging.getLogger("build_splits")


def split_ratios(config: dict[str, Any]) -> tuple[float, float]:
    """config의 data.split에서 (train, valid) 비율을 읽는다. 합이 1이어야 한다."""
    split = config["data"]["split"]
    train, valid, test = float(split["train"]), float(split["valid"]), float(split["test"])
    if min(train, valid, test) <= 0 or abs(train + valid + test - 1.0) > 1e-9:
        raise ValueError(f"data.split 비율이 잘못되었습니다: {split}")
    return train, valid


def chronological_boundaries(
    timestamps: pd.Series, train_ratio: float, valid_ratio: float
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """시각 분위수로 (train_end, valid_end)를 정한다. 두 경계가 같으면 다음 시각으로 민다."""
    ordered = pd.DatetimeIndex(timestamps.sort_values(ignore_index=True))
    n = len(ordered)
    if n < 3:
        raise ValueError(f"이벤트가 너무 적어 분할할 수 없습니다: {n}")
    train_idx = max(1, min(n - 2, int(n * train_ratio)))
    valid_idx = max(train_idx + 1, min(n - 1, int(n * (train_ratio + valid_ratio))))
    train_end: pd.Timestamp = ordered[train_idx]
    valid_end: pd.Timestamp = ordered[valid_idx]
    if train_end == valid_end:
        later = ordered[ordered > train_end]
        if len(later) == 0:
            raise ValueError("서로 다른 시간 경계를 만들 수 없습니다.")
        valid_end = later[0]
    return train_end, valid_end


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
    os.replace(tmp, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = get_config()
    events_path = get_path("events", config)
    splits_dir = get_path("splits_dir", config)
    train_ratio, valid_ratio = split_ratios(config)

    events = pd.read_parquet(events_path)
    expected = list(Event.model_fields)
    if list(events.columns) != expected:
        raise ValueError(f"{events_path} 컬럼이 Event 스키마와 다릅니다: {list(events.columns)}")
    if events["timestamp"].dt.tz is None:
        raise ValueError("events.timestamp는 timezone-aware여야 합니다 (schemas.Event).")
    LOG.info("이벤트 로딩: %s (%s rows)", events_path, f"{len(events):,}")

    train_end, valid_end = chronological_boundaries(events["timestamp"], train_ratio, valid_ratio)
    parts = {
        "train": events[events["timestamp"] < train_end],
        "valid": events[(events["timestamp"] >= train_end) & (events["timestamp"] < valid_end)],
        "test": events[events["timestamp"] >= valid_end],
    }
    if min(len(part) for part in parts.values()) == 0:
        raise ValueError("시간순 분할 중 빈 구간이 생겼습니다. timestamp 분포를 확인하세요.")

    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        path = splits_dir / f"{name}.parquet"
        write_parquet_atomic(part.reset_index(drop=True), path)
        LOG.info(
            "%s 저장: %s (%s rows, %.1f%%)",
            name,
            path,
            f"{len(part):,}",
            100 * len(part) / len(events),
        )

    meta = SplitMeta(
        seed=get_seed(),
        train_end=train_end.to_pydatetime(),
        valid_end=valid_end.to_pydatetime(),
        n_train=len(parts["train"]),
        n_valid=len(parts["valid"]),
        n_test=len(parts["test"]),
    )
    meta_path = splits_dir / "meta.json"
    write_json_atomic(meta_path, meta.model_dump(mode="json"))
    LOG.info("분할 경계: train < %s <= valid < %s <= test", train_end, valid_end)
    LOG.info("meta.json 저장: %s", meta_path)


if __name__ == "__main__":
    main()

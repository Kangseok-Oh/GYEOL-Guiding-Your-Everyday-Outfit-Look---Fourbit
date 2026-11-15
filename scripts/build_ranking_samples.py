"""Build RankingSample datasets (ranking_train / ranking_valid) from the event log.

Run from the repository root (after scripts.build_splits):
    uv run python -m scripts.build_ranking_samples

schemas.RankingSample 계약:
    노출(impression) 1건 = 1행
    clicked   = 같은 세션에서 그 노출 이후 같은 상품의 view 발생 (CTR 타깃)
    purchased = 같은 세션에서 그 노출 이후 같은 상품의 purchase 발생 (CVR 타깃)
    노출 후 비클릭(clicked=0)이 implicit negative가 된다.

라벨 귀속:
    같은 세션에서 같은 상품이 여러 번 노출되면, view/purchase는 그 직전 노출 1건에만 붙인다.

시간 분할:
    scripts.build_splits가 쓴 paths.splits_dir/meta.json(SplitMeta)의 경계만 쓴다.
    파일이 없으면 직접 계산하지 않고 멈춘다 (Two-Tower 데이터와 같은 경계를 쓰기 위해).
    샘플은 노출 시각으로 분할하고, test 구간 노출은 만들지 않는다 (스키마는 train/valid만 정의).
    라벨 누수를 막기 위해 각 구간의 라벨은 그 구간 끝 이전에 일어난 view/purchase만 센다.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel

from src.common.config import get_config, get_path
from src.contracts.schemas import RankingSample, SplitMeta

LOG = logging.getLogger("build_ranking_samples")

# schemas.py 지침대로 대량 데이터는 샘플만 pydantic으로 검증한다 (검증 표본 크기)
CONTRACT_SAMPLE_ROWS = 2_000
EVENT_COLUMNS = ["user_id", "session_id", "event_type", "product_id", "position", "timestamp"]


def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"이벤트 로그가 없습니다: {path}")
    frame = pq.read_table(path, columns=EVENT_COLUMNS).to_pandas()
    if frame["timestamp"].dt.tz is None:
        raise ValueError("events.timestamp는 timezone-aware여야 합니다 (schemas.Event).")
    return frame


def resolve_boundaries(splits_dir: Path, tz: Any) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """scripts.build_splits가 쓴 meta.json에서 (train_end, valid_end, 출처)를 읽는다."""
    meta_path = splits_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path}가 없습니다. 분할 경계는 한 곳에서만 정하므로 먼저 "
            "`uv run python -m scripts.build_splits`를 실행하세요."
        )
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = SplitMeta.model_validate(json.load(stream))
    train_end = pd.Timestamp(meta.train_end)
    valid_end = pd.Timestamp(meta.valid_end)
    if train_end.tzinfo is None:
        train_end = train_end.tz_localize(tz)
        valid_end = valid_end.tz_localize(tz)
    if not train_end < valid_end:
        raise ValueError(f"train_end({train_end})는 valid_end({valid_end})보다 앞이어야 합니다.")
    return train_end, valid_end, str(meta_path)


def attach_label(
    impressions: pd.DataFrame,
    reactions: pd.DataFrame,
    label: str,
) -> pd.Series:
    """reaction(view/purchase)을 같은 세션·상품의 직전 노출 1건에 귀속해 0/1 라벨을 만든다.

    impressions에는 split_end 컬럼(그 노출이 속한 구간의 끝)이 있어야 하며,
    split_end 이후의 reaction은 세지 않는다 (라벨 누수 방지).
    """
    if reactions.empty:
        return pd.Series(0, index=impressions.index, dtype="int8")
    left = reactions[["session_id", "product_id", "timestamp"]].sort_values("timestamp")
    right = (
        impressions[["session_id", "product_id", "timestamp", "split_end"]]
        .rename_axis("impression_row")
        .reset_index()
        .sort_values("timestamp")
    )
    matched = pd.merge_asof(
        left,
        right.rename(columns={"timestamp": "impression_ts"}),
        left_on="timestamp",
        right_on="impression_ts",
        by=["session_id", "product_id"],
        direction="backward",
        allow_exact_matches=False,  # 노출 '이후'만
    )
    matched = matched.dropna(subset=["impression_row"])
    in_window = matched["timestamp"] < matched["split_end"]
    censored = int((~in_window).sum())
    if censored:
        LOG.info("%s: 구간 경계를 넘어 라벨에서 제외한 반응 %s건", label, f"{censored:,}")
    hit_rows = matched.loc[in_window, "impression_row"].astype("int64").unique()
    result = pd.Series(0, index=impressions.index, dtype="int8")
    result.loc[hit_rows] = 1
    return result


def build_samples(
    events: pd.DataFrame,
    train_end: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    impressions = events[events["event_type"] == "impression"].copy()
    if impressions.empty:
        raise ValueError("이벤트 로그에 impression이 없습니다.")
    if impressions["position"].isna().any():
        raise ValueError("position이 없는 impression이 있습니다 (schemas.Event 위반).")
    impressions["position"] = impressions["position"].astype("int32")
    impressions = impressions[impressions["timestamp"] < valid_end].reset_index(drop=True)
    is_train = impressions["timestamp"] < train_end
    impressions["split"] = "valid"
    impressions.loc[is_train, "split"] = "train"
    # 각 노출이 속한 구간의 끝 (라벨은 이 시각 이전 반응만 센다)
    impressions["split_end"] = valid_end
    impressions.loc[is_train, "split_end"] = train_end

    views = events[events["event_type"] == "view"]
    purchases = events[events["event_type"] == "purchase"]
    impressions["clicked"] = attach_label(impressions, views, "clicked")
    impressions["purchased"] = attach_label(impressions, purchases, "purchased")

    columns = list(RankingSample.model_fields)
    out = {}
    for split in ("train", "valid"):
        part = impressions[impressions["split"] == split]
        part = part.sort_values(["timestamp", "session_id", "position"], kind="stable")
        out[split] = part[columns].reset_index(drop=True)
    if out["train"].empty:
        raise ValueError(
            f"train 구간(< {train_end})에 노출이 없습니다. 분할 경계와 이벤트 시각을 확인하세요."
        )
    if out["valid"].empty:
        LOG.warning("valid 구간(%s ~ %s)에 노출이 없습니다.", train_end, valid_end)
    return out


def _sample_validate(frame: pd.DataFrame, model: type[BaseModel], name: str) -> None:
    if frame.empty:
        return
    sample = frame.sample(n=min(CONTRACT_SAMPLE_ROWS, len(frame)), random_state=0)
    for record in sample.to_dict("records"):
        record["position"] = int(record["position"])
        record["clicked"] = int(record["clicked"])
        record["purchased"] = int(record["purchased"])
        try:
            model.model_validate(record)
        except Exception as exc:
            raise AssertionError(
                f"{name} 샘플이 schemas.{model.__name__}와 맞지 않습니다: {record}"
            ) from exc


def check_contract(frame: pd.DataFrame, name: str) -> None:
    expected = list(RankingSample.model_fields)
    if list(frame.columns) != expected:
        raise AssertionError(f"{name} 컬럼이 RankingSample과 다릅니다: {list(frame.columns)}")
    if (frame["position"] < 1).any():
        raise AssertionError(f"{name}: position은 1 이상이어야 합니다.")
    for col in ("clicked", "purchased"):
        if not frame[col].isin([0, 1]).all():
            raise AssertionError(f"{name}: {col}은 0 또는 1이어야 합니다.")
    _sample_validate(frame, RankingSample, name)


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
    os.replace(tmp, path)


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0}
    by_position = frame.groupby("position")["clicked"].mean()
    return {
        "rows": len(frame),
        "sessions": int(frame["session_id"].nunique()),
        "users": int(frame["user_id"].nunique()),
        "timestamp_min": frame["timestamp"].min().isoformat(),
        "timestamp_max": frame["timestamp"].max().isoformat(),
        "click_rate": round(float(frame["clicked"].mean()), 4),
        "purchase_rate": round(float(frame["purchased"].mean()), 4),
        "click_rate_by_position": {
            str(position): round(float(rate), 4) for position, rate in by_position.items()
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = get_config()
    events_path = get_path("events", config)
    splits_dir = get_path("splits_dir", config)
    splits_dir.mkdir(parents=True, exist_ok=True)

    events = load_events(events_path)
    LOG.info("이벤트 로딩: %s (%s rows)", events_path, f"{len(events):,}")

    train_end, valid_end, source = resolve_boundaries(splits_dir, events["timestamp"].dt.tz)
    LOG.info("분할 경계: train < %s <= valid < %s (출처: %s)", train_end, valid_end, source)

    samples = build_samples(events, train_end, valid_end)
    meta: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "events_file": str(events_path),
        "train_end": train_end.isoformat(),
        "valid_end": valid_end.isoformat(),
        "boundary_source": source,
        "label_rule": "같은 세션·상품의 직전 노출에 귀속, 구간 끝 이후 반응은 제외",
    }
    for split, frame in samples.items():
        check_contract(frame, f"ranking_{split}")
        path = splits_dir / f"ranking_{split}.parquet"
        write_parquet_atomic(frame, path)
        meta[split] = {"file": str(path), **summarize(frame)}
        LOG.info(
            "ranking_%s 저장: %s (%s rows, CTR %.3f, CVR %.3f)",
            split,
            path,
            f"{len(frame):,}",
            meta[split].get("click_rate", 0.0),
            meta[split].get("purchase_rate", 0.0),
        )

    meta_path = splits_dir / "ranking_meta.json"
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, meta_path)
    LOG.info("메타 저장: %s", meta_path)


if __name__ == "__main__":
    main()

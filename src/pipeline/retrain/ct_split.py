"""CT training-window split (Part C). Used only by the retrain job (job.py).

The frozen offline protocol (scripts.build_splits, 8:1:1 of the whole log) is for the
one-time offline evaluation. Applied to a CT window it puts train_end at 80% of all history:
with 1M batch events and 100k new ones, train_end lands exactly on the parent's train_end
and none of the new events is trained on (decisions.md "CT 학습 구간").

CT policy (all boundaries chronological; ties stay in the same part, as in build_splits):

- since    = data end of the CURRENT parents (D's trigger rule, trigger.data_end; the
             earliest one when several models are retrained). Events at/after since are the
             new logs the trigger counted.
- base     = the latest min(n_new, retrain_new_log_threshold) new events.
- train_end, valid_end = scripts.build_splits.chronological_boundaries(base, data.split
             train / valid ratios), i.e. Part A's 8:1:1 rule applied to that base only.
- train    = every window event before train_end: all older history + most new events.
  valid    = [train_end, valid_end): the trainers' one-time evaluation, after all train data.
  test     = [valid_end, request cutoff): not read by any trainer. It exists because Part A's
             Two-Tower data script requires purchases in a test part.

The untrained tail (valid + test) is about (1 - train ratio) x threshold, i.e. smaller than
one trigger's worth of logs. The version's data end recorded for D (params.retrain.cutoff)
is train_end, so the tail is counted again as new logs and trained in the next round instead
of being discarded, without immediately re-triggering after activation.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.build_splits import (
    chronological_boundaries,
    split_ratios,
    write_json_atomic,
    write_parquet_atomic,
)
from src.contracts.model_registry import ModelName
from src.contracts.schemas import SplitMeta

logger = logging.getLogger(__name__)

POLICY = "ct_trailing_window_v1"
PARTS = ("train", "valid", "test")
# Event types each model's data preparation / trainer needs in each part. Missing ones fail
# only that model (sparse labels), before any step runs.
#   two_tower: scripts.generate_two_tower_data stops when a part has no purchase
#   deepfm:    ranking samples come from impressions, clicks are later views
#   session_gru: next-view cases need views
REQUIRED_EVENTS: Mapping[ModelName, Mapping[str, tuple[str, ...]]] = {
    "two_tower": {"purchase": PARTS},
    "deepfm": {"impression": ("train", "valid"), "view": ("train", "valid")},
    "session_gru": {"view": ("train", "valid")},
}


class InsufficientDataError(ValueError):
    """The window cannot give a CT split that trains on new events."""


@dataclass(frozen=True)
class CTSplit:
    since: pd.Timestamp
    train_end: pd.Timestamp
    valid_end: pd.Timestamp
    n_new: int
    n_base: int
    parts: dict[str, pd.DataFrame]

    def new_counts(self) -> dict[str, int]:
        return {k: int((p["timestamp"] >= self.since).sum()) for k, p in self.parts.items()}

    def describe(self, request_cutoff: datetime, threshold: int) -> dict[str, Any]:
        window_end = max(p["timestamp"].max() for p in self.parts.values() if len(p))
        new = self.new_counts()
        return {
            "policy": POLICY,
            "request_cutoff": request_cutoff.isoformat(),
            "observed_watermark": window_end.isoformat(),  # last event in the window (< cutoff)
            "new_since": self.since.isoformat(),
            "train_data_end": self.train_end.isoformat(),  # trained on timestamp < this
            "valid_data_end": self.valid_end.isoformat(),
            "n_new": self.n_new,
            "base_events": self.n_base,
            "base_cap": threshold,
            "n": {k: len(p) for k, p in self.parts.items()},
            "new_events": new,  # new logs per part; new_events.train were trained on
            "new_events_untrained": new["valid"] + new["test"],
        }


def ct_split(
    window: pd.DataFrame, since: datetime, threshold: int, config: Mapping[str, Any]
) -> CTSplit:
    """Split a time-sorted CT window (job.training_window) by the CT policy above."""
    train_ratio, valid_ratio = split_ratios(dict(config))
    ts = window["timestamp"]
    if not ts.is_monotonic_increasing:
        raise ValueError("CT window must be sorted by timestamp")
    since_ts = pd.Timestamp(since)
    n_new = int((ts >= since_ts).sum())
    n_base = min(n_new, int(threshold))
    if n_base < 3:
        raise InsufficientDataError(
            f"insufficient new logs: {n_new} events since {since_ts} "
            f"(base {n_base}; at least 3 needed for train / valid / test)"
        )
    base = ts.iloc[len(ts) - n_base :]
    try:
        train_end, valid_end = chronological_boundaries(base, train_ratio, valid_ratio)
    except ValueError as error:  # too few distinct timestamps
        raise InsufficientDataError(f"insufficient new logs: {error}") from error
    # SplitMeta (JSON) keeps microseconds: cut the parts at the value the trainers will read.
    train_end, valid_end = train_end.floor("us"), valid_end.floor("us")
    if not train_end < valid_end:
        raise InsufficientDataError(f"insufficient new logs: empty valid window at {train_end}")
    parts = {
        "train": window.loc[ts < train_end],
        "valid": window.loc[(ts >= train_end) & (ts < valid_end)],
        "test": window.loc[ts >= valid_end],
    }
    split = CTSplit(since_ts, train_end, valid_end, n_new, n_base,
                    {k: p.reset_index(drop=True) for k, p in parts.items()})  # fmt: skip
    if split.new_counts()["train"] == 0:
        raise InsufficientDataError(
            f"no new event before train_end {train_end} (new logs since {since_ts} share "
            "too few timestamps); training would repeat the parent's data"
        )
    return split


def missing_events(split: CTSplit, models: Iterable[ModelName]) -> dict[ModelName, str]:
    """Models whose required event types are absent from a part -> reason."""
    out: dict[ModelName, str] = {}
    for model in models:
        gaps = [
            f"no {event_type} in {part}"
            for event_type, parts in REQUIRED_EVENTS[model].items()
            for part in parts
            if not split.parts[part]["event_type"].eq(event_type).any()
        ]
        if gaps:
            out[model] = "insufficient CT data: " + ", ".join(gaps)
    return out


def write_split(split: CTSplit, data_dir: Path, seed: int) -> SplitMeta:
    """Write {train,valid,test}.parquet + meta.json exactly as scripts.build_splits does."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, part in split.parts.items():
        write_parquet_atomic(part, data_dir / f"{name}.parquet")
    meta = SplitMeta(
        seed=seed,
        train_end=split.train_end.to_pydatetime(),
        valid_end=split.valid_end.to_pydatetime(),
        n_train=len(split.parts["train"]),
        n_valid=len(split.parts["valid"]),
        n_test=len(split.parts["test"]),
    )
    write_json_atomic(data_dir / "meta.json", meta.model_dump(mode="json"))
    logger.info(
        "[CT Job] split (%s): train < %s <= valid < %s <= test | new logs %s",
        POLICY, split.train_end, split.valid_end, split.new_counts(),
    )  # fmt: skip
    return meta

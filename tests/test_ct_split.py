"""CT training-window split (src/pipeline/retrain/ct_split.py) on synthetic events.

Regression for D's report: the retrain job split the whole window 8:1:1 like the frozen
offline protocol, so the new logs that triggered the request landed in valid / test and
were never trained on (decisions.md "CT 학습 구간").
"""

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from scripts.build_splits import chronological_boundaries
from src.contracts.schemas import SplitMeta
from src.pipeline.retrain.ct_split import (
    InsufficientDataError,
    ct_split,
    missing_events,
    write_split,
)

KST = ZoneInfo("Asia/Seoul")
CONFIG = {"data": {"split": {"train": 0.8, "valid": 0.1, "test": 0.1}}}
TYPES = np.array(["impression", "view", "purchase"])


def _window(n: int, seed: int = 0) -> pd.DataFrame:
    """n chronological events over 30 days (random times, ns precision), mixed types."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2019-10-01", tz=KST)
    ts = start + pd.to_timedelta(np.sort(rng.uniform(0, 30 * 86400, n)), unit="s")
    return pd.DataFrame(
        {
            "event_id": [f"E{i:07d}" for i in range(n)],
            "event_type": TYPES[np.arange(n) % 3],
            "timestamp": pd.Series(ts),
        }
    )


@pytest.fixture
def old_new() -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """10,000 batch events; the approved versions' split; the TEST slice = new logs."""
    window = _window(10_000)
    parent_train_end, parent_valid_end = chronological_boundaries(window["timestamp"], 0.8, 0.1)
    return window, parent_train_end, parent_valid_end


def test_offline_protocol_reproduces_the_issue(
    old_new: tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp],
) -> None:
    window, parent_train_end, since = old_new
    train_end, _ = chronological_boundaries(window["timestamp"], 0.8, 0.1)  # old job behavior
    new = window["timestamp"] >= since
    assert new.sum() == 1000
    assert train_end == parent_train_end  # retraining would repeat the parent's data
    assert int((new & (window["timestamp"] < train_end)).sum()) == 0


def test_ct_split_trains_on_new_logs_with_later_valid(
    old_new: tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp],
) -> None:
    window, parent_train_end, since = old_new
    split = ct_split(window, since, threshold=500, config=CONFIG)
    train, valid, test = (split.parts[k] for k in ("train", "valid", "test"))
    # base = latest 500 new logs split 8:1:1 -> 400 + 100 + 100; older new logs all train
    assert split.new_counts() == {"train": 900, "valid": 50, "test": 50}
    assert len(train) == 9900 and train["timestamp"].max() < split.train_end
    assert split.train_end > parent_train_end and split.train_end > since
    # chronological separation, no future leakage into train, every event in one part
    assert split.train_end <= valid["timestamp"].min()
    assert valid["timestamp"].max() < split.valid_end <= test["timestamp"].min()
    assert len(train) + len(valid) + len(test) == len(window)
    assert set(train["event_id"]).isdisjoint(valid["event_id"])
    assert set(valid["event_id"]).isdisjoint(test["event_id"])
    # the parent's own VALID period (never trained by the parent) is trained on now
    parent_valid = (window["timestamp"] >= parent_train_end) & (window["timestamp"] < since)
    assert window.loc[parent_valid, "event_id"].isin(train["event_id"]).all()
    assert missing_events(split, ["two_tower", "deepfm", "session_gru"]) == {}


def test_untrained_tail_stays_below_the_trigger_threshold() -> None:
    window = _window(20_000, seed=1)
    since = window["timestamp"].iloc[10_000]  # 10,000 new logs, threshold 2,000
    split = ct_split(window, since, threshold=2000, config=CONFIG)
    tail = split.new_counts()["valid"] + split.new_counts()["test"]
    assert tail == 400 and tail < 2000  # no immediate re-trigger after activation
    # fewer new logs than the threshold (metric_drop / manual): 8:1:1 of the new logs
    small = ct_split(window, window["timestamp"].iloc[19_000], threshold=2000, config=CONFIG)
    assert small.new_counts() == {"train": 800, "valid": 100, "test": 100}


def test_boundaries_round_trip_through_split_meta(tmp_path: Path) -> None:
    window = _window(3000, seed=2)  # nanosecond timestamps
    split = ct_split(window, window["timestamp"].iloc[2000], threshold=1000, config=CONFIG)
    meta = write_split(split, tmp_path, seed=42)
    loaded = SplitMeta.model_validate_json((tmp_path / "meta.json").read_text("utf-8"))
    assert loaded == meta
    for name, cond in (
        ("train", lambda t: t < pd.Timestamp(loaded.train_end)),
        (
            "valid",
            lambda t: (t >= pd.Timestamp(loaded.train_end)) & (t < pd.Timestamp(loaded.valid_end)),
        ),  # fmt: skip
        ("test", lambda t: t >= pd.Timestamp(loaded.valid_end)),
    ):
        part = pd.read_parquet(tmp_path / f"{name}.parquet")
        assert len(part) == getattr(loaded, f"n_{name}") and cond(part["timestamp"]).all()


def test_insufficient_new_logs() -> None:
    window = _window(100, seed=3)
    with pytest.raises(InsufficientDataError, match="insufficient new logs"):
        ct_split(window, window["timestamp"].iloc[98], threshold=1000, config=CONFIG)
    with pytest.raises(InsufficientDataError):  # nothing new at all
        ct_split(window, window["timestamp"].iloc[-1] + timedelta(1), 1000, CONFIG)
    same = window.copy()
    same.loc[90:, "timestamp"] = same["timestamp"].iloc[90]  # new logs share one timestamp
    with pytest.raises(InsufficientDataError):
        ct_split(same, same["timestamp"].iloc[90], threshold=1000, config=CONFIG)


def test_sparse_event_types_fail_only_the_affected_model() -> None:
    window = _window(1000, seed=4)
    window.loc[window.index >= 900, "event_type"] = "view"  # no purchase/impression late
    split = ct_split(window, window["timestamp"].iloc[500], threshold=1000, config=CONFIG)
    missing = missing_events(split, ["two_tower", "deepfm", "session_gru"])
    assert set(missing) == {"two_tower", "deepfm"}
    assert "no purchase in valid" in missing["two_tower"]
    assert "no impression in valid" in missing["deepfm"]


def test_unsorted_window_is_refused() -> None:
    window = _window(100).iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        ct_split(window, datetime(2019, 10, 20, tzinfo=KST), 1000, CONFIG)


def test_monitor_imports_do_not_need_scripts() -> None:
    """scripts/ is not in the Docker image that runs D's monitor (it imports job.py)."""
    code = (
        "import sys, src.pipeline.monitor.trigger, src.pipeline.monitor.compare, "
        "src.pipeline.retrain.job; "
        "assert not any(m == 'scripts' or m.startswith('scripts.') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


def test_train_end_ties_are_counted_as_new_by_the_trigger() -> None:
    """CT train is `< train_end`; D counts new logs with `>= cutoff` (= train_end)."""
    from src.pipeline.monitor.trigger import count_new_logs

    window = _window(1000, seed=5)
    since = window["timestamp"].iloc[500]
    first = ct_split(window, since, threshold=1000, config=CONFIG)
    tied = window.copy()  # several events exactly at train_end, before and after its index
    at = int((window["timestamp"] < first.train_end).sum())
    tied.loc[at - 3 : at + 3, "timestamp"] = first.train_end
    split = ct_split(tied, since, threshold=1000, config=CONFIG)
    assert split.train_end == first.train_end
    assert (split.parts["train"]["timestamp"] < split.train_end).all()
    assert (split.parts["valid"]["timestamp"] == split.train_end).sum() == 7
    untrained = len(split.parts["valid"]) + len(split.parts["test"])
    assert count_new_logs(tied["timestamp"], split.train_end.to_pydatetime()) == untrained

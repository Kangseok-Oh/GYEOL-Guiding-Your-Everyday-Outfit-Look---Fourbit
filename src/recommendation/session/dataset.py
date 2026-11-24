"""Next-view training/evaluation cases from the event log (Part C).

One case per VIEW event v whose user's FeatureStore state, just before v, already holds
at least one click of v's session:
    prefix = state.session_clicks before v   (exactly what SessionState.recent_clicks
                                              would carry if recommend() ran then)
    target = (category_l1, category_l3) cell of v's product
The state comes from the shared Part C FeatureUpdater (src/features/updater.py) applied
in time order to every event of the user strictly before v, so the prefix never contains
v or anything later (no future leakage) and resets when the session changes.

Callers pass only the event splits they may use (TRAIN, or TRAIN+VALID to build VALID
cases) and filter cases by target time; test files are never read here.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Event, EventType, Product
from src.features.updater import HistoryFeatureUpdater

EVENT_COLUMNS = ["event_id", "user_id", "session_id", "event_type", "product_id", "timestamp"]


@dataclass(frozen=True)
class SessionCase:
    user_id: str
    session_id: str
    timestamp: pd.Timestamp
    prefix: tuple[str, ...]  # product IDs, oldest -> newest
    target: str  # product ID of the next view


def read_events(paths: Sequence[str]) -> pd.DataFrame:
    frame = pd.concat([pd.read_parquet(p, columns=EVENT_COLUMNS) for p in paths], ignore_index=True)
    if frame["timestamp"].dt.tz is None:
        raise ValueError("Event timestamps must be timezone-aware.")
    return frame.sort_values(["user_id", "timestamp", "event_id"], kind="stable").reset_index(
        drop=True
    )


def build_cases(events: pd.DataFrame, updater: HistoryFeatureUpdater) -> list[SessionCase]:
    """Replay each user's events in order; emit a case before every VIEW with a prefix."""
    cases: list[SessionCase] = []
    for user_id, group in events.groupby("user_id", sort=True):
        state = OnlineUserFeatures(user_id=str(user_id))
        for row in group.itertuples(index=False):
            product = None if pd.isna(row.product_id) else str(row.product_id)
            if (
                product is not None
                and row.event_type == "view"
                and state.session_id == row.session_id
                and state.session_clicks
            ):
                cases.append(
                    SessionCase(
                        str(user_id),
                        str(row.session_id),
                        row.timestamp,
                        tuple(state.session_clicks),
                        product,
                    )  # fmt: skip
                )
            event = Event.model_construct(
                event_id=row.event_id, user_id=str(user_id), session_id=row.session_id,
                event_type=EventType(row.event_type), product_id=product,
                timestamp=row.timestamp.to_pydatetime(),
            )  # fmt: skip
            state = updater.apply(state, event)
    cases.sort(key=lambda c: (c.timestamp, c.user_id))
    return cases


def cases_between(
    cases: Sequence[SessionCase], start: pd.Timestamp | None, end: pd.Timestamp | None
) -> list[SessionCase]:
    """Cases whose target time t satisfies start <= t < end (None = unbounded)."""
    return [
        c for c in cases
        if (start is None or c.timestamp >= start) and (end is None or c.timestamp < end)
    ]  # fmt: skip


def product_index(products: Sequence[Product]) -> dict[str, Product]:
    return {p.product_id: p for p in products}


def pad_batch(rows: Sequence[NDArray[np.int64]]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Right-pad [t_i, 4] arrays into [B, T, 4] + lengths [B] (every t_i >= 1)."""
    lengths = np.asarray([len(r) for r in rows], dtype=np.int64)
    out = np.zeros((len(rows), int(lengths.max()), 4), dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out, lengths

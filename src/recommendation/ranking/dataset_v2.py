"""DeepFM v2 training data: RankingSample rows + point-in-time FeatureStore replay.

For each impression request (user_id, session_id, timestamp; 10 RankingSample rows)
the user state is what the FeatureStore would return when the list was scored: the
shared Part C FeatureUpdater (src/features/updater.py) applied, in time order, to
every event of that user with timestamp strictly before the request. Reactions
(labels) happen after the impression, so a row never sees its own label; later
requests see earlier reactions exactly as serving would.

Leakage guards: the caller passes events and samples that end at the split boundary
it is allowed to use (TRAIN for fitting, + VALID events only to build VALID-row
states); test files are never read here. Labels are RankingSample.clicked as built
by Part A (scripts/build_ranking_samples.py).
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Event, EventType, Product, RankingSample, User
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.ranking.features_v2 import DENSE_FIELDS, MULTI_FIELDS, RankingEncoder

logger = logging.getLogger(__name__)

REQUEST_KEYS = ["user_id", "session_id", "timestamp"]
SAMPLE_COLUMNS = list(RankingSample.model_fields)


@dataclass(frozen=True)
class RankingFrame:
    """Encoded rows. history is per request; request[i] maps row i to its request."""

    single: NDArray[np.int64]
    history: NDArray[np.int64]
    dense_raw: NDArray[np.float64]
    request: NDArray[np.int64]
    position: NDArray[np.int64]
    label: NDArray[np.int64]
    timestamp: NDArray[np.int64]  # epoch microseconds, for chronological splits

    def __len__(self) -> int:
        return len(self.label)

    def subset(self, mask: NDArray[np.bool_]) -> "RankingFrame":
        return RankingFrame(
            single=self.single[mask],
            history=self.history,
            dense_raw=self.dense_raw[mask],
            request=self.request[mask],
            position=self.position[mask],
            label=self.label[mask],
            timestamp=self.timestamp[mask],
        )


def read_samples(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if list(frame.columns) != SAMPLE_COLUMNS:
        raise ValueError(f"{path} columns {list(frame.columns)} != RankingSample {SAMPLE_COLUMNS}.")
    if frame["timestamp"].dt.tz is None:
        raise ValueError(f"{path} timestamps must be timezone-aware.")
    if not frame["clicked"].isin([0, 1]).all():
        raise ValueError(f"{path} clicked must be 0/1.")
    return frame


def read_events(paths: Sequence[Path]) -> pd.DataFrame:
    frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    return frame.sort_values(["user_id", "timestamp", "event_id"], kind="stable").reset_index(
        drop=True
    )


def _event(row: tuple[str, str, str, str, str | None, pd.Timestamp]) -> Event:
    event_id, user_id, session_id, event_type, product_id, timestamp = row
    # Rows come from validated Part A split files; construct without re-validation.
    return Event.model_construct(
        event_id=event_id,
        user_id=user_id,
        session_id=session_id,
        event_type=EventType(event_type),
        product_id=product_id,
        timestamp=timestamp.to_pydatetime(),
    )


def replay_states(
    events: pd.DataFrame,
    requests: pd.DataFrame,
    updater: HistoryFeatureUpdater,
) -> list[OnlineUserFeatures]:
    """State before each request (strictly earlier events), in requests' row order."""
    out: list[OnlineUserFeatures | None] = [None] * len(requests)
    req = requests.reset_index(drop=True)
    order = req.sort_values(["user_id", "timestamp"], kind="stable").index.to_numpy()
    by_user = {u: g for u, g in events.groupby("user_id", sort=False)}
    columns = ["event_id", "user_id", "session_id", "event_type", "product_id", "timestamp"]
    current_user: str | None = None
    rows: list[tuple[str, str, str, str, str | None, pd.Timestamp]] = []
    cursor = 0
    state = OnlineUserFeatures(user_id="")
    for i in order:
        user_id = str(req.at[i, "user_id"])
        when = req.at[i, "timestamp"]
        if user_id != current_user:
            current_user = user_id
            group = by_user.get(user_id)
            rows = [] if group is None else list(group[columns].itertuples(index=False, name=None))
            cursor = 0
            state = OnlineUserFeatures(user_id=user_id)
        while cursor < len(rows) and rows[cursor][5] < when:
            row = rows[cursor]
            product = None if pd.isna(row[4]) else str(row[4])
            state = updater.apply(state, _event((row[0], row[1], row[2], row[3], product, row[5])))
            cursor += 1
        out[i] = state
    return [s for s in out if s is not None]


def build_frame(
    samples: pd.DataFrame,
    events: pd.DataFrame,
    encoder: RankingEncoder,
    products: Sequence[Product],
    users: Sequence[User],
    updater: HistoryFeatureUpdater,
) -> RankingFrame:
    """Encode every sample with the same encode path Ranker.score uses."""
    requests = samples[REQUEST_KEYS].drop_duplicates().reset_index(drop=True)
    states = replay_states(events, requests, updater)
    if len(states) != len(requests):
        raise RuntimeError("Replay produced a different number of states than requests.")
    catalog = encoder.catalog(products)
    by_uid = {u.user_id: u for u in users}
    keyed = samples.merge(requests.reset_index(names="request"), on=REQUEST_KEYS, how="left")
    keyed = keyed.sort_values(["request", "position"], kind="stable")
    n = len(keyed)
    limit = encoder.state.history_limit
    single = np.empty((n, len(encoder.table_sizes)), dtype=np.int64)
    dense = np.empty((n, len(DENSE_FIELDS)), dtype=np.float64)
    history = np.zeros((len(requests), len(MULTI_FIELDS), limit), dtype=np.int64)
    start = 0
    for r, group in keyed.groupby("request", sort=True):
        req_index = int(str(r))
        pids = group["product_id"].astype(str).tolist()
        when: datetime = requests.at[req_index, "timestamp"].to_pydatetime()
        user = by_uid.get(str(requests.at[req_index, "user_id"]))
        s, h, d = encoder.raw_request(catalog, user, states[req_index], pids, when)
        end = start + len(pids)
        single[start:end], dense[start:end] = s, d
        history[req_index] = h
        start = end
    return RankingFrame(
        single=single,
        history=history,
        dense_raw=dense,
        request=keyed["request"].to_numpy(dtype=np.int64),
        position=keyed["position"].to_numpy(dtype=np.int64),
        label=keyed["clicked"].to_numpy(dtype=np.int64),
        timestamp=keyed["timestamp"].astype("int64").to_numpy(),
    )


def load_products(path: Path) -> list[Product]:
    return [Product.model_validate(r) for r in pd.read_parquet(path).to_dict("records")]


def load_users(path: Path) -> list[User]:
    """Full User rows (schema requires persona); the encoder never reads persona."""
    return [User.model_validate(r) for r in pd.read_parquet(path).to_dict("records")]

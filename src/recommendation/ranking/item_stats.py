"""Causal item statistics for DeepFM (Part C): historical impressions, clicks, smoothed CTR.

Inputs are observable logs only (impression and view events); no simulator state.

Definitions (item p, prediction time t, knowledge cutoff K):
- known events have timestamp < min(t, K) (strict: the current request's own impressions,
  which share its timestamp, never count);
- an impression of p is an ``impression`` event of p;
- a click of p is an impression whose RankingSample label is 1 under Part A's rule
  (scripts/build_ranking_samples.attach_label: a later ``view`` of p in the same session,
  attributed to the latest strictly earlier impression of p in that session). The click is
  known from its FIRST attributed view, never from the impression time (no late-click leak);
- decayed counts weight each known event by 0.5 ** ((t - t_e) / half_life).

Training rows use K = +inf (statistics as of each request). Evaluation and serving use a
frozen snapshot at K (holdout cut, or SplitMeta.train_end for the released model) that is
stored in the model artifact; at t >= K the snapshot's decayed sums are multiplied by
0.5 ** ((t - K) / half_life), which equals the training definition with known events
< min(t, K). Smoothing prior (mu, a) and standardisation are fitted at the fitting cutoff only.
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

ALL_FEATURES: tuple[str, ...] = (
    "item_log_imps",
    "item_log_clicks",
    "item_ctr_smoothed",
    "item_log_decayed_imps",
    "item_log_decayed_clicks",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "ctr": ("item_ctr_smoothed",),
    "all": ALL_FEATURES,
}
_US = 1_000_000
_MIN_SCALE = 1e-6
FloatArray = NDArray[np.float64]


def to_us(values: pd.Series | pd.DatetimeIndex | Sequence[datetime]) -> NDArray[np.int64]:
    """Aware timestamps -> epoch microseconds (int64)."""
    index = pd.DatetimeIndex(values)
    if index.tz is None:
        raise ValueError("Timestamps must be timezone-aware.")
    out: NDArray[np.int64] = np.asarray(index.as_unit("us").asi8, dtype=np.int64)
    return out


def time_us(value: datetime) -> int:
    return int(to_us([value])[0])


@dataclass(frozen=True)
class ItemStatsSettings:
    feature_set: str
    half_life_days: float
    prior_min_impressions: int
    prior_strength_min: float
    prior_strength_max: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ItemStatsSettings":
        section = config["deepfm"]["item_stats"]
        settings = cls(
            feature_set=str(section["feature_set"]),
            half_life_days=float(section["half_life_days"]),
            prior_min_impressions=int(section["prior_min_impressions"]),
            prior_strength_min=float(section["prior_strength_min"]),
            prior_strength_max=float(section["prior_strength_max"]),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}.")
        if not self.half_life_days > 0 or self.prior_min_impressions < 1:
            raise ValueError("half_life_days must be > 0 and prior_min_impressions >= 1.")
        if not 0 < self.prior_strength_min <= self.prior_strength_max:
            raise ValueError("Need 0 < prior_strength_min <= prior_strength_max.")

    @property
    def features(self) -> tuple[str, ...]:
        return FEATURE_SETS[self.feature_set]

    def as_params(self) -> dict[str, object]:
        return asdict(self)


def click_known_times(events: pd.DataFrame) -> pd.DataFrame:
    """Impression rows with A's click label and the time the click becomes known.

    Returns user_id, session_id, product_id, position, timestamp, clicked, click_ts (NaT if 0).
    """
    columns = ["user_id", "session_id", "product_id", "position", "timestamp"]
    imp = events.loc[events["event_type"] == "impression", columns].reset_index(drop=True)
    imp = imp.rename_axis("imp_row").reset_index()
    views = events.loc[events["event_type"] == "view", ["session_id", "product_id", "timestamp"]]
    right = imp[["imp_row", "session_id", "product_id", "timestamp"]].rename(
        columns={"timestamp": "imp_ts"}
    )
    matched = pd.merge_asof(
        views.sort_values("timestamp"),
        right.sort_values("imp_ts"),
        left_on="timestamp",
        right_on="imp_ts",
        by=["session_id", "product_id"],
        direction="backward",
        allow_exact_matches=False,
    ).dropna(subset=["imp_row"])
    first = matched.groupby("imp_row")["timestamp"].min()
    rows = first.index.to_numpy(dtype=np.int64)
    imp["clicked"] = 0
    imp.loc[rows, "clicked"] = 1
    imp["click_ts"] = pd.Series(pd.NaT, index=imp.index, dtype=imp["timestamp"].dtype)
    imp.loc[rows, "click_ts"] = first.to_numpy()
    return imp.drop(columns="imp_row")


@dataclass(frozen=True)
class ItemSnapshot:
    """Frozen per-item state at knowledge cutoff K; this is what the artifact stores."""

    k_us: int
    product_ids: tuple[str, ...]
    n_imp: FloatArray
    n_click: FloatArray
    d_imp: FloatArray  # sum of 0.5 ** ((K - t_e) / half_life) over known impressions
    d_click: FloatArray
    half_life_days: float

    def __post_init__(self) -> None:
        n = len(self.product_ids)
        arrays = (self.n_imp, self.n_click, self.d_imp, self.d_click)
        if any(a.shape != (n,) for a in arrays):
            raise ValueError("Snapshot arrays must have one entry per product.")
        if len(set(self.product_ids)) != n:
            raise ValueError("Snapshot product IDs must be unique.")
        if any(not np.isfinite(a).all() or (a < 0).any() for a in arrays):
            raise ValueError("Snapshot statistics must be finite and nonnegative.")
        if (self.n_click > self.n_imp).any():
            raise ValueError("Snapshot clicks cannot exceed impressions.")
        object.__setattr__(self, "_row", {p: i for i, p in enumerate(self.product_ids)})

    def raw(self, product_ids: Sequence[str], t_us: int) -> dict[str, FloatArray]:
        """Serving path (snapshot only, no events). Unknown product -> no history."""
        if t_us < self.k_us:
            raise ValueError("Request time precedes the item-statistics snapshot (leakage).")
        row: dict[str, int] = object.__getattribute__(self, "_row")
        idx = np.fromiter((row.get(p, -1) for p in product_ids), dtype=np.int64)
        known = idx >= 0
        safe = np.where(known, idx, 0)
        decay = math.pow(2.0, -(t_us - self.k_us) / (self.half_life_days * 86400.0 * _US))

        def pick(values: FloatArray) -> FloatArray:
            out: FloatArray = np.where(known, values[safe], 0.0)
            return out

        return {
            "n_imp": pick(self.n_imp),
            "n_click": pick(self.n_click),
            "d_imp": pick(self.d_imp) * decay,
            "d_click": pick(self.d_click) * decay,
        }


class ItemEventIndex:
    """Training path: counts / decayed sums over events with timestamp < min(t, K)."""

    def __init__(
        self, impressions: pd.DataFrame, product_ids: Sequence[str], half_life_days: float
    ) -> None:
        if not half_life_days > 0:
            raise ValueError("half_life_days must be > 0.")
        self.product_ids = tuple(product_ids)
        self.codes = {p: i for i, p in enumerate(self.product_ids)}
        if len(self.codes) != len(self.product_ids):
            raise ValueError("Product IDs must be unique.")
        self.half_life_us = half_life_days * 86400.0 * _US
        self.half_life_days = half_life_days
        unknown = set(impressions["product_id"]) - self.codes.keys()
        if unknown:
            raise ValueError(f"Impressions of products outside the catalog: {sorted(unknown)[:5]}")
        clicked = impressions["clicked"].to_numpy() == 1
        t_imp = to_us(impressions["timestamp"])
        t_click = to_us(impressions.loc[clicked, "click_ts"])
        codes = impressions["product_id"].map(self.codes).to_numpy(dtype=np.int64)
        times = np.concatenate([t_imp, t_click]) if len(t_imp) else np.zeros(1, np.int64)
        self.t0 = int(times.min()) - 1
        self.tmax = int(times.max()) + 1
        self.span = self.tmax - self.t0 + 2
        if len(self.product_ids) * self.span >= 2**62:
            raise ValueError("Time span too large for the int64 index.")
        self._imp = self._index(codes, t_imp)
        self._click = self._index(codes[clicked], t_click)

    def _index(self, codes: NDArray[np.int64], t: NDArray[np.int64]) -> dict[str, Any]:
        key = codes * self.span + (t - self.t0)
        order = np.argsort(key, kind="stable")
        key, t = key[order], t[order]
        weight = np.exp2((t - self.tmax) / self.half_life_us)  # (0, 1], no overflow
        cum = np.concatenate([[0.0], np.cumsum(weight)])
        start = np.searchsorted(key, np.arange(len(self.product_ids)) * self.span, "left")
        return {"key": key, "cum": cum, "start": start}

    def _query(
        self,
        ix: dict[str, Any],
        codes: NDArray[np.int64],
        t_known: NDArray[np.int64],
        t_eval: NDArray[np.int64],
    ) -> tuple[FloatArray, FloatArray]:
        tk = np.clip(t_known, self.t0, self.tmax)
        pos = np.searchsorted(ix["key"], codes * self.span + (tk - self.t0), "left")
        start = ix["start"][codes]
        count = (pos - start).astype(np.float64)
        decayed = (ix["cum"][pos] - ix["cum"][start]) * np.exp2(
            (self.tmax - t_eval) / self.half_life_us
        )
        return count, decayed

    def raw(
        self, product_ids: Sequence[str], t_us: NDArray[np.int64], k_us: int | None
    ) -> dict[str, FloatArray]:
        """Statistics for (product, time) rows; k_us=None means as of each row (training)."""
        codes = np.fromiter((self.codes.get(p, -1) for p in product_ids), dtype=np.int64)
        if (codes < 0).any():
            raise ValueError("Unknown product in an item-statistics query.")
        t_known = t_us if k_us is None else np.minimum(t_us, k_us)
        n_imp, d_imp = self._query(self._imp, codes, t_known, t_us)
        n_click, d_click = self._query(self._click, codes, t_known, t_us)
        return {"n_imp": n_imp, "n_click": n_click, "d_imp": d_imp, "d_click": d_click}

    def snapshot(self, k_us: int) -> ItemSnapshot:
        codes = np.arange(len(self.product_ids), dtype=np.int64)
        k = np.full(len(codes), k_us, dtype=np.int64)
        n_imp, d_imp = self._query(self._imp, codes, k, k)
        n_click, d_click = self._query(self._click, codes, k, k)
        return ItemSnapshot(
            k_us, self.product_ids, n_imp, n_click, d_imp, d_click, self.half_life_days
        )


class ItemFeatureState(BaseModel):
    """Fitted item-feature transform (stored in artifact.json)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_version: Literal[1]
    features: list[str]
    prior_mu: float
    prior_strength: float
    half_life_days: float
    mean: list[float]
    scale: list[float]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.features or any(f not in ALL_FEATURES for f in self.features):
            raise ValueError(f"features must be a nonempty subset of {list(ALL_FEATURES)}.")
        if len(self.mean) != len(self.features) or len(self.scale) != len(self.features):
            raise ValueError("One mean/scale per feature.")
        values = [self.prior_mu, self.prior_strength, self.half_life_days, *self.mean, *self.scale]
        if not all(math.isfinite(v) for v in values) or min(self.scale) <= 0:
            raise ValueError("Item feature statistics must be finite with positive scales.")
        if not (0.0 < self.prior_mu < 1.0 and self.prior_strength > 0 and self.half_life_days > 0):
            raise ValueError("Invalid smoothing prior or half-life.")
        return self


def fit_prior(snapshot: ItemSnapshot, settings: ItemStatsSettings) -> tuple[float, float]:
    """Beta prior by the method of moments on items with enough known impressions."""
    total = float(snapshot.n_imp.sum())
    if total <= 0:
        raise ValueError("Cannot fit a CTR prior without impressions.")
    mu = float(snapshot.n_click.sum()) / total
    if not 0.0 < mu < 1.0:
        raise ValueError("Global CTR must be strictly between 0 and 1.")
    enough = snapshot.n_imp >= settings.prior_min_impressions
    strength = settings.prior_strength_max
    if enough.sum() >= 2:
        ctr = snapshot.n_click[enough] / snapshot.n_imp[enough]
        between = float(ctr.var() - np.mean(mu * (1.0 - mu) / snapshot.n_imp[enough]))
        if between > 0:
            strength = mu * (1.0 - mu) / between - 1.0
    strength = float(np.clip(strength, settings.prior_strength_min, settings.prior_strength_max))
    return mu, strength


def transform_raw(
    raw: dict[str, FloatArray], features: Sequence[str], mu: float, a: float
) -> FloatArray:
    def column(name: str) -> FloatArray:
        if name == "item_log_imps":
            return np.log1p(raw["n_imp"])
        if name == "item_log_clicks":
            return np.log1p(raw["n_click"])
        if name == "item_ctr_smoothed":
            return (raw["n_click"] + a * mu) / (raw["n_imp"] + a)
        if name == "item_log_decayed_imps":
            return np.log1p(raw["d_imp"])
        if name == "item_log_decayed_clicks":
            return np.log1p(raw["d_click"])
        raise ValueError(f"Unknown item feature {name!r}.")

    out: FloatArray = np.stack([column(f) for f in features], axis=1).astype(np.float64)
    return out


class ItemFeatureEncoder:
    """Snapshot + fitted transform: product IDs and request time -> standardized item fields."""

    def __init__(self, state: ItemFeatureState, snapshot: ItemSnapshot) -> None:
        if state.half_life_days != snapshot.half_life_days:
            raise ValueError("Snapshot half-life does not match the feature state.")
        self.state = state
        self.snapshot = snapshot
        self._mean = np.asarray(state.mean, dtype=np.float64)
        self._scale = np.asarray(state.scale, dtype=np.float64)

    @classmethod
    def fit(
        cls,
        fit_raw: dict[str, FloatArray],
        snapshot: ItemSnapshot,
        settings: ItemStatsSettings,
    ) -> "ItemFeatureEncoder":
        """Prior from the fitting snapshot, standardisation from the fitting rows' raw stats."""
        if not settings.features:
            raise ValueError("feature_set 'none' has no item features to fit.")
        mu, a = fit_prior(snapshot, settings)
        x = transform_raw(fit_raw, settings.features, mu, a)
        std = x.std(axis=0)
        state = ItemFeatureState(
            format_version=1,
            features=list(settings.features),
            prior_mu=mu,
            prior_strength=a,
            half_life_days=settings.half_life_days,
            mean=[float(v) for v in x.mean(axis=0)],
            scale=[float(s) if s > _MIN_SCALE else 1.0 for s in std],
        )
        return cls(state, snapshot)

    @property
    def n_features(self) -> int:
        return len(self.state.features)

    def scale(self, raw: dict[str, FloatArray]) -> NDArray[np.float32]:
        x = transform_raw(raw, self.state.features, self.state.prior_mu, self.state.prior_strength)
        out: NDArray[np.float32] = np.clip((x - self._mean) / self._scale, -1e4, 1e4).astype(
            np.float32
        )
        return out

    def encode(self, product_ids: Sequence[str], request_time: datetime) -> NDArray[np.float32]:
        """Serving: frozen snapshot only."""
        return self.scale(self.snapshot.raw(product_ids, time_us(request_time)))

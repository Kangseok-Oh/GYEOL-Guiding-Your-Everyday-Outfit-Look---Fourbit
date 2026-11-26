"""인기·트렌딩 집계 (계약: src/contracts/popularity.py).

cold start 폴백(D)과 C의 popular 베이스라인이 같은 함수를 쓴다.
"""

from datetime import datetime, timedelta

import pandas as pd

from src.contracts.popularity import ItemScore, PopularityParams


def _weighted_scores(
    events: pd.DataFrame, start: datetime, end: datetime, params: PopularityParams
) -> pd.Series:
    """[start, end) 구간의 상품별 가중 합 (가중치 없는 이벤트 유형은 제외)."""
    in_window = events.loc[(events["timestamp"] >= start) & (events["timestamp"] < end)]
    weights = {str(k): v for k, v in params.event_weights.items()}
    weighted = in_window["event_type"].astype(str).map(weights)
    scored = in_window.assign(_w=weighted).dropna(subset=["_w", "product_id"])
    return scored.groupby("product_id")["_w"].sum()


def _top(scores: pd.Series, n: int) -> list[ItemScore]:
    df = scores.rename("score").rename_axis("product_id").reset_index()
    df = df.sort_values(["score", "product_id"], ascending=[False, True]).head(n)
    return [
        ItemScore(product_id=str(pid), score=float(s))
        for pid, s in zip(df["product_id"], df["score"], strict=True)
    ]


def popular_scores(events: pd.DataFrame, as_of: datetime, params: PopularityParams) -> pd.Series:
    """인기 점수 전체 (product_id → [as_of - popular_window_days, as_of) 가중 합)."""
    start = as_of - timedelta(days=params.popular_window_days)
    return _weighted_scores(events, start, as_of, params)


def top_items(scores: pd.Series, n: int) -> list[ItemScore]:
    """점수 상위 n개 (동점은 product_id 순)."""
    return _top(scores, n)


def popular_items(
    events: pd.DataFrame, as_of: datetime, n: int, params: PopularityParams
) -> list[ItemScore]:
    return top_items(popular_scores(events, as_of, params), n)


def trending_items(
    events: pd.DataFrame, as_of: datetime, n: int, params: PopularityParams
) -> list[ItemScore]:
    recent_start = as_of - timedelta(days=params.trending_recent_days)
    base_start = recent_start - timedelta(days=params.trending_baseline_days)

    recent = _weighted_scores(events, recent_start, as_of, params)
    recent = recent[recent >= params.trending_min_score]
    if recent.empty:
        return []
    baseline = _weighted_scores(events, base_start, recent_start, params)
    scale = params.trending_recent_days / params.trending_baseline_days
    expected = baseline.reindex(recent.index, fill_value=0.0) * scale
    return _top((recent + 1.0) / (expected + 1.0), n)

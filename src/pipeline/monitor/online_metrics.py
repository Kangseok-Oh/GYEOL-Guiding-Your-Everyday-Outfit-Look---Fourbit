"""CT 모니터 지표: 실시간 로그로 계산하는 서비스 중 HitRate·CTR (D).

decisions.md "CT 모니터 지표 계산".

명세의 monitor_metrics(hitrate_at_50, ctr)를 API가 실제로 내보낸 추천에 대한 반응으로 잰다.
배치 로그는 시뮬레이터 배치 노출 정책의 결과라서 쓰지 않고, 실시간 로그(paths.live_events,
POST /api/events로 받은 것)만 쓴다.

- 추천 1회 = 같은 사용자·세션·시각의 노출(impression) 묶음 (position 순). 실시간 시뮬레이터와
  배치 생성기 모두 한 추천의 노출을 같은 시각으로 기록한다.
- hitrate_at_<k>: 같은 세션에서 그 추천 이후 구매가 있었던 추천 중, 산 상품이 추천 목록 상위 k개에
  있었던 비율. 구매가 없는 추천은 빼는 metrics.hit_rate_at_k 정의 그대로다 (오프라인 평가가
  구매한 사용자만 세는 것과 같다). 노출된 목록 길이(API top_n)가 k보다 짧으면 노출된 만큼만 본다.
- ctr: 노출 중 클릭(view) 비율. 클릭 귀속은 오프라인 평가와 같은 규칙(offline.click_labels).
- 추천 수가 continuous_training.monitor_min_requests보다 적으면 계산하지 않는다. 적은 표본의
  우연한 저하로 재학습을 요청하지 않게 한다.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from src.evaluation.metrics import hit_rate_at_k
from src.evaluation.offline import click_labels

logger = logging.getLogger(__name__)

REQUEST_KEYS = ["user_id", "session_id", "timestamp"]


@dataclass(frozen=True)
class OnlineMetrics:
    n_requests: int
    n_impressions: int
    metrics: dict[str, float] = field(default_factory=dict)  # 표본이 모자라면 비어 있다


def recommendation_lists(window: pd.DataFrame) -> tuple[list[list[str]], list[set[str]]]:
    """추천마다 (노출 상품 목록, 같은 세션에서 그 추천 이후 구매한 상품)."""
    types = window["event_type"].astype(str)
    imp = window.loc[types == "impression", [*REQUEST_KEYS, "product_id", "position"]]
    if imp.empty:
        return [], []
    buys = window.loc[types == "purchase", ["session_id", "product_id", "timestamp"]]
    bought: Mapping[str, pd.DataFrame] = {str(s): g for s, g in buys.groupby("session_id")}
    lists: list[list[str]] = []
    relevant: list[set[str]] = []
    for (_, session, at), group in imp.sort_values([*REQUEST_KEYS, "position"]).groupby(
        REQUEST_KEYS, sort=True
    ):
        lists.append([str(p) for p in group["product_id"]])
        after = bought.get(str(session))
        later = after.loc[after["timestamp"] >= at, "product_id"] if after is not None else []
        relevant.append({str(p) for p in later})
    return lists, relevant


def online_metrics(
    window: pd.DataFrame, k: int, min_requests: int, since: datetime | None = None
) -> OnlineMetrics:
    """window(Event 컬럼, 실시간 로그) 중 since 이후로 hitrate_at_<k>·ctr를 계산한다."""
    if since is not None:
        window = window.loc[window["timestamp"] >= since]
    lists, relevant = recommendation_lists(window)
    n_impressions = sum(len(lst) for lst in lists)
    if len(lists) < min_requests:
        logger.info("[CT Monitor] 실시간 추천 %d건 (< %d건)이라 지표를 계산하지 않는다",
                    len(lists), min_requests)  # fmt: skip
        return OnlineMetrics(len(lists), n_impressions)
    label_end = window["timestamp"].max() + pd.Timedelta(seconds=1)
    labeled = click_labels(window, label_end)
    metrics = {
        f"hitrate_at_{k}": hit_rate_at_k(lists, relevant, k),
        "ctr": float(labeled["clicked"].mean()),
    }
    rounded = {name: round(v, 4) for name, v in metrics.items()}
    logger.info("[CT Monitor] 실시간 추천 %d건 (노출 %d건) 기준 지표: %s",
                len(lists), n_impressions, rounded)  # fmt: skip
    return OnlineMetrics(len(lists), n_impressions, metrics)

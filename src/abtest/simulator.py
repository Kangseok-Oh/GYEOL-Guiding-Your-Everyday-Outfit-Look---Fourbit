"""A/B 실험용 임시 시뮬레이터 (A의 실제 시뮬레이터가 main에 들어오기 전까지 쓴다).

계약 UserSimulator(src/contracts/simulator.py)를 만족하는 가장 단순한 반응 모델이다.
사용자가 과거 로그에서 조회·장바구니·구매한 중분류(category_l2) 비율을 관심도로 보고,
관심 있는 중분류의 상품일수록, 목록 위쪽일수록 더 많이 클릭한다.

클릭 확률 = base_ctr / (1 + position_decay × (순위 - 1)) × (1 + affinity_boost × 관심도)
클릭한 상품은 cart_rate 확률로 장바구니에 담고, 담은 상품은 purchase_rate 확률로 산다.

- 같은 (user_id, now, 추천 목록)이면 같은 반응을 돌려준다 (src.common.seed.make_rng).
- respond 한 번이 세션 하나다. 이벤트·세션 ID는 실험 안에서 순번으로 붙인다.
- 값은 configs/config.yaml의 abtest.affinity_simulator에서 읽는다.
"""

import logging
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pandas as pd
from pydantic import AwareDatetime

from src.common.seed import make_rng
from src.contracts.schemas import Event, EventType

logger = logging.getLogger(__name__)

_INTEREST_EVENTS = ("view", "cart", "purchase")


@dataclass(frozen=True)
class AffinitySettings:
    base_ctr: float
    position_decay: float
    affinity_boost: float
    cart_rate: float
    purchase_rate: float

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "AffinitySettings":
        c = config["abtest"]["affinity_simulator"]
        s = cls(
            base_ctr=float(c["base_ctr"]),
            position_decay=float(c["position_decay"]),
            affinity_boost=float(c["affinity_boost"]),
            cart_rate=float(c["cart_rate"]),
            purchase_rate=float(c["purchase_rate"]),
        )
        for name in ("base_ctr", "cart_rate", "purchase_rate"):
            if not 0.0 <= getattr(s, name) <= 1.0:
                raise ValueError(f"abtest.affinity_simulator.{name}는 0~1 사이여야 한다.")
        if s.position_decay < 0 or s.affinity_boost < 0:
            raise ValueError("position_decay와 affinity_boost는 0 이상이어야 한다.")
        return s


class CategoryAffinitySimulator:
    """사용자별 중분류 관심도로 클릭·장바구니·구매를 만드는 임시 시뮬레이터."""

    def __init__(
        self,
        category_of: Mapping[str, str],
        affinity: Mapping[str, Mapping[str, float]],
        settings: AffinitySettings,
    ) -> None:
        self._category_of = dict(category_of)
        self._affinity = {u: dict(a) for u, a in affinity.items()}
        self._s = settings
        self._next_event = 1
        self._next_session = 1

    @classmethod
    def from_frames(
        cls, events: pd.DataFrame, products: pd.DataFrame, settings: AffinitySettings
    ) -> "CategoryAffinitySimulator":
        """과거 로그(events)와 상품표(products)로 사용자별 중분류 관심도를 만든다."""
        category_of = dict(zip(products["product_id"], products["category_l2"], strict=True))
        acted = events.loc[events["event_type"].isin(_INTEREST_EVENTS), ["user_id", "product_id"]]
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for user_id, product_id in zip(acted["user_id"], acted["product_id"], strict=True):
            category = category_of.get(product_id)
            if category is not None:
                counts[user_id][category] += 1
        affinity = {
            u: {c: n / sum(cnt.values()) for c, n in cnt.items()} for u, cnt in counts.items()
        }
        logger.info("임시 시뮬레이터: 관심도가 있는 사용자 %d명", len(affinity))
        return cls(category_of, affinity, settings)

    def click_probability(self, user_id: str, product_id: str, position: int) -> float:
        """position은 1부터."""
        s = self._s
        interest = self._affinity.get(user_id, {}).get(self._category_of.get(product_id, ""), 0.0)
        p = (
            s.base_ctr
            / (1.0 + s.position_decay * (position - 1))
            * (1.0 + s.affinity_boost * interest)
        )
        return min(p, 1.0)

    def respond(
        self, user_id: str, recommended_ids: Sequence[str], now: AwareDatetime
    ) -> list[Event]:
        rng = make_rng(f"abtest-sim:{user_id}:{now.isoformat()}:{','.join(recommended_ids)}")
        session_id = f"S{self._next_session}"
        self._next_session += 1
        events: list[Event] = []
        second = 0

        def emit(kind: EventType, product_id: str, position: int | None = None) -> None:
            nonlocal second
            events.append(
                Event(
                    event_id=f"E{self._next_event}",
                    user_id=user_id,
                    session_id=session_id,
                    event_type=kind,
                    product_id=product_id,
                    position=position,
                    timestamp=now + timedelta(seconds=second),
                )
            )
            self._next_event += 1
            second += 1

        for i, pid in enumerate(recommended_ids, start=1):
            emit(EventType.IMPRESSION, pid, i)
        for i, pid in enumerate(recommended_ids, start=1):
            if rng.random() >= self.click_probability(user_id, pid, i):
                continue
            emit(EventType.VIEW, pid)
            if rng.random() < self._s.cart_rate:
                emit(EventType.CART, pid)
                if rng.random() < self._s.purchase_rate:
                    emit(EventType.PURCHASE, pid)
        return events

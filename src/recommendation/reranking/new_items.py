"""신규 상품 후보 주입 (D). decisions.md "신규 상품 후보 주입".

ReRanker의 신규 상품 노출 보장은 랭킹 결과(pool) 안에서만 신규 상품을 고른다.
Two-Tower는 클릭 이력이 없는 신규 상품을 거의 후보로 뽑지 않으므로, 후보 생성 뒤에
신규 상품 몇 개를 더해 Ranker가 함께 채점하게 한다. 그중 점수가 가장 높은 것이 보장 자리에 들어간다.

- 신규 상품: 등록 new_item_days일 이내 (기준 시각은 ReRanker와 같은 시계)
- 신규 상품이 주입 수보다 많으면 사용자별로 시드 고정 무작위로 고른다. 모든 사용자에게 같은
  상품만 주입되면 나머지 신규 상품은 노출될 기회가 없다.
- Two-Tower 후보 목록(trace.candidates, Recall@300 평가 대상)에는 넣지 않는다.
"""

import bisect
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Any

from src.common.seed import make_rng
from src.contracts.schemas import Product


class NewItemInjector:
    def __init__(
        self,
        products: Iterable[Product],
        new_item_days: int,
        n: int,
        clock: Callable[[], datetime],
    ) -> None:
        # 등록 시각 오름차순. 신규 구간을 이분 탐색으로 찾는다 (요청마다 전체를 훑지 않음)
        ordered = sorted(products, key=lambda p: (p.registered_at, p.product_id))
        self._ids = [p.product_id for p in ordered]
        self._registered = [p.registered_at for p in ordered]
        self._age = timedelta(days=new_item_days)
        self._n = n
        self._clock = clock

    @classmethod
    def from_config(
        cls, config: dict[str, Any], products: Iterable[Product], clock: Callable[[], datetime]
    ) -> "NewItemInjector":
        rr = config["recommendation"]["reranking"]
        return cls(products, int(rr["new_item_days"]), int(rr["new_item_candidates"]), clock)

    def pick(self, user_id: str, exclude: set[str]) -> list[str]:
        """exclude(이미 후보인 상품)를 뺀 신규 상품을 최대 n개 고른다."""
        if self._n <= 0:
            return []
        now = self._clock()
        start = bisect.bisect_left(self._registered, now - self._age)
        end = bisect.bisect_right(self._registered, now)  # 기준 시각 뒤에 등록된 상품은 아직 없다
        fresh = [pid for pid in self._ids[start:end] if pid not in exclude]
        if len(fresh) <= self._n:
            return fresh
        rng = make_rng(f"reranking.new_item_candidates.{user_id}")
        chosen = rng.choice(len(fresh), size=self._n, replace=False)
        return [fresh[i] for i in sorted(chosen)]

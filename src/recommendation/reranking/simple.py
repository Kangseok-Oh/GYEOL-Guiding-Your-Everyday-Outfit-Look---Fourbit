"""규칙 기반 ReRanker v0 (명세 Stage 3 중 다양성·탐색 슬롯·신규 상품).

- 다양성: 같은 category_l2가 max_same_category_streak개를 넘게 연속으로 나오지 않는다
- 탐색 슬롯: 마지막 exploration_slots개를 상위 목록 밖 후보에서 MAB가 고른다 (mab.py)
- 신규 상품: 등록 new_item_days일 이내 상품이 없으면 하나를 끼워 넣는다
- cold start(이력 5개 미만): cold_start.py가 만든 폴백 목록에도 같은 규칙을 적용한다
"""

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

from src.contracts.recommendation import Reason, RecommendedItem, ScoredItem
from src.recommendation.reranking.mab import MabExplorer


class SimpleReRanker:
    def __init__(
        self,
        max_same_category_streak: int,
        exploration_slots: int,
        new_item_days: int,
        explorer: MabExplorer,
        clock: Callable[[], datetime],
    ) -> None:
        self._max_streak = max_same_category_streak
        self._n_explore = exploration_slots
        self._new_item_age = timedelta(days=new_item_days)
        self._explorer = explorer
        self._clock = clock

    @classmethod
    def from_config(
        cls, config: dict[str, Any], explorer: MabExplorer, clock: Callable[[], datetime]
    ) -> "SimpleReRanker":
        rr = config["recommendation"]["reranking"]
        return cls(
            max_same_category_streak=int(rr["max_same_category_streak"]),
            exploration_slots=int(min(rr["exploration_slots"])),
            new_item_days=int(rr["new_item_days"]),
            explorer=explorer,
            clock=clock,
        )

    def rerank(
        self, user_id: str, scored_items: Sequence[ScoredItem], n: int
    ) -> list[RecommendedItem]:
        pool = sorted(scored_items, key=lambda s: s.score, reverse=True)
        n_explore = min(self._n_explore, max(n - 1, 0))
        picked = self._diverse_pick(pool, n - n_explore, prefix=[])
        reasons = {s.product_id: Reason.PERSONALIZED for s in picked}

        picked, new_id = self._ensure_new_item(picked, pool)
        if new_id is not None:
            reasons[new_id] = Reason.NEW_ITEM

        rest = [s for s in pool if s.product_id not in reasons]
        explored = self._explorer.pick(user_id, rest, n_explore, picked, self._breaks_streak)

        items = [
            RecommendedItem(
                product_id=s.product_id, score=s.score, reason=reasons[s.product_id],
                is_exploration=False,
            )
            for s in picked
        ]  # fmt: skip
        items += [
            RecommendedItem(
                product_id=s.product_id, score=s.score, reason=Reason.MAB_EXPLORATION,
                is_exploration=True,
            )
            for s in explored
        ]  # fmt: skip
        return items

    def _breaks_streak(self, seq: Sequence[ScoredItem], item: ScoredItem) -> bool:
        tail = seq[-self._max_streak :]
        return len(tail) == self._max_streak and all(
            s.category_l2 == item.category_l2 for s in tail
        )

    def _diverse_pick(
        self, pool: Sequence[ScoredItem], k: int, prefix: Sequence[ScoredItem]
    ) -> list[ScoredItem]:
        """자리마다 연속 규칙을 지키는 남은 후보 중 pool 순서상 가장 앞의 것을 고른다.

        규칙을 지킬 후보가 없으면(카테고리가 1종뿐인 경우 등) 남은 것 중 가장 앞의 것을 쓴다.
        """
        remaining = list(pool)
        out: list[ScoredItem] = []
        while remaining and len(out) < k:
            seq = [*prefix, *out]
            idx = next(
                (i for i, item in enumerate(remaining) if not self._breaks_streak(seq, item)), 0
            )
            out.append(remaining.pop(idx))
        return out

    def _ensure_new_item(
        self, picked: list[ScoredItem], pool: Sequence[ScoredItem]
    ) -> tuple[list[ScoredItem], str | None]:
        """신규 상품이 없으면 마지막 자리를 규칙을 지키는 가장 점수 높은 신규 상품으로 바꾼다."""
        cutoff = self._clock() - self._new_item_age
        if not picked or any(s.registered_at >= cutoff for s in picked):
            return picked, None
        chosen = {s.product_id for s in picked}
        head = picked[:-1]
        for s in pool:
            is_candidate = s.product_id not in chosen and s.registered_at >= cutoff
            if is_candidate and not self._breaks_streak(head, s):
                return [*head, s], s.product_id
        return picked, None

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.common.seed import make_rng
from src.contracts.recommendation import Reason, ScoredItem
from src.recommendation.reranking.mab import EpsilonGreedy, MabExplorer
from src.recommendation.reranking.simple import SimpleReRanker

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 11, 1, tzinfo=KST)
OLD = NOW - timedelta(days=30)


def _reranker(exploration_slots: int = 1) -> SimpleReRanker:
    return SimpleReRanker(
        max_same_category_streak=2,
        exploration_slots=exploration_slots,
        new_item_days=7,
        explorer=MabExplorer(EpsilonGreedy(0.1), make_rng("mab")),
        clock=lambda: NOW,
    )


def _item(i: int, cat: str, score: float, registered_at: datetime = OLD) -> ScoredItem:
    return ScoredItem(product_id=f"P{i}", score=score, category_l2=cat, registered_at=registered_at)


def _max_streak(cats: list[str]) -> int:
    best = run = 1
    for a, b in zip(cats, cats[1:], strict=False):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def test_no_three_consecutive_same_category() -> None:
    # 점수 상위가 모두 니트여도 3연속이 나오지 않아야 한다
    items = [_item(i, "니트", 1.0 - i * 0.01) for i in range(10)]
    items += [_item(100 + i, "코트", 0.5 - i * 0.01) for i in range(10)]
    recs = _reranker().rerank("U1", items, 10)
    cats = {it.product_id: it.category_l2 for it in items}
    assert len(recs) == 10
    assert _max_streak([cats[r.product_id] for r in recs]) <= 2


def test_exploration_slot_is_marked() -> None:
    items = [_item(i, f"c{i % 4}", 1.0 - i * 0.01) for i in range(40)]
    recs = _reranker(exploration_slots=1).rerank("U1", items, 10)
    explore = [r for r in recs if r.is_exploration]
    assert len(explore) == 1
    assert explore[0].reason is Reason.MAB_EXPLORATION
    assert len({r.product_id for r in recs}) == 10  # 중복 없음


def test_new_item_is_guaranteed() -> None:
    items = [_item(i, f"c{i % 4}", 1.0 - i * 0.01) for i in range(30)]
    items.append(_item(999, "c9", 0.01, registered_at=NOW - timedelta(days=2)))
    recs = _reranker().rerank("U1", items, 10)
    assert any(r.product_id == "P999" and r.reason is Reason.NEW_ITEM for r in recs)


def test_same_user_gets_same_result() -> None:
    items = [_item(i, f"c{i % 3}", 1.0 - i * 0.01) for i in range(30)]
    assert _reranker().rerank("U7", items, 10) == _reranker().rerank("U7", items, 10)

import copy
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.common.config import get_config
from src.common.settings import get_settings
from src.contracts.recommendation import ScoredItem
from src.contracts.schemas import Event
from src.recommendation.reranking.mab import ArmStats, EpsilonGreedy, MabExplorer, Ucb1
from src.serving.app import app

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 3, 12, tzinfo=KST)
OLD = T0 - timedelta(days=30)


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def _item(pid: str, cat: str, score: float) -> ScoredItem:
    return ScoredItem(product_id=pid, score=score, category_l2=cat, registered_at=OLD)


def _never_breaks(seq: object, item: object) -> bool:
    return False


def _event(i: int, kind: str, pid: str | None, session: str = "S1", user: str = "U1") -> Event:
    extra: dict[str, object] = {"position": 1} if kind == "impression" else {}
    if kind == "search":
        extra = {"query": "니트"}
    return Event(event_id=f"E{i}", user_id=user, session_id=session, event_type=kind,
                 product_id=pid, timestamp=T0 + timedelta(seconds=i), **extra)  # fmt: skip


def test_epsilon_zero_exploits_best_mean() -> None:
    stats = {"니트": ArmStats(10, 1.0), "코트": ArmStats(10, 6.0)}
    policy = EpsilonGreedy(0.0)
    assert {policy.choose(["니트", "코트"], stats, _rng()) for _ in range(20)} == {"코트"}


def test_epsilon_one_explores_all_arms() -> None:
    stats = {"니트": ArmStats(10, 1.0), "코트": ArmStats(10, 6.0)}
    rng = _rng()
    picks = Counter(EpsilonGreedy(1.0).choose(["니트", "코트"], stats, rng) for _ in range(200))
    assert set(picks) == {"니트", "코트"}


def test_ucb_tries_unpulled_arm_first_then_balances() -> None:
    stats = {"니트": ArmStats(5, 4.0)}
    assert Ucb1().choose(["니트", "코트"], stats, _rng()) == "코트"
    # 평균은 낮아도 거의 안 당긴 팔은 보너스로 선택된다
    stats = {"니트": ArmStats(100, 60.0), "코트": ArmStats(1, 0.0)}
    assert Ucb1().choose(["니트", "코트"], stats, _rng()) == "코트"


def test_pick_takes_top_item_of_chosen_arm_and_respects_rule() -> None:
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng())
    pool = [_item("P1", "니트", 0.9), _item("P2", "니트", 0.8), _item("P3", "코트", 0.1)]

    def no_knit(seq: object, item: ScoredItem) -> bool:
        return item.category_l2 == "니트"

    assert [s.product_id for s in explorer.pick("U1", pool, 1, [], no_knit)] == ["P3"]
    assert [s.product_id for s in explorer.pick("U1", pool, 1, [], _never_breaks)] in (
        ["P1"],
        ["P3"],
    )


def test_view_after_impression_in_same_session_rewards_one() -> None:
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng())
    [chosen] = explorer.pick("U1", [_item("P1", "니트", 0.5)], 1, [], _never_breaks)
    explorer.observe([_event(1, "impression", chosen.product_id), _event(2, "view", "P1")])
    assert explorer.stats()["니트"] == ArmStats(1, 1.0)


def test_session_change_without_view_rewards_zero() -> None:
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng())
    explorer.pick("U1", [_item("P1", "니트", 0.5)], 1, [], _never_breaks)
    explorer.observe([_event(1, "impression", "P1"), _event(2, "search", None, session="S2")])
    assert explorer.stats()["니트"] == ArmStats(1, 0.0)


def test_unconfirmed_exposure_is_not_learned() -> None:
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng())
    explorer.pick("U1", [_item("P1", "니트", 0.5)], 1, [], _never_breaks)
    # impression 없이 view만 오거나, 다른 사용자의 이벤트는 보상으로 치지 않는다
    explorer.observe([_event(1, "view", "P1"), _event(2, "impression", "P1", user="U2")])
    assert explorer.stats() == {}


def test_rewards_shift_exploitation() -> None:
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng())
    knit, coat = _item("P1", "니트", 0.9), _item("P2", "코트", 0.1)

    explorer.pick("U1", [knit], 1, [], _never_breaks)  # 니트: 노출 후 클릭 없이 세션 종료 → 0
    explorer.observe([_event(1, "impression", "P1", user="U1"),
                      _event(2, "search", None, session="S2", user="U1")])  # fmt: skip
    explorer.pick("U2", [coat], 1, [], _never_breaks)  # 코트: 노출 후 클릭 → 1
    explorer.observe([_event(3, "impression", "P2", user="U2"),
                      _event(4, "view", "P2", user="U2")])  # fmt: skip

    assert explorer.stats() == {"니트": ArmStats(1, 0.0), "코트": ArmStats(1, 1.0)}
    assert [s.product_id for s in explorer.pick("U9", [knit, coat], 1, [], _never_breaks)] == ["P2"]


def test_from_config_selects_policy() -> None:
    config = copy.deepcopy(get_config())
    config["recommendation"]["reranking"]["mab_algorithm"] = "ucb"
    MabExplorer.from_config(config)
    config["recommendation"]["reranking"]["mab_algorithm"] = "thompson"
    with pytest.raises(ValueError, match="mab_algorithm"):
        MabExplorer.from_config(config)


def test_events_api_feeds_mab_reward() -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEATURE_STORE_BACKEND", "memory")
        get_settings.cache_clear()
        with TestClient(app) as client:
            recs = client.get("/api/recommend", params={"user_id": "U501"}).json()
            explored = next(r for r in recs["recommendations"] if r["is_exploration"])
            pid = explored["product_id"]
            events = [
                {"event_id": "E1", "user_id": "U501", "session_id": "S1",
                 "event_type": "impression", "product_id": pid, "position": 10,
                 "timestamp": "2026-11-03T12:00:00+09:00"},
                {"event_id": "E2", "user_id": "U501", "session_id": "S1",
                 "event_type": "view", "product_id": pid,
                 "timestamp": "2026-11-03T12:00:05+09:00"},
            ]  # fmt: skip
            assert client.post("/api/events", json={"events": events}).status_code == 200
            stats = client.app.state.services.feedback_sink.stats()  # type: ignore[attr-defined]
    get_settings.cache_clear()
    assert sum(s.reward_sum for s in stats.values()) == 1.0


class _RecordingStore:
    def __init__(self, initial: dict[str, ArmStats]) -> None:
        self.initial = initial
        self.added: list[tuple[str, float]] = []

    def load(self) -> dict[str, ArmStats]:
        return {a: ArmStats(s.pulls, s.reward_sum) for a, s in self.initial.items()}

    def add(self, arm: str, reward: float) -> None:
        self.added.append((arm, reward))


def test_stats_store_seeds_stats_and_receives_rewards() -> None:
    store = _RecordingStore({"코트": ArmStats(10, 6.0)})
    explorer = MabExplorer(EpsilonGreedy(0.0), _rng(), store)
    assert explorer.stats() == {"코트": ArmStats(10, 6.0)}  # 재시작 전 통계로 시작한다

    knit, coat = _item("P1", "니트", 0.9), _item("P2", "코트", 0.1)
    assert [s.product_id for s in explorer.pick("U1", [knit, coat], 1, [], _never_breaks)] == ["P2"]
    explorer.observe([_event(1, "impression", "P2"), _event(2, "view", "P2")])
    assert store.added == [("코트", 1.0)]
    assert explorer.stats()["코트"] == ArmStats(11, 7.0)

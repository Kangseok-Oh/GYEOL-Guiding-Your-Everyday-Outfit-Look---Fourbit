"""Part C HistoryFeatureUpdater: contract rules plus differential parity with D's stub."""

import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.contracts.features import FeatureUpdater, OnlineUserFeatures
from src.contracts.schemas import Event
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import RECENT_VIEWS_LIMIT, HistoryFeatureUpdater
from src.serving import stubs
from src.serving.stubs import StubFeatureUpdater

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2019, 10, 1, 12, tzinfo=KST)
TYPES = ["impression", "search", "view", "cart", "purchase"]


def _event(i: int, user: str, session: str, kind: str, seconds: int, product: int) -> Event:
    if kind == "search":
        return Event(event_id=f"E{i}", user_id=user, session_id=session, event_type=kind,
                     query="니트", timestamp=T0 + timedelta(seconds=seconds))  # fmt: skip
    return Event(
        event_id=f"E{i}",
        user_id=user,
        session_id=session,
        event_type=kind,
        product_id=f"P{product}",
        position=1 + product % 10 if kind == "impression" else None,
        timestamp=T0 + timedelta(seconds=seconds),
    )


def _stream(seed: int, n: int = 400, users: int = 3) -> list[Event]:
    """Random multi-user stream: session switches (incl. returning to an old session),
    every event type, repeated products, tied and decreasing timestamps."""
    rng = random.Random(seed)
    sessions = {f"U{u}": f"S{u}00" for u in range(users)}
    events: list[Event] = []
    for i in range(n):
        user = f"U{rng.randrange(users)}"
        roll = rng.random()
        if roll < 0.08:
            sessions[user] = f"S{rng.randrange(1000)}"  # new or previously used session
        kind = rng.choices(TYPES, weights=[5, 1, 4, 2, 1])[0]
        events.append(
            _event(i, user, sessions[user], kind, rng.randrange(n // 2), rng.randrange(30))
        )
    return events


def test_cap_matches_stub_constant() -> None:
    assert (
        RECENT_VIEWS_LIMIT == stubs.RECENT_VIEWS_LIMIT == HistoryFeatureUpdater().recent_views_limit
    )


def test_is_a_feature_updater() -> None:
    updater: FeatureUpdater = HistoryFeatureUpdater()
    assert updater.apply(OnlineUserFeatures(user_id="U1"), _event(1, "U1", "S1", "view", 0, 1))


@pytest.mark.parametrize("seed", range(20))
def test_stepwise_identical_to_stub(seed: int) -> None:
    ours, stub = HistoryFeatureUpdater(), StubFeatureUpdater()
    states_a: dict[str, OnlineUserFeatures] = {}
    states_b: dict[str, OnlineUserFeatures] = {}
    for event in _stream(seed):  # applied in the given (unsorted) order
        uid = event.user_id
        before = states_a.get(uid, OnlineUserFeatures(user_id=uid))
        snapshot = before.model_copy(deep=True)
        states_a[uid] = ours.apply(before, event)
        states_b[uid] = stub.apply(states_b.get(uid, OnlineUserFeatures(user_id=uid)), event)
        assert states_a[uid] == states_b[uid]
        assert before == snapshot  # input state is never mutated


def test_duplicate_events_behave_like_stub() -> None:
    event = _event(1, "U1", "S1", "view", 0, 7)
    ours, stub = OnlineUserFeatures(user_id="U1"), OnlineUserFeatures(user_id="U1")
    for _ in range(3):
        ours = HistoryFeatureUpdater().apply(ours, event)
        stub = StubFeatureUpdater().apply(stub, event)
    assert ours == stub
    assert ours.recent_views == ["P7", "P7", "P7"] and ours.n_events_total == 3


@pytest.mark.parametrize("seed", range(10))
def test_identical_through_real_in_memory_store(seed: int) -> None:
    events = _stream(seed, n=600, users=5)
    shuffled = events[:]
    random.Random(seed).shuffle(shuffled)
    duplicated = shuffled + shuffled[: len(shuffled) // 4]
    a = InMemoryFeatureStore(HistoryFeatureUpdater())
    b = InMemoryFeatureStore(StubFeatureUpdater())
    # Incremental batches, including duplicates and out-of-order arrival.
    for start in range(0, len(duplicated), 97):
        batch = duplicated[start : start + 97]
        a.ingest(batch)
        b.ingest(batch)
        for uid in [f"U{u}" for u in range(6)]:  # U5 never appears: empty default state
            assert a.get(uid) == b.get(uid)


def test_contract_rules() -> None:
    updater = HistoryFeatureUpdater()
    state = OnlineUserFeatures(user_id="U1")
    seq = [
        _event(1, "U1", "S1", "impression", 0, 1),
        _event(2, "U1", "S1", "search", 1, 0),
        _event(3, "U1", "S1", "view", 2, 1),
        _event(4, "U1", "S1", "cart", 3, 1),
        _event(5, "U1", "S2", "view", 4, 2),
    ]
    for e in seq:
        state = updater.apply(state, e)
    assert state.n_events_total == 4  # impression excluded
    assert state.session_id == "S2" and state.session_clicks == ["P2"]  # reset on new session
    assert state.recent_views == ["P1", "P2"]  # survives the session change
    assert state.updated_at == seq[-1].timestamp


def test_recent_views_cap_keeps_newest() -> None:
    updater = HistoryFeatureUpdater()
    state = OnlineUserFeatures(user_id="U1")
    for i in range(RECENT_VIEWS_LIMIT + 5):
        state = updater.apply(state, _event(i, "U1", "S1", "view", i, i))
    assert state.recent_views == [f"P{i}" for i in range(5, RECENT_VIEWS_LIMIT + 5)]
    assert state.session_click_count == RECENT_VIEWS_LIMIT + 5  # session clicks are uncapped


@pytest.mark.parametrize("bad", [0, -1, True, 2.0])
def test_rejects_invalid_limit(bad: object) -> None:
    with pytest.raises(ValueError):
        HistoryFeatureUpdater(bad)  # type: ignore[arg-type]

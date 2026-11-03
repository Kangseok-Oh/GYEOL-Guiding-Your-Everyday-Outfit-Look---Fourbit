from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Event
from src.serving.stubs import StubFeatureUpdater

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 3, 12, tzinfo=KST)


def test_history_count_excludes_impressions() -> None:
    events = [
        Event(event_id="E1", user_id="U1", session_id="S1", event_type="impression",
              product_id="P1", position=1, timestamp=T0),
        Event(event_id="E2", user_id="U1", session_id="S1", event_type="impression",
              product_id="P2", position=2, timestamp=T0),
        Event(event_id="E3", user_id="U1", session_id="S1", event_type="search",
              query="검정 니트", timestamp=T0 + timedelta(seconds=1)),
        Event(event_id="E4", user_id="U1", session_id="S1", event_type="view",
              product_id="P1", timestamp=T0 + timedelta(seconds=2)),
    ]  # fmt: skip
    updater = StubFeatureUpdater()
    state = OnlineUserFeatures(user_id="U1")
    for e in events:
        state = updater.apply(state, e)
    assert state.n_events_total == 2

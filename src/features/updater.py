"""Part C FeatureUpdater (contract: src/contracts/features.py).

v1 deliberately reproduces Part D's StubFeatureUpdater (src/serving/stubs.py) exactly,
so swapping the stub for this class changes no serving or offline-runner behavior:

- a new session_id resets session_clicks; the state then adopts the event's session_id
- only VIEW events with a product_id append to session_clicks and recent_views
- recent_views keeps the newest RECENT_VIEWS_LIMIT entries (oldest -> newest)
- n_events_total counts every non-impression event (decisions.md "행동 이력 수 정의")
- updated_at is the applied event's timestamp; events are applied in the order given
  (ordering and de-duplication are the FeatureStore's responsibility, not the updater's)

The pure function is shared by offline training replay and online serving, which is
the contract's training-serving skew guard. Changing the cap or adding fields is a
separate, reviewed change (config PR / contract PR), not part of v1.
"""

from typing import Any

from src.contracts.features import OnlineUserFeatures
from src.contracts.schemas import Event, EventType

# v1 parity with StubFeatureUpdater. Moving this value into configs/config.yaml is pending
# the shared-config PR; it must not change before that PR is approved.
RECENT_VIEWS_LIMIT = 20


class HistoryFeatureUpdater:
    """Pure, stateless FeatureUpdater: returns a new state and never mutates its input."""

    def __init__(self, recent_views_limit: int = RECENT_VIEWS_LIMIT) -> None:
        if type(recent_views_limit) is not int or recent_views_limit < 1:
            raise ValueError("recent_views_limit must be a positive int.")
        self._limit = recent_views_limit

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HistoryFeatureUpdater":
        """Cap from configs/config.yaml features.recent_views_limit (shared-config PR)."""
        return cls(int(config["features"]["recent_views_limit"]))

    @property
    def recent_views_limit(self) -> int:
        return self._limit

    def apply(self, state: OnlineUserFeatures, event: Event) -> OnlineUserFeatures:
        """Apply one event; see the module docstring for the exact rules."""
        new_session = event.session_id != state.session_id
        is_impression = event.event_type is EventType.IMPRESSION
        session_clicks = [] if new_session else list(state.session_clicks)
        recent_views = list(state.recent_views)
        if event.event_type is EventType.VIEW and event.product_id is not None:
            session_clicks.append(event.product_id)
            recent_views = (recent_views + [event.product_id])[-self._limit :]
        return state.model_copy(
            update={
                "session_id": event.session_id,
                "session_clicks": session_clicks,
                "session_click_count": len(session_clicks),
                "recent_views": recent_views,
                "n_events_total": state.n_events_total + int(not is_impression),
                "updated_at": event.timestamp,
            }
        )

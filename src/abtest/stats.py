"""팔별 반응 집계 (CTR / CVR).

비율은 사용자 단위가 아니라 노출 단위로 계산한다. 스키마 주석의 CTR 정의가
"view / impression"이고(src/contracts/schemas.py EventType.VIEW), RankingSample의
purchased(CVR 타깃)도 노출 1건 단위라 같은 기준으로 맞춘다.

시뮬레이터 계약(src/contracts/simulator.py)상 respond가 돌려주는 purchase는
노출된 상품에 대해서만 발생하므로, "노출이 구매로 이어진 비율"은
purchase 이벤트 수 / impression 수로 계산할 수 있다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from src.contracts.schemas import Event, EventType


@dataclass
class ArmResult:
    """한 팔(추천 전략)에 배정된 사용자 반응의 집계."""

    name: str
    users: int = 0  # 이 팔에 배정된 고유 사용자 수
    impressions: int = 0
    views: int = 0
    carts: int = 0
    purchases: int = 0
    recommended: int = 0  # 추천 목록에 실린 상품 수 (impression과 다를 수 있다)
    exploration_items: int = 0  # 그중 MAB 탐색 슬롯 상품 수

    @property
    def ctr(self) -> float:
        """view / impression (스키마 주석의 CTR 정의)."""
        return self.views / self.impressions if self.impressions else 0.0

    @property
    def cvr(self) -> float:
        """purchase / impression. 노출된 상품만 구매가 발생한다는 계약을 전제로 한다."""
        return self.purchases / self.impressions if self.impressions else 0.0

    @property
    def exploration_rate(self) -> float:
        """탐색 슬롯 상품 수 / 추천 상품 수 (명세 결과표의 MAB Exploration)."""
        return self.exploration_items / self.recommended if self.recommended else 0.0


def add_events(result: ArmResult, events: Sequence[Event]) -> None:
    """한 사용자의 반응 이벤트를 팔 집계에 더한다. search 이벤트는 세지 않는다."""
    for event in events:
        if event.event_type is EventType.IMPRESSION:
            result.impressions += 1
        elif event.event_type is EventType.VIEW:
            result.views += 1
        elif event.event_type is EventType.CART:
            result.carts += 1
        elif event.event_type is EventType.PURCHASE:
            result.purchases += 1

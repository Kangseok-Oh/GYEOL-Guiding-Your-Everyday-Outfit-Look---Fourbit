"""팔별 반응 집계 (CTR / CVR).

두 가지 단위로 센다.

- 사용자 단위 (`user_ctr`, `user_cvr`): 배정된 사용자 중 한 번이라도 클릭(view)·구매한
  사용자의 비율. **유의성 검정은 이 값으로 한다.** 버킷을 사용자 단위로 배정하므로
  독립인 관측 단위도 사용자다. 한 사용자의 노출 수십 건을 독립으로 세면 분산이 작게
  잡혀 p-value가 실제보다 작아진다 (decisions.md "A/B 검정 단위").
- 노출 단위 (`ctr`, `cvr`): 스키마 주석의 CTR 정의(view / impression).
  시뮬레이터 계약상 purchase는 노출된 상품에만 생기므로 purchase / impression으로 센다.
  검정은 사용자를 표본으로 묶어 델타 방법으로 한다 (src/abtest/significance.py compare_ratios).

주 지표는 PRIMARY_METRICS다. 사용자 CTR은 사용자당 노출이 많으면(예: 10개 × 3라운드)
거의 모든 사용자가 한 번은 클릭해 100% 가까이 포화되므로 참고로만 보인다
(decisions.md "A/B 주 지표").
"""

from collections.abc import Sequence
from dataclasses import dataclass

from src.contracts.schemas import Event, EventType

PRIMARY_METRICS = ("user_cvr", "ctr", "cvr")
REFERENCE_METRICS = ("user_ctr",)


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
    viewers: int = 0  # 한 번이라도 view한 고유 사용자 수
    buyers: int = 0  # 한 번이라도 purchase한 고유 사용자 수

    @property
    def user_ctr(self) -> float:
        """클릭한 사용자 / 배정된 사용자 (유의성 검정에 쓰는 CTR)."""
        return self.viewers / self.users if self.users else 0.0

    @property
    def user_cvr(self) -> float:
        """구매한 사용자 / 배정된 사용자 (유의성 검정에 쓰는 CVR)."""
        return self.buyers / self.users if self.users else 0.0

    @property
    def ctr(self) -> float:
        """view / impression (노출 단위 참고 지표, 스키마 주석의 CTR 정의)."""
        return self.views / self.impressions if self.impressions else 0.0

    @property
    def cvr(self) -> float:
        """purchase / impression (노출 단위 참고 지표).

        노출된 상품만 구매가 발생한다는 계약을 전제로 한다.
        """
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

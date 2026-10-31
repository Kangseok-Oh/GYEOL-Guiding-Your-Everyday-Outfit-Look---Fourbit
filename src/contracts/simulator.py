"""시뮬레이터 폐루프 계약 (A → B, D).

A/B 테스트(B), MAB 보상(D), CT 모니터링(D)이 추천 결과에 대한 가상 사용자 반응을 얻을 때 쓴다.
실시간 모드는 이 인터페이스 대신 POST /api/events(src/contracts/api.py)로 이벤트를 보낸다.
"""

from collections.abc import Sequence
from typing import Protocol

from pydantic import AwareDatetime

from src.contracts.schemas import Event


class UserSimulator(Protocol):
    def respond(
        self,
        user_id: str,
        recommended_ids: Sequence[str],
        now: AwareDatetime,
    ) -> list[Event]:
        """추천 목록을 받은 가상 사용자의 반응을 시간순 이벤트로 돌려준다.

        - 첫 이벤트들은 recommended_ids 순서대로의 impression (position 1부터)
        - 이어서 페르소나에 따라 view → cart → purchase가 일부 발생한다
        - 세션은 시뮬레이터가 관리한다 (now 기준으로 세션을 이어가거나 새로 연다)
        - 같은 시드·같은 입력이면 같은 결과를 돌려준다 (src.common.seed.make_rng 사용)
        """
        ...

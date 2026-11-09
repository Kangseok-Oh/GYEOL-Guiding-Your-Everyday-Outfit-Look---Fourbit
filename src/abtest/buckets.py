"""해시 기반 사용자 버킷 할당 (명세: 사용자 버킷 할당, 해시 기반).

내장 hash()는 PYTHONHASHSEED가 프로세스마다 결과를 바꿔 재실행 시 배정이 뒤섞이므로
sha256을 쓴다. experiment를 salt로 넣어 같은 사용자도 실험마다 다르게 섞이고,
같은 실험 안에서는 항상 같은 팔로 돌아간다 (교차 오염 방지).
"""

import hashlib
from collections.abc import Sequence


def assign_arm(experiment: str, user_id: str, arms: Sequence[str]) -> str:
    """user_id를 arms 중 하나에 결정적으로 배정한다.

    arms 순서가 곧 팔 이름이다 (첫 번째가 control이라고 보면 된다).
    같은 (experiment, user_id, arms)면 항상 같은 팔을 돌려준다.
    """
    if not arms:
        raise ValueError("arms는 비어 있으면 안 된다.")
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).digest()
    return arms[int.from_bytes(digest[:8], "big") % len(arms)]

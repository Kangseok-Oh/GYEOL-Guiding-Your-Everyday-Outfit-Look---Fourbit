"""MAB 팔별 통계의 Redis 저장소 (src/recommendation/reranking/mab.py ArmStatsStore 구현).

키: gyeol:mab:stats (해시). 필드 <arm>:pulls(정수), <arm>:reward(실수).
보상 하나는 HINCRBY + HINCRBYFLOAT를 MULTI로 묶어 원자적으로 더한다.
보상마다 쓰는 키라 allkeys-lru 정책에서 지워질 가능성은 낮다.
"""

import redis

from src.recommendation.reranking.mab import ArmStats

STATS_KEY = "gyeol:mab:stats"
_PULLS, _REWARD = ":pulls", ":reward"


class RedisArmStatsStore:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    def load(self) -> dict[str, ArmStats]:
        raw: dict[bytes, bytes] = self._client.hgetall(STATS_KEY)  # type: ignore[assignment]
        stats: dict[str, ArmStats] = {}
        for field, value in raw.items():
            arm, _, kind = field.decode().rpartition(":")
            s = stats.setdefault(arm, ArmStats())
            if f":{kind}" == _PULLS:
                s.pulls = int(value)
            elif f":{kind}" == _REWARD:
                s.reward_sum = float(value)
        return stats

    def add(self, arm: str, reward: float) -> None:
        pipe = self._client.pipeline(transaction=True)
        pipe.hincrby(STATS_KEY, arm + _PULLS, 1)
        pipe.hincrbyfloat(STATS_KEY, arm + _REWARD, reward)
        pipe.execute()

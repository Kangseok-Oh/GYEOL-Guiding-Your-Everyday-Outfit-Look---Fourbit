"""MAB 탐색 슬롯 (명세: Epsilon-Greedy 또는 UCB, 상위 N개 중 1~2개 탐색 슬롯).

- 팔(arm)은 중분류(category_l2)다. 상품 단위는 5만 개라 보상이 거의 쌓이지 않는다.
  통계는 모든 사용자가 공유한다.
- 탐색 슬롯마다 정책이 팔을 고르고, 그 팔에서 점수가 가장 높은 남은 후보를 넣는다.
- 보상 (계약 src/contracts/pipeline.py FeedbackSink v0): 탐색 슬롯 상품의 impression이 들어온 뒤
  같은 세션에서 그 상품의 view가 오면 1, view 없이 그 사용자의 다른 세션 이벤트가 오면 0.
  impression이 오지 않은 탐색 상품(노출 확인 안 됨)은 학습에 쓰지 않는다.

팔별 통계는 stats_store를 주면 거기에 저장한다 (API: Redis, src/feature_store/mab_stats.py).
시작할 때 한 번 읽고, 이후 읽기는 프로세스 메모리 사본으로 하며 보상은 사본과 저장소에 같이 더한다.
API 1 프로세스 기준이다. 여러 워커면 각자 시작 시점 값 + 자기 보상만 본다.
보상 대기 목록(노출 확인 전 탐색 상품)은 메모리에만 두므로 재시작하면 그 보상은 버려진다.
"""

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.common.seed import make_rng
from src.contracts.recommendation import ScoredItem
from src.contracts.schemas import Event, EventType


@dataclass
class ArmStats:
    pulls: int = 0
    reward_sum: float = 0.0

    @property
    def mean(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0


class ArmStatsStore(Protocol):
    """팔별 통계 영구 저장소."""

    def load(self) -> dict[str, ArmStats]: ...

    def add(self, arm: str, reward: float) -> None:
        """pulls += 1, reward_sum += reward (원자적으로)."""
        ...


class BanditPolicy(Protocol):
    def choose(
        self, arms: Sequence[str], stats: dict[str, ArmStats], rng: np.random.Generator
    ) -> str: ...


class EpsilonGreedy:
    """확률 epsilon으로 무작위 팔, 아니면 평균 보상이 가장 높은 팔 (동점은 무작위)."""

    def __init__(self, epsilon: float) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon은 0~1이어야 한다: {epsilon}")
        self._epsilon = epsilon

    def choose(
        self, arms: Sequence[str], stats: dict[str, ArmStats], rng: np.random.Generator
    ) -> str:
        if rng.random() < self._epsilon:
            return arms[int(rng.integers(len(arms)))]
        means = [stats.get(a, ArmStats()).mean for a in arms]
        best = [a for a, m in zip(arms, means, strict=True) if m == max(means)]
        return best[int(rng.integers(len(best)))]


class Ucb1:
    """한 번도 안 당긴 팔 먼저, 그다음 평균 + sqrt(2 ln N / n)이 가장 큰 팔 (동점은 무작위)."""

    def choose(
        self, arms: Sequence[str], stats: dict[str, ArmStats], rng: np.random.Generator
    ) -> str:
        unpulled = [a for a in arms if stats.get(a, ArmStats()).pulls == 0]
        if unpulled:
            return unpulled[int(rng.integers(len(unpulled)))]
        total = sum(stats[a].pulls for a in arms)
        values = [stats[a].mean + math.sqrt(2.0 * math.log(total) / stats[a].pulls) for a in arms]
        best = [a for a, v in zip(arms, values, strict=True) if v == max(values)]
        return best[int(rng.integers(len(best)))]


@dataclass
class _Pending:
    arm: str
    session_id: str | None = None  # impression이 들어오면 채운다


class MabExplorer:
    """탐색 슬롯 선택(ReRanker가 호출)과 보상 반영(FeedbackSink.observe)을 함께 맡는다."""

    def __init__(
        self,
        policy: BanditPolicy,
        rng: np.random.Generator,
        stats_store: ArmStatsStore | None = None,
    ) -> None:
        self._policy = policy
        self._rng = rng
        self._store = stats_store
        self._stats: dict[str, ArmStats] = stats_store.load() if stats_store else {}
        self._pending: dict[str, dict[str, _Pending]] = {}  # user_id → product_id → 대기 중
        self._lock = threading.Lock()

    @classmethod
    def from_config(
        cls, config: dict[str, Any], stats_store: ArmStatsStore | None = None
    ) -> "MabExplorer":
        rr = config["recommendation"]["reranking"]
        algorithm = str(rr["mab_algorithm"])
        policy: BanditPolicy
        if algorithm == "epsilon_greedy":
            policy = EpsilonGreedy(float(rr["epsilon"]))
        elif algorithm == "ucb":
            policy = Ucb1()
        else:
            raise ValueError(
                f"알 수 없는 mab_algorithm {algorithm!r}. 가능한 값: epsilon_greedy, ucb"
            )
        return cls(policy, make_rng("mab"), stats_store)

    def pick(
        self,
        user_id: str,
        pool: Sequence[ScoredItem],
        k: int,
        prefix: Sequence[ScoredItem],
        breaks_rule: Callable[[Sequence[ScoredItem], ScoredItem], bool],
    ) -> list[ScoredItem]:
        """pool(점수 내림차순)에서 탐색 상품 k개를 골라 보상 대기 목록에 올린다.

        breaks_rule(앞 목록, 후보)이 참인 팔은 고르지 않는다 (다양성 규칙).
        규칙을 지킬 팔이 없으면 남은 팔 전체에서 고른다.
        """
        by_arm: dict[str, list[ScoredItem]] = {}
        for item in sorted(pool, key=lambda s: s.score, reverse=True):
            by_arm.setdefault(item.category_l2, []).append(item)

        out: list[ScoredItem] = []
        with self._lock:
            while len(out) < k:
                seq = [*prefix, *out]
                arms = [a for a, items in by_arm.items() if items]
                if not arms:
                    break
                allowed = [a for a in arms if not breaks_rule(seq, by_arm[a][0])] or arms
                arm = self._policy.choose(allowed, self._stats, self._rng)
                out.append(by_arm[arm].pop(0))

            # 노출 확인 전(impression 없음)인 이전 탐색 상품은 새 추천으로 대체된 것으로 본다
            pending = {pid: p for pid, p in self._pending.get(user_id, {}).items()
                       if p.session_id is not None}  # fmt: skip
            pending.update({s.product_id: _Pending(arm=s.category_l2) for s in out})
            self._pending[user_id] = pending
        return out

    def observe(self, events: Sequence[Event]) -> None:
        """FeedbackSink 계약 구현. 같은 사용자의 이벤트는 시간순으로 반영한다."""
        with self._lock:
            for event in sorted(events, key=lambda e: e.timestamp):
                self._apply(event)

    def _apply(self, event: Event) -> None:
        pending = self._pending.get(event.user_id)
        if not pending:
            return
        for pid in list(pending):
            p = pending[pid]
            if p.session_id is not None and p.session_id != event.session_id:
                self._reward(p.arm, 0.0)  # view 없이 세션이 끝남
                del pending[pid]

        target = pending.get(event.product_id or "")
        if target is None:
            return
        if event.event_type is EventType.IMPRESSION and target.session_id is None:
            target.session_id = event.session_id
        elif event.event_type is EventType.VIEW and target.session_id == event.session_id:
            self._reward(target.arm, 1.0)
            del pending[event.product_id or ""]

    def _reward(self, arm: str, reward: float) -> None:
        if self._store is not None:
            self._store.add(arm, reward)
        stats = self._stats.setdefault(arm, ArmStats())
        stats.pulls += 1
        stats.reward_sum += reward

    def stats(self) -> dict[str, ArmStats]:
        """팔별 통계 사본 (대시보드·디버깅용)."""
        with self._lock:
            return {a: ArmStats(s.pulls, s.reward_sum) for a, s in self._stats.items()}

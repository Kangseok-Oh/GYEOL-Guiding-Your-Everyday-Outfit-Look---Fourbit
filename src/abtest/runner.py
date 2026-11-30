"""A/B 테스트 러너 (명세: 두 가지 이상의 추천 전략 비교 + 통계적 유의성 검정).

흐름: 사용자 버킷 할당(해시) → 팔별 전략으로 추천 → 시뮬레이터 respond로 반응 생성
→ FeedbackSink에 피드백 → 팔별 CTR/CVR 집계 → 유의성 검정.

- 실험 중 반응은 feature_store(FeatureStore)에 넣어 세션 클릭·최근 조회가 다음 추천에 바로
  반영되게 한다. 오프라인 러너(src/recommendation/pipeline.py)로 실험하면 그 러너의
  services.feature_store·feedback_sink·get_recommender(name)와 advance를 넘긴다. 추천기가 읽는
  메모리 스토어와 같은 인스턴스라 Redis·실시간 로그(data/live)는 건드리지 않는다.
- advance를 넘기면 요청마다 시뮬레이션 시각(req.now)으로 러너 시계를 옮긴다. 시계는 앞으로만
  가므로 요청은 시각순으로 처리한다. as_of(leakage 기준)는 recommend()에 넘기지 않는다.
- 유의성 검정의 표본은 사용자다. 버킷 배정 단위가 사용자라서 독립인 관측도 사용자다.
  사용자 CVR·CTR은 2x2 검정, 노출 CTR·CVR은 사용자별로 묶은 비율의 델타 방법 z 검정이다
  (src/abtest/stats.py, decisions.md "A/B 검정 단위", "A/B 주 지표").

- 전략은 이름으로 받는다 (계약 src/contracts/pipeline.py의 STRATEGY_*와 같은 이름).
  첫 번째 전략이 control, 나머지가 treatment다.
- 시뮬레이터는 계약 UserSimulator Protocol만 만족하면 된다. A의 실제 시뮬레이터가
  없어도 테스트용 스텁으로 실험 절차 전체를 검증할 수 있다.
- 한 사용자를 여러 번 요청 목록에 넣으면 여러 라운드의 반응을 합산한다
  (같은 사용자는 같은 팔로만 배정된다).
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from pydantic import AwareDatetime

from src.abtest.buckets import assign_arm
from src.abtest.significance import ProportionTest, compare_proportions, compare_ratios
from src.abtest.stats import PRIMARY_METRICS, ArmResult, add_events
from src.common.config import get_config
from src.contracts.features import FeatureStore
from src.contracts.pipeline import FeedbackSink, Recommender
from src.contracts.schemas import EventType
from src.contracts.simulator import UserSimulator

logger = logging.getLogger(__name__)


class ABRequest(NamedTuple):
    """한 번의 추천 노출 요청. 같은 user_id를 여러 번 넣으면 여러 라운드."""

    user_id: str
    now: AwareDatetime


@dataclass
class ABReport:
    """실험 결과. 첫 번째 전략이 control이다."""

    experiment: str
    n_items: int
    arms: list[ArmResult]
    comparisons: list[ProportionTest] = field(default_factory=list)
    # comparisons와 같은 순서의 treatment 전략 이름 (전략이 3개 이상이면 어느 쪽 비교인지 구분한다)
    comparison_arms: list[str] = field(default_factory=list)
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None

    @property
    def control(self) -> ArmResult:
        return self.arms[0]

    def to_dict(self) -> dict[str, object]:
        """JSON 저장·대시보드 로드용."""
        return {
            "experiment": self.experiment,
            "n_items": self.n_items,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "primary_metrics": list(PRIMARY_METRICS),
            "arms": [
                {
                    "name": a.name,
                    "users": a.users,
                    "impressions": a.impressions,
                    "views": a.views,
                    "carts": a.carts,
                    "purchases": a.purchases,
                    "viewers": a.viewers,
                    "buyers": a.buyers,
                    "user_ctr": a.user_ctr,
                    "user_cvr": a.user_cvr,
                    "ctr": a.ctr,
                    "cvr": a.cvr,
                    "exploration_rate": a.exploration_rate,
                }
                for a in self.arms
            ],
            "comparisons": [
                {
                    "treatment": arm,
                    "metric": c.metric,
                    "test": c.test,
                    "control_rate": c.control_rate,
                    "treatment_rate": c.treatment_rate,
                    "diff": c.diff,
                    "lift": c.lift,
                    "p_value": c.p_value,
                    "ci_low": c.ci_low,
                    "ci_high": c.ci_high,
                    "significant": c.significant,
                    "primary": c.metric in PRIMARY_METRICS,
                }
                for c, arm in zip(self.comparisons, self._comparison_arm_names(), strict=True)
            ],
        }

    def _comparison_arm_names(self) -> list[str]:
        if len(self.comparison_arms) == len(self.comparisons):
            return self.comparison_arms
        return [self.arms[-1].name] * len(
            self.comparisons
        )  # 이름이 없으면(전략 2개) treatment는 하나


class ABRunner:
    """전략 이름별 Recommender와 시뮬레이터로 A/B 실험을 돌린다."""

    def __init__(
        self,
        recommenders: Mapping[str, Recommender],
        simulator: UserSimulator,
        *,
        experiment: str,
        feedback: FeedbackSink | None = None,
        feature_store: FeatureStore | None = None,
        advance: Callable[[AwareDatetime], None] | None = None,
        n_items: int = 50,
        test: str | None = None,
        confidence: float | None = None,
    ) -> None:
        names = list(recommenders)
        if len(names) < 2:
            raise ValueError("비교하려면 전략이 2개 이상 필요하다.")
        cfg = get_config().get("abtest", {})
        self._recommenders = dict(recommenders)
        self._simulator = simulator
        self._experiment = experiment
        self._feedback = feedback
        self._feature_store = feature_store
        self._advance = advance
        self._n_items = n_items
        self._test = test or cfg.get("test", "chi_square")
        self._confidence = float(confidence or cfg.get("confidence_level", 0.95))
        self._arms = names

    def run(self, requests: Sequence[ABRequest]) -> ABReport:
        """요청마다 버킷 배정 → 추천 → 반응을 모아 팔별 집계와 검정을 돌려준다."""
        if not requests:
            raise ValueError("requests가 비어 있다.")
        results = {name: ArmResult(name=name) for name in self._arms}
        users: dict[str, set[str]] = {name: set() for name in self._arms}
        viewers: dict[str, set[str]] = {name: set() for name in self._arms}
        buyers: dict[str, set[str]] = {name: set() for name in self._arms}
        # 사용자별 [노출, 클릭, 구매] (노출 단위 지표를 사용자 표본으로 검정하는 데 쓴다)
        per_user: dict[str, dict[str, list[int]]] = {name: {} for name in self._arms}
        started = min(r.now for r in requests)
        ended = max(r.now for r in requests)

        # 시계는 앞으로만 가고 앞선 반응이 뒤 추천에 반영되므로 시각순으로 처리한다
        # (같은 시각은 입력 순서)
        for req in sorted(requests, key=lambda r: r.now):
            if self._advance is not None:
                self._advance(req.now)
            arm = assign_arm(self._experiment, req.user_id, self._arms)
            rec = self._recommenders[arm].recommend(req.user_id, self._n_items)
            ids = [item.product_id for item in rec.items]
            events = self._simulator.respond(req.user_id, ids, req.now)
            if self._feature_store is not None:
                self._feature_store.ingest(events)
            if self._feedback is not None:
                self._feedback.observe(events)

            s = results[arm]
            s.recommended += len(rec.items)
            s.exploration_items += sum(1 for item in rec.items if item.is_exploration)
            users[arm].add(req.user_id)
            add_events(s, events)
            counts = per_user[arm].setdefault(req.user_id, [0, 0, 0])
            for event in events:
                if event.event_type is EventType.IMPRESSION:
                    counts[0] += 1
                elif event.event_type is EventType.VIEW:
                    counts[1] += 1
                    viewers[arm].add(req.user_id)
                elif event.event_type is EventType.PURCHASE:
                    counts[2] += 1
                    buyers[arm].add(req.user_id)
            logger.debug("A/B %s: %s -> %s (%d events)", req.user_id, arm, len(ids), len(events))

        for name, s in results.items():
            s.users = len(users[name])
            s.viewers = len(viewers[name])
            s.buyers = len(buyers[name])

        control = results[self._arms[0]]
        comparisons: list[ProportionTest] = []
        comparison_arms: list[str] = []
        for name in self._arms[1:]:
            t = results[name]
            for metric, succ_c, succ_t in (
                ("user_ctr", control.viewers, t.viewers),
                ("user_cvr", control.buyers, t.buyers),
            ):
                if control.users and t.users:
                    comparison_arms.append(name)
                    comparisons.append(
                        compare_proportions(
                            metric,
                            succ_c,
                            control.users,
                            succ_t,
                            t.users,
                            test=self._test,
                            confidence=self._confidence,
                        )
                    )
            c_rows = list(per_user[self._arms[0]].values())
            t_rows = list(per_user[name].values())
            for metric, col in (("ctr", 1), ("cvr", 2)):
                if _ratio_testable(c_rows) and _ratio_testable(t_rows):
                    comparison_arms.append(name)
                    comparisons.append(
                        compare_ratios(
                            metric,
                            ([r[col] for r in c_rows], [r[0] for r in c_rows]),
                            ([r[col] for r in t_rows], [r[0] for r in t_rows]),
                            confidence=self._confidence,
                        )
                    )
        return ABReport(
            experiment=self._experiment,
            n_items=self._n_items,
            arms=[results[name] for name in self._arms],
            comparisons=comparisons,
            comparison_arms=comparison_arms,
            started_at=started,
            ended_at=ended,
        )


def _ratio_testable(rows: Sequence[list[int]]) -> bool:
    return len(rows) >= 2 and sum(r[0] for r in rows) > 0


def format_report(report: ABReport) -> str:
    """명세 예시 형식의 A/B 테스트 결과 텍스트를 만든다."""
    days = ""
    if report.started_at and report.ended_at:
        days = f"{report.started_at.date()} ~ {report.ended_at.date()}"
    lines = [
        "========== A/B 테스트 결과 ==========",
        f"실험: {report.experiment} | 기간: {days}",
        "샘플 수: " + ", ".join(f"{a.name} {a.users:,}명" for a in report.arms),
        "",
        f"{'Metric':<12}" + "".join(f"{a.name:>14}" for a in report.arms) + f"{'Lift':>10}",
        "-" * 48,
    ]
    rows = (
        ("CVR(사용자)", "user_cvr"),
        ("CTR(노출)", "ctr"),
        ("CVR(노출)", "cvr"),
        ("CTR(사용자)*", "user_ctr"),
        ("MAB Explor.", "exploration_rate"),
    )
    for label, getter in rows:
        row = f"{label:<12}" + "".join(f"{getattr(a, getter):>13.1%}" for a in report.arms)
        lift = next((c for c in report.comparisons if c.metric == getter), None)
        if len(report.arms) > 2:
            lift = None  # treatment가 여럿이면 아래 유의성 줄에 전략별로 쓴다
        row += f"{lift.lift:>+9.0%}" if lift else f"{'-':>10}"
        lines.append(row)
    lines += [
        "* 사용자 CTR은 사용자당 노출이 많으면 포화되어 참고로만 본다.",
        "",
        "통계적 유의성 (표본은 사용자. 노출 CTR·CVR은 사용자별로 묶은 델타 방법):",
    ]
    pairs = zip(report.comparisons, report._comparison_arm_names(), strict=True)
    # 주 지표 먼저, 참고 지표(사용자 CTR)는 뒤에
    ordered = sorted(pairs, key=lambda p: p[0].metric not in PRIMARY_METRICS)
    for c, arm in ordered:
        sig = "유의함" if c.significant else "유의하지 않음"
        who = f"{arm} vs {report.control.name} " if len(report.arms) > 2 else ""
        lines.append(
            f"  - {who}{c.metric.upper()}: p-value {c.p_value:.4f} "
            f"({c.test}, {sig}), {c.confidence:.0%} CI "
            f"[{c.ci_low:+.2%}, {c.ci_high:+.2%}], Lift {c.lift:+.1%}"
            + ("" if c.metric in PRIMARY_METRICS else " (참고)")
        )
    return "\n".join(lines)

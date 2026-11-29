from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.abtest.buckets import assign_arm
from src.abtest.runner import ABRequest, ABRunner, format_report
from src.abtest.significance import RATIO_TEST, compare_proportions, compare_ratios
from src.abtest.stats import ArmResult, add_events
from src.contracts.pipeline import RecommendationResult
from src.contracts.recommendation import Reason, RecommendedItem, SessionState
from src.contracts.schemas import Event, EventType

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 1, 12, tzinfo=KST)
_LIKED = {"P0000000101", "P0000000102", "P0000000103", "P0000000001"}


def _event(i: int, kind: str, pid: str | None, user: str = "U1") -> Event:
    extra: dict[str, object] = {"position": 1} if kind == "impression" else {}
    if kind == "search":
        extra = {"query": "니트"}
    return Event(
        event_id=f"E{i:09d}",
        user_id=user,
        session_id="S000001",
        event_type=EventType(kind),
        product_id=pid,
        timestamp=T0,
        **extra,
    )


# --- buckets ---


def test_assign_arm_is_deterministic() -> None:
    arms = ["control", "treatment"]
    assert assign_arm("exp", "U123", arms) == assign_arm("exp", "U123", arms)


def test_assign_arm_uses_all_arms_roughly_evenly() -> None:
    arms = ["control", "treatment"]
    picks = [assign_arm("exp", f"U{i:05d}", arms) for i in range(2000)]
    share = picks.count("control") / len(picks)
    assert 0.4 < share < 0.6


def test_assign_arm_empty_arms_raises() -> None:
    with pytest.raises(ValueError):
        assign_arm("exp", "U1", [])


# --- stats ---


def test_arm_result_rates_and_zero_division() -> None:
    r = ArmResult(name="x")
    assert r.ctr == 0.0 and r.cvr == 0.0 and r.exploration_rate == 0.0
    assert r.user_ctr == 0.0 and r.user_cvr == 0.0
    r.impressions, r.views, r.purchases = 100, 20, 5
    r.recommended, r.exploration_items = 10, 2
    r.users, r.viewers, r.buyers = 10, 4, 1
    assert r.ctr == 0.2 and r.cvr == 0.05 and r.exploration_rate == 0.2
    assert r.user_ctr == 0.4 and r.user_cvr == 0.1


def test_add_events_counts_types_and_ignores_search() -> None:
    r = ArmResult(name="x")
    events = [
        _event(1, "impression", "P1"),
        _event(2, "impression", "P2"),
        _event(3, "view", "P1"),
        _event(4, "cart", "P1"),
        _event(5, "purchase", "P1"),
        _event(6, "search", None),
    ]
    add_events(r, events)
    assert (r.impressions, r.views, r.carts, r.purchases) == (2, 1, 1, 1)


# --- significance ---


def test_compare_proportions_identical_is_not_significant() -> None:
    c = compare_proportions("ctr", 100, 1000, 100, 1000)
    assert c.p_value == pytest.approx(1.0)
    assert c.diff == 0.0 and not c.significant


def test_compare_proportions_clear_difference_is_significant() -> None:
    c = compare_proportions("cvr", 100, 1000, 200, 1000)
    assert c.p_value < 0.05
    assert c.significant
    assert c.ci_low > 0.0 < c.ci_high  # 차이 구간이 0을 포함하지 않는다
    assert c.lift == pytest.approx(1.0)  # 0.1 -> 0.2 = +100%


def test_chi_square_and_z_test_agree() -> None:
    a = compare_proportions("ctr", 100, 1000, 140, 1000, test="chi_square")
    b = compare_proportions("ctr", 100, 1000, 140, 1000, test="z_test")
    assert a.p_value == pytest.approx(b.p_value, abs=1e-6)


def test_compare_proportions_all_success_or_all_failure() -> None:
    # 두 팔 모두 전부 전환(또는 전혀 전환 안 함)이면 오류 없이 차이 없음으로 본다
    for test in ("chi_square", "z_test"):
        assert compare_proportions("cvr", 10, 10, 20, 20, test=test).p_value == 1.0
        assert compare_proportions("cvr", 0, 10, 0, 20, test=test).p_value == 1.0


def test_compare_ratios_matches_pooled_rate_and_detects_difference() -> None:
    # 사용자 200명씩, 사용자당 노출 10건. control 클릭 2건, treatment 클릭 4건
    control = ([2] * 100 + [2] * 100, [10] * 200)
    treatment = ([3] * 100 + [5] * 100, [10] * 200)
    r = compare_ratios("ctr", control, treatment)
    assert r.test == RATIO_TEST
    assert r.control_rate == pytest.approx(0.2) and r.treatment_rate == pytest.approx(0.4)
    assert r.significant and r.ci_low > 0


def test_compare_ratios_counts_users_not_impressions() -> None:
    """노출을 독립으로 세면 유의하게 나오는 차이도, 사용자 수가 적으면 유의하지 않다."""
    rng_c = ([0, 30], [30, 30])  # 사용자 2명: 한 명은 전부 클릭, 한 명은 하나도 안 함
    rng_t = ([30, 6], [30, 30])
    ratio = compare_ratios("ctr", rng_c, rng_t)
    naive = compare_proportions("ctr", 30, 60, 36, 60)
    assert ratio.p_value > naive.p_value
    assert not ratio.significant


def test_compare_ratios_identical_and_bad_inputs() -> None:
    same = ([1, 2, 3], [5, 5, 5])
    assert compare_ratios("ctr", same, same).p_value == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compare_ratios("ctr", ([1], [5]), same)  # 사용자 1명
    with pytest.raises(ValueError):
        compare_ratios("ctr", ([0, 0], [0, 0]), same)  # 노출 0


def test_compare_proportions_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        compare_proportions("ctr", 0, 0, 1, 10)
    with pytest.raises(ValueError):
        compare_proportions("ctr", 1, 10, 1, 10, test="t_test")
    with pytest.raises(ValueError):
        compare_proportions("ctr", 1, 10, 1, 10, confidence=0.3)


# --- runner ---


class _FixedRecommender:
    """항상 같은 목록을 돌려주는 최소 Recommender."""

    def __init__(self, name: str, pids: list[str], n_explore: int = 0) -> None:
        self.name = name
        self._items = [
            RecommendedItem(
                product_id=pid,
                score=1.0,
                reason=Reason.POPULAR,
                is_exploration=i < n_explore,
            )
            for i, pid in enumerate(pids)
        ]

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        return RecommendationResult(
            user_id=user_id,
            strategy=self.name,
            items=self._items[:n],
            session=SessionState(),
        )


class _LikedOnlySimulator:
    """_LIKED에 든 상품만 view·purchase하는 최소 시뮬레이터.

    마음에 드는 상품이 많을수록 반응하는 사용자가 많다: 목록에 liked가 k개면
    사용자 번호가 (5 - k)의 배수인 사용자만 반응한다 (k=1 → 25%, k=3 → 50%).
    """

    def respond(self, user_id: str, recommended_ids: list[str], now: datetime) -> list[Event]:
        events = [_event(i, "impression", pid, user_id) for i, pid in enumerate(recommended_ids)]
        liked = [pid for pid in recommended_ids if pid in _LIKED]
        if not liked or int(user_id[1:]) % (5 - len(liked)) != 0:
            return events
        events += [_event(100 + i, "view", pid, user_id) for i, pid in enumerate(liked)]
        events += [_event(200 + i, "purchase", pid, user_id) for i, pid in enumerate(liked)]
        return events


class _Sink:
    def __init__(self) -> None:
        self.seen: list[list[Event]] = []

    def observe(self, events: list[Event]) -> None:
        self.seen.append(list(events))


def _runner(sink: _Sink | None = None) -> ABRunner:
    control = _FixedRecommender(
        "control", ["P0000000001", "P0000000002", "P0000000003", "P0000000004"]
    )
    treatment = _FixedRecommender(
        "treatment", ["P0000000101", "P0000000102", "P0000000103", "P0000000104"], n_explore=1
    )
    return ABRunner(
        {"control": control, "treatment": treatment},
        _LikedOnlySimulator(),
        experiment="exp1",
        feedback=sink,
        n_items=4,
        test="z_test",
    )


def test_runner_aggregates_and_compares() -> None:
    sink = _Sink()
    runner = _runner(sink)
    requests = [ABRequest(f"U{i:05d}", T0 + timedelta(hours=i)) for i in range(400)]
    report = runner.run(requests)

    control, treatment = report.arms[0], report.arms[1]
    assert control.users + treatment.users == 400
    assert control.impressions == control.users * 4
    assert control.views == control.viewers * 1  # 반응한 사용자는 liked 1/4개를 본다
    assert treatment.views == treatment.viewers * 3  # liked 3/4개
    assert treatment.exploration_rate == 0.25  # 4개 중 탐색 1개
    assert 0.2 < control.user_ctr < 0.3 and 0.45 < treatment.user_ctr < 0.55

    assert len(sink.seen) == 400  # 요청마다 피드백 전달

    # 검정은 사용자 단위: 분모가 노출 수가 아니라 배정된 사용자 수다
    ctr = next(c for c in report.comparisons if c.metric == "user_ctr")
    assert ctr.control_rate == control.viewers / control.users
    assert ctr.significant and ctr.treatment_rate > ctr.control_rate
    cvr = next(c for c in report.comparisons if c.metric == "user_cvr")
    assert cvr.control_rate == control.buyers / control.users
    assert cvr.significant

    # 노출 CTR·CVR도 검정한다: 비율은 노출 단위 값과 같고 표본은 사용자다
    ictr = next(c for c in report.comparisons if c.metric == "ctr")
    assert ictr.test == RATIO_TEST
    assert ictr.control_rate == pytest.approx(control.ctr)
    assert ictr.treatment_rate == pytest.approx(treatment.ctr)
    assert ictr.significant
    assert any(c.metric == "cvr" for c in report.comparisons)

    text = format_report(report)
    assert "A/B 테스트 결과" in text and "p-value" in text and "CTR(사용자)" in text
    assert "(참고)" in text  # 사용자 CTR은 참고 지표
    data = report.to_dict()
    assert data["experiment"] == "exp1"
    assert data["primary_metrics"] == ["user_cvr", "ctr", "cvr"]
    primary = {c["metric"]: c["primary"] for c in data["comparisons"]}  # type: ignore[union-attr]
    assert primary == {"user_ctr": False, "user_cvr": True, "ctr": True, "cvr": True}
    assert {"user_ctr", "user_cvr", "viewers", "buyers"} <= set(data["arms"][0])  # type: ignore[index]


def test_runner_counts_each_user_once_across_rounds() -> None:
    """여러 라운드를 받아도 사용자 단위 지표에서는 한 사람으로 센다."""
    report = _runner().run([ABRequest("U00004", T0 + timedelta(days=d)) for d in range(5)])
    arm = next(a for a in report.arms if a.users == 1)
    assert arm.impressions == 20  # 노출은 5라운드 x 4개
    assert arm.viewers == 1 and arm.buyers == 1  # 사용자는 한 명


def test_runner_same_user_stays_in_same_arm() -> None:
    """같은 user_id는 여러 라운드에서도 같은 팔에 남는다 (교차 오염 없음)."""
    runner = _runner()
    report = runner.run([ABRequest("U777", T0), ABRequest("U777", T0 + timedelta(days=1))])
    assigned = [a for a in report.arms if a.users == 1]
    assert len(assigned) == 1 and assigned[0].impressions == 8  # 2라운드 x 4개
    assert sorted(a.users for a in report.arms) == [0, 1]


def test_runner_rejects_too_few_strategies() -> None:
    one = {"only": _FixedRecommender("only", ["P0000000001"])}
    with pytest.raises(ValueError):
        ABRunner(one, _LikedOnlySimulator(), experiment="x")


def test_runner_rejects_empty_requests() -> None:
    with pytest.raises(ValueError):
        _runner().run([])


# --- FeatureStore 반영 · 시뮬레이션 시계 ---


class _Store:
    """ingest한 이벤트를 사용자별로 모아 두는 최소 FeatureStore."""

    def __init__(self) -> None:
        self.events: dict[str, list[Event]] = {}

    def get(self, user_id: str) -> object:
        return self.events.get(user_id, [])

    def ingest(self, events: list[Event]) -> None:
        for e in events:
            self.events.setdefault(e.user_id, []).append(e)


class _SessionAwareRecommender:
    """스토어에 이 사용자의 이벤트가 있으면(= 앞선 반응이 반영되면) 다른 목록을 준다."""

    def __init__(self, name: str, store: _Store) -> None:
        self.name = name
        self._store = store
        self.seen_history: list[int] = []

    def recommend(
        self,
        user_id: str,
        n: int,
        as_of: datetime | None = None,
        with_trace: bool = False,
    ) -> RecommendationResult:
        assert as_of is None  # as_of는 leakage 기준이라 러너가 넘기지 않는다
        history = len(self._store.events.get(user_id, []))
        self.seen_history.append(history)
        pids = ["P0000000101"] if history else ["P0000000001"]
        items = [
            RecommendedItem(product_id=p, score=1.0, reason=Reason.POPULAR, is_exploration=False)
            for p in pids
        ]
        return RecommendationResult(
            user_id=user_id, strategy=self.name, items=items[:n], session=SessionState()
        )


def test_runner_ingests_reactions_so_next_round_sees_them() -> None:
    store = _Store()
    recs = {name: _SessionAwareRecommender(name, store) for name in ("control", "treatment")}
    runner = ABRunner(
        recs, _LikedOnlySimulator(), experiment="exp1", feature_store=store, n_items=1
    )
    runner.run([ABRequest("U00004", T0), ABRequest("U00004", T0 + timedelta(hours=1))])
    arm = next(r for r in recs.values() if r.seen_history)
    assert arm.seen_history[0] == 0  # 첫 라운드: 이력 없음
    assert arm.seen_history[1] > 0  # 두 번째 라운드: 첫 라운드 반응이 피처에 반영됨
    assert all(e.user_id == "U00004" for e in store.events["U00004"])


def test_runner_advances_clock_in_time_order() -> None:
    times: list[datetime] = []
    requests = [ABRequest(f"U{i:05d}", T0 + timedelta(hours=h)) for i, h in enumerate((3, 1, 2))]
    report = _runner_with(advance=times.append).run(requests)
    assert times == sorted(r.now for r in requests)
    assert report.started_at == T0 + timedelta(hours=1)


def _runner_with(**kwargs: object) -> ABRunner:
    control = _FixedRecommender("control", ["P0000000001"])
    treatment = _FixedRecommender("treatment", ["P0000000101"])
    return ABRunner(
        {"control": control, "treatment": treatment},
        _LikedOnlySimulator(),
        experiment="exp1",
        n_items=1,
        **kwargs,  # type: ignore[arg-type]
    )


def test_runner_labels_comparisons_by_treatment_with_three_arms() -> None:
    arms = {
        name: _FixedRecommender(name, [f"P{prefix}{i:03d}" for i in range(4)])
        for name, prefix in (("control", "0000000"), ("t1", "0000001"), ("t2", "0000002"))
    }
    runner = ABRunner(arms, _LikedOnlySimulator(), experiment="exp3", n_items=4)
    report = runner.run([ABRequest(f"U{i:05d}", T0 + timedelta(hours=i)) for i in range(300)])
    # treatment마다 사용자 CTR·CVR, 노출 CTR·CVR 4개
    expected = ["t1"] * 4 + ["t2"] * 4
    assert report.comparison_arms == expected
    assert [c.metric for c in report.comparisons[:4]] == ["user_ctr", "user_cvr", "ctr", "cvr"]
    data = report.to_dict()
    assert [c["treatment"] for c in data["comparisons"]] == expected  # type: ignore[index]
    text = format_report(report)
    assert "t1 vs control" in text and "t2 vs control" in text

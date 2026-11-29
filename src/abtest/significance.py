"""두 팔의 전환율 차이에 대한 유의성 검정과 신뢰구간 (명세: Chi-square 또는 Z-test).

검정 방식은 config abtest.test로 고른다 (chi_square | z_test).
2x2 카이제곱과 두 비율 z 검정은 같은 가설을 검정하며, Yates 연속성 보정을 빼면
수학적으로 같은 p-value를 낸다 (chi2 = z^2). 보정을 넣으면 표본이 클수록
보수적이 되어 A/B 관례와 어긋나므로 correction=False로 둔다.

신뢰구간은 차이(treatment - control)에 대한 정규 근사다.

노출 단위 비율(CTR = view / impression 등)은 compare_ratios로 검정한다. 한 사용자의 노출은
서로 독립이 아니므로 노출을 표본으로 세지 않고, 사용자를 표본으로 둔 비율 지표(Σ분자 / Σ분모)의
분산을 델타 방법으로 구해 z 검정한다 (decisions.md "A/B 주 지표").
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats

RATIO_TEST = "delta_z"


@dataclass(frozen=True)
class ProportionTest:
    """두 팔의 비율 비교 결과."""

    metric: str  # "ctr" | "cvr" 등 지표 이름
    test: str  # "chi_square" | "z_test"
    control_rate: float
    treatment_rate: float
    diff: float  # treatment - control
    p_value: float
    ci_low: float
    ci_high: float
    confidence: float

    @property
    def lift(self) -> float:
        """treatment / control - 1. control이 0이면 비교할 수 없으므로 0."""
        return self.diff / self.control_rate if self.control_rate else 0.0

    @property
    def significant(self) -> bool:
        return self.p_value < 1.0 - self.confidence


def compare_proportions(
    metric: str,
    success_control: int,
    n_control: int,
    success_treatment: int,
    n_treatment: int,
    *,
    test: str = "chi_square",
    confidence: float = 0.95,
) -> ProportionTest:
    """control·treatment의 전환율을 비교한다.

    success·n은 같은 단위여야 한다 (A/B 러너는 사용자 수 기준: 전환한 사용자 / 배정된 사용자).
    """
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("두 팔 모두 표본이 있어야 검정할 수 있다.")
    if not 0.5 < confidence < 1.0:
        raise ValueError(f"confidence는 (0.5, 1)이어야 한다: {confidence}")
    if test not in ("chi_square", "z_test"):
        raise ValueError(f"지원하지 않는 검정: {test} (chi_square | z_test)")

    p_c = success_control / n_control
    p_t = success_treatment / n_treatment
    diff = p_t - p_c

    p_pool = (success_control + success_treatment) / (n_control + n_treatment)
    if p_pool in (0.0, 1.0):
        # 두 팔 모두 전부 성공(또는 전부 실패)이면 차이가 없다. 카이제곱 표에 0인 열이
        # 생겨 scipy가 오류를 내므로 여기서 끝낸다.
        p_value = 1.0
    elif test == "chi_square":
        table = [
            [success_control, n_control - success_control],
            [success_treatment, n_treatment - success_treatment],
        ]
        p_value = float(scipy_stats.chi2_contingency(table, correction=False).pvalue)
    else:  # z_test
        se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
        z = diff / se if se > 0 else 0.0
        p_value = float(2 * scipy_stats.norm.sf(abs(z)))

    se_diff = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    z_crit = _z_crit(confidence)
    return ProportionTest(
        metric=metric,
        test=test,
        control_rate=p_c,
        treatment_rate=p_t,
        diff=diff,
        p_value=p_value,
        ci_low=diff - z_crit * se_diff,
        ci_high=diff + z_crit * se_diff,
        confidence=confidence,
    )


def _z_crit(confidence: float) -> float:
    return float(scipy_stats.norm.ppf(0.5 + confidence / 2))


def _ratio_and_var(num: Sequence[float], den: Sequence[float]) -> tuple[float, float]:
    """사용자별 (분자, 분모)로 비율 Σnum / Σden과 그 분산(델타 방법)을 구한다."""
    x = np.asarray(num, dtype=float)
    y = np.asarray(den, dtype=float)
    n = len(y)
    if n < 2 or y.sum() <= 0:
        raise ValueError("사용자 2명 이상, 분모 합이 0보다 커야 검정할 수 있다.")
    ratio = float(x.sum() / y.sum())
    mean_y = float(y.mean())
    cov = np.cov(x, y, ddof=1)
    var = (cov[0, 0] - 2 * ratio * cov[0, 1] + ratio**2 * cov[1, 1]) / (n * mean_y**2)
    return ratio, max(float(var), 0.0)


def compare_ratios(
    metric: str,
    control: tuple[Sequence[float], Sequence[float]],
    treatment: tuple[Sequence[float], Sequence[float]],
    *,
    confidence: float = 0.95,
) -> ProportionTest:
    """사용자 단위로 묶은 비율 지표(예: Σview / Σimpression)의 차이를 z 검정한다.

    control·treatment는 (사용자별 분자, 사용자별 분모)로, 길이는 그 팔의 사용자 수다.
    비율은 노출 단위 값(ctr, cvr)과 같고, 분산만 사용자를 독립 표본으로 보고 델타 방법으로 구한다.
    """
    if not 0.5 < confidence < 1.0:
        raise ValueError(f"confidence는 (0.5, 1)이어야 한다: {confidence}")
    r_c, var_c = _ratio_and_var(*control)
    r_t, var_t = _ratio_and_var(*treatment)
    diff = r_t - r_c
    se = math.sqrt(var_c + var_t)
    if se > 0:
        p_value = float(2 * scipy_stats.norm.sf(abs(diff) / se))
    else:  # 두 팔 모두 사용자 간 편차가 없다
        p_value = 1.0 if diff == 0 else 0.0
    z_crit = _z_crit(confidence)
    return ProportionTest(
        metric=metric,
        test=RATIO_TEST,
        control_rate=r_c,
        treatment_rate=r_t,
        diff=diff,
        p_value=p_value,
        ci_low=diff - z_crit * se,
        ci_high=diff + z_crit * se,
        confidence=confidence,
    )

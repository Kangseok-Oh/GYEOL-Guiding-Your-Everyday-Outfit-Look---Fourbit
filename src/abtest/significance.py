"""두 팔의 전환율 차이에 대한 유의성 검정과 신뢰구간 (명세: Chi-square 또는 Z-test).

검정 방식은 config abtest.test로 고른다 (chi_square | z_test).
2x2 카이제곱과 두 비율 z 검정은 같은 가설을 검정하며, Yates 연속성 보정을 빼면
수학적으로 같은 p-value를 낸다 (chi2 = z^2). 보정을 넣으면 표본이 클수록
보수적이 되어 A/B 관례와 어긋나므로 correction=False로 둔다.

신뢰구간은 차이(treatment - control)에 대한 정규 근사다.
"""

import math
from dataclasses import dataclass

from scipy import stats as scipy_stats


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
    z_crit = float(scipy_stats.norm.ppf(0.5 + confidence / 2))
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

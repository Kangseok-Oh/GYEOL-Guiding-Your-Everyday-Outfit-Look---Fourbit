"""배치 사용자별 방문 빈도 (scripts.generate_simulator_data_from_respond visit_*)."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.generate_simulator_data_from_respond import visit_settings, visit_weights
from src.common.config import get_simulator_config


def _users(personas: list[str]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(user_id=f"U{i}", persona=SimpleNamespace(value=p))
        for i, p in enumerate(personas)
    ]


def test_repo_config_is_valid() -> None:
    visit = visit_settings(get_simulator_config())
    assert visit["gamma_shape"] > 0
    assert set(visit["persona_mean"]) == set(get_simulator_config()["personas"])


def test_missing_or_bad_settings_raise() -> None:
    config = get_simulator_config()
    del config["batch"]["visit_frequency"]["persona_mean"]["pragmatist"]
    with pytest.raises(ValueError, match="pragmatist"):
        visit_settings(config)
    config = get_simulator_config()
    config["batch"]["visit_frequency"]["gamma_shape"] = 0
    with pytest.raises(ValueError, match="gamma_shape"):
        visit_settings(config)
    config = get_simulator_config()
    del config["batch"]["visit_frequency"]
    with pytest.raises(ValueError, match="visit_frequency"):
        visit_settings(config)


def test_weights_follow_persona_mean_and_shape() -> None:
    visit = {"gamma_shape": 0.5, "persona_mean": {"a": 2.0, "b": 0.5}}
    users = _users(["a"] * 20_000 + ["b"] * 20_000)
    w = visit_weights(users, visit, np.random.default_rng(0))
    assert w[:20_000].mean() == pytest.approx(2.0, rel=0.05)
    assert w[20_000:].mean() == pytest.approx(0.5, rel=0.05)
    # 작은 shape → 편차가 크다 (Gamma(0.5) 분산 = 1/0.5 = 2, 평균으로 나눈 변동계수 √2)
    cv = w[:20_000].std() / w[:20_000].mean()
    assert cv == pytest.approx(np.sqrt(2.0), rel=0.1)


def test_weights_are_deterministic_for_same_rng_seed() -> None:
    visit = {"gamma_shape": 1.0, "persona_mean": {"a": 1.0}}
    users = _users(["a"] * 100)
    a = visit_weights(users, visit, np.random.default_rng(7))
    b = visit_weights(users, visit, np.random.default_rng(7))
    assert np.array_equal(a, b)

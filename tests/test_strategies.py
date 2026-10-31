import copy

import pytest

from src.common.config import get_config
from src.contracts.pipeline import (
    STRATEGY_FULL_PIPELINE,
    STRATEGY_POPULAR,
    STRATEGY_TWO_TOWER_ONLY,
)
from src.contracts.recommendation import Reason
from src.serving.container import build_services


def _config_with_strategy(name: str) -> dict[str, object]:
    cfg = copy.deepcopy(get_config())
    cfg["recommendation"]["strategy"] = name
    return cfg


@pytest.mark.parametrize(
    "name", [STRATEGY_FULL_PIPELINE, STRATEGY_POPULAR, STRATEGY_TWO_TOWER_ONLY]
)
def test_strategy_switches_by_config(name: str) -> None:
    services = build_services(_config_with_strategy(name))
    result = services.recommender.recommend("U1", 10)
    assert result.strategy == name
    assert len(result.items) == 10


def test_ab_test_can_pick_two_strategies_by_name() -> None:
    services = build_services(get_config())
    control = services.get_recommender(STRATEGY_POPULAR).recommend("U1", 10)
    treatment = services.get_recommender(STRATEGY_FULL_PIPELINE).recommend("U1", 10)
    assert {i.reason for i in control.items} == {Reason.POPULAR}
    assert any(i.is_exploration for i in treatment.items)


def test_unknown_strategy_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="알 수 없는 추천 전략"):
        build_services(_config_with_strategy("does_not_exist"))

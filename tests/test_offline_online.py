from pathlib import Path

import pytest

from src.abtest.offline_online import compare, find_offline_report, format_report


def _offline(**strategies: dict) -> dict:
    return {
        "split": "test",
        "as_of": "2019-10-23T00:00:00+09:00",
        "recommend_k": 50,
        "strategies": strategies,
    }


def _online(*arms: tuple[str, float, float], n_items: int = 10) -> dict:
    return {
        "n_items": n_items,
        "started_at": "2019-11-01T00:00:00+09:00",
        "ended_at": "2019-11-01T02:00:00+09:00",
        "arms": [{"name": n, "user_ctr": ctr, "user_cvr": cvr} for n, ctr, cvr in arms],
        "comparisons": [{"metric": "user_cvr", "lift": 1.0, "p_value": 0.01, "significant": True}],
    }


def test_two_strategies_compare_direction_only() -> None:
    off = _offline(popular={"hitrate_at_50": 0.04}, full_pipeline={"hitrate_at_50": 0.2})
    on = _online(("popular", 0.8, 0.2), ("full_pipeline", 0.9, 0.5))
    r = compare(off, on)
    assert r["control"] == "popular"
    fp = r["strategies"][1]
    assert fp["offline_lift/hitrate_at_50"] == pytest.approx(4.0)
    assert fp["online_lift/user_cvr"] == pytest.approx(1.5)
    pair = next(
        a for a in r["agreement"] if a["offline"] == "hitrate_at_50" and a["online"] == "user_cvr"
    )
    assert (pair["direction_agree"], pair["direction_total"]) == (1, 1)
    assert "kendall_tau" not in pair
    assert any("@50" in n and "10개" in n for n in r["notes"])
    assert any("방향만" in n for n in r["notes"])
    assert "full_pipeline" in format_report(r)


def test_three_strategies_rank_correlation() -> None:
    off = _offline(
        popular={"hitrate_at_50": 0.04},
        two_tower_only={"hitrate_at_50": 0.15},
        full_pipeline={"hitrate_at_50": 0.2},
    )
    on = _online(("popular", 0.8, 0.2), ("two_tower_only", 0.85, 0.3), ("full_pipeline", 0.9, 0.5))
    pair = next(
        a
        for a in compare(off, on)["agreement"]
        if a["offline"] == "hitrate_at_50" and a["online"] == "user_cvr"
    )
    assert pair["kendall_tau"] == pytest.approx(1.0)
    assert (pair["direction_agree"], pair["direction_total"]) == (2, 2)


def test_disagreeing_direction_is_counted() -> None:
    off = _offline(popular={"coverage": 0.01}, full_pipeline={"coverage": 0.001})
    on = _online(("popular", 0.8, 0.2), ("full_pipeline", 0.9, 0.5))
    pair = next(
        a
        for a in compare(off, on)["agreement"]
        if a["offline"] == "coverage" and a["online"] == "user_cvr"
    )
    assert pair["direction_agree"] == 0


def test_strategies_missing_offline_are_dropped_with_note() -> None:
    off = _offline(popular={"hitrate_at_50": 0.04}, full_pipeline={"hitrate_at_50": 0.2})
    on = _online(("popular", 0.8, 0.2), ("new_strategy", 0.7, 0.1), ("full_pipeline", 0.9, 0.5))
    r = compare(off, on)
    assert [s["strategy"] for s in r["strategies"]] == ["popular", "full_pipeline"]
    assert any("new_strategy" in n for n in r["notes"])


def test_needs_two_common_strategies() -> None:
    with pytest.raises(ValueError, match="공통 전략"):
        compare(
            _offline(popular={"hitrate_at_50": 0.1}),
            _online(("popular", 0.8, 0.2), ("x", 0.9, 0.5)),
        )


def test_find_offline_report_prefers_first_existing(tmp_path: Path) -> None:
    a, b = tmp_path / "offline_evaluation_test.json", tmp_path / "offline_evaluation_valid.json"
    assert find_offline_report([a, b]) is None
    b.write_text("{}")
    assert find_offline_report([a, b]) == b
    a.write_text("{}")
    assert find_offline_report([a, b]) == a


def test_saturated_user_ctr_is_not_compared() -> None:
    off = _offline(popular={"hitrate_at_50": 0.04}, full_pipeline={"hitrate_at_50": 0.2})
    on = _online(("popular", 0.99, 0.2), ("full_pipeline", 1.0, 0.5))
    r = compare(off, on)
    assert all(a["online"] != "user_ctr" for a in r["agreement"])
    assert all("online/user_ctr" not in row for row in r["strategies"])

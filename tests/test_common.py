import random
from pathlib import Path

import numpy as np
import pytest

from src.common.config import get_config, get_path, get_simulator_config, load_yaml
from src.common.latency import measure_latency
from src.common.seed import derive_seed, make_rng, set_seed


def test_set_seed_is_reproducible() -> None:
    set_seed(42)
    a = (random.random(), np.random.rand())
    set_seed(42)
    b = (random.random(), np.random.rand())
    assert a == b


def test_derive_seed_is_deterministic_and_component_specific() -> None:
    assert derive_seed("simulator") == derive_seed("simulator")
    assert derive_seed("simulator") != derive_seed("evaluation")
    assert make_rng("split").random() == make_rng("split").random()


def test_main_config_loads_with_spec_values() -> None:
    cfg = get_config()
    assert cfg["seed"] == 42
    assert cfg["recommendation"]["candidate_n"] >= 300
    assert cfg["latency"]["warmup_calls"] == 10
    assert cfg["latency"]["measured_calls"] == 100
    split = cfg["data"]["split"]
    assert split["train"] + split["valid"] + split["test"] == pytest.approx(1.0)


def test_simulator_config_has_six_personas_summing_to_one() -> None:
    personas = get_simulator_config()["personas"]
    assert len(personas) >= 6
    assert sum(p["ratio"] for p in personas.values()) == pytest.approx(1.0)


def test_get_path_is_absolute() -> None:
    assert get_path("data_dir").is_absolute()


def test_load_yaml_rejects_non_mapping(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml(bad)


def test_measure_latency_reports_percentiles() -> None:
    report = measure_latency(lambda: sum(range(100)), warmup_calls=2, measured_calls=20)
    assert report.n_calls == 20
    assert 0 <= report.p50_ms <= report.p95_ms <= report.max_ms
    assert report.within(1000)

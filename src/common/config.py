"""설정 로더. 하이퍼파라미터·경로·임계값은 configs/ 에서만 읽는다 (AGENTS.md 5장)."""

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_SIMULATOR_CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """YAML 파일을 dict로 읽는다. 최상위가 매핑이 아니면 오류를 낸다."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일 최상위는 매핑이어야 한다: {path}")
    return data


@cache
def get_config(path: str | None = None) -> dict[str, Any]:
    """메인 설정을 읽는다. 경로 우선순위: 인자 > GYEOL_CONFIG_PATH > 기본값."""
    resolved = path or os.environ.get("GYEOL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    return load_yaml(_resolve(resolved))


@cache
def get_simulator_config(path: str | None = None) -> dict[str, Any]:
    """시뮬레이터 설정을 읽는다. 경로 우선순위: 인자 > GYEOL_SIMULATOR_CONFIG_PATH > 기본값."""
    resolved = (
        path or os.environ.get("GYEOL_SIMULATOR_CONFIG_PATH") or DEFAULT_SIMULATOR_CONFIG_PATH
    )
    return load_yaml(_resolve(resolved))


def get_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """config.yaml의 paths.<key>를 프로젝트 루트 기준 절대 경로로 돌려준다."""
    cfg = config if config is not None else get_config()
    return _resolve(cfg["paths"][key])


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p

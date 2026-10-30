"""설정 로더. 하이퍼파라미터·경로·임계값은 configs/ 에서만 읽는다 (AGENTS.md 5장).

get_config()·get_simulator_config()는 호출할 때마다 독립된 복사본을 돌려준다.
반환값을 수정해도 다른 모듈이 읽는 설정에는 영향이 없다.
"""

import copy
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


def get_config(path: str | None = None) -> dict[str, Any]:
    """메인 설정을 읽는다. 경로 우선순위: 인자 > GYEOL_CONFIG_PATH > 기본값."""
    resolved = path or os.environ.get("GYEOL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    return copy.deepcopy(_load_cached(_resolve(resolved)))


def get_simulator_config(path: str | None = None) -> dict[str, Any]:
    """시뮬레이터 설정을 읽는다. 경로 우선순위: 인자 > GYEOL_SIMULATOR_CONFIG_PATH > 기본값."""
    resolved = (
        path or os.environ.get("GYEOL_SIMULATOR_CONFIG_PATH") or DEFAULT_SIMULATOR_CONFIG_PATH
    )
    return copy.deepcopy(_load_cached(_resolve(resolved)))


def get_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """config.yaml의 paths.<key>를 프로젝트 루트 기준 절대 경로로 돌려준다."""
    cfg = config if config is not None else get_config()
    return _resolve(cfg["paths"][key])


@cache
def _load_cached(path: Path) -> dict[str, Any]:
    # 캐시 원본은 밖으로 내보내지 않는다. 공개 함수가 deepcopy해서 돌려준다.
    return load_yaml(path)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p

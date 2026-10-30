"""재현용 시드 고정. 시뮬레이터, 데이터 분할, 학습은 모두 이 모듈로 시드를 고정한다.

시드 값은 configs/config.yaml의 `seed`에서만 읽는다 (AGENTS.md 5장).

주의: 문자열 hash와 set 순회 순서는 PYTHONHASHSEED가 결정하고, 이 값은 프로세스가
시작될 때만 적용된다. 실행 중에 os.environ을 바꿔도 현재 프로세스에는 효과가 없으므로
실행 환경(.env, Dockerfile ENV, 셸)에서 PYTHONHASHSEED=<seed>로 지정해야 한다.
set_seed()는 이 값이 맞지 않으면 경고만 남긴다.
"""

import hashlib
import logging
import os
import random

import numpy as np

from src.common.config import get_config

logger = logging.getLogger(__name__)


def get_seed() -> int:
    """config.yaml의 전역 시드를 돌려준다."""
    return int(get_config()["seed"])


def set_seed(seed: int | None = None, deterministic_torch: bool = False) -> None:
    """random / numpy / torch(설치된 경우)의 시드를 고정한다. seed를 생략하면 config 값을 쓴다."""
    seed = get_seed() if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)

    if os.environ.get("PYTHONHASHSEED") != str(seed):
        logger.warning(
            "PYTHONHASHSEED=%s (기대값 %s). set 순회·문자열 hash 순서가 실행마다 달라질 수 있다. "
            "프로세스 시작 전에 환경 변수로 지정한다.",
            os.environ.get("PYTHONHASHSEED"),
            seed,
        )

    try:
        import torch
    except ImportError:
        logger.debug("torch가 없어 torch 시드 고정을 건너뛴다.")
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def derive_seed(component: str, base_seed: int | None = None) -> int:
    """컴포넌트별 하위 시드를 만든다.

    학습용 로그 생성과 평가용 시뮬레이션이 같은 난수 흐름을 공유하지 않도록,
    전역 시드에서 컴포넌트 이름으로 결정적인 하위 시드를 파생한다.
    """
    base = get_seed() if base_seed is None else base_seed
    digest = hashlib.sha256(f"{base}:{component}".encode()).hexdigest()
    return int(digest[:8], 16)


def make_rng(component: str, base_seed: int | None = None) -> np.random.Generator:
    """컴포넌트 전용 numpy Generator를 반환한다."""
    return np.random.default_rng(derive_seed(component, base_seed))

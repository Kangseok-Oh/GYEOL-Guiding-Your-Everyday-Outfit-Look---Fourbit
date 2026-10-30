"""재현용 시드 고정. 시뮬레이터, 데이터 분할, 학습은 모두 이 모듈로 시드를 고정한다."""

import hashlib
import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED, deterministic_torch: bool = False) -> None:
    """random / numpy / torch(설치된 경우)의 시드를 고정한다."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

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


def derive_seed(component: str, base_seed: int = DEFAULT_SEED) -> int:
    """컴포넌트별 하위 시드를 만든다.

    학습용 로그 생성과 평가용 시뮬레이션이 같은 난수 흐름을 공유하지 않도록,
    전역 시드에서 컴포넌트 이름으로 결정적인 하위 시드를 파생한다.
    """
    digest = hashlib.sha256(f"{base_seed}:{component}".encode()).hexdigest()
    return int(digest[:8], 16)


def make_rng(component: str, base_seed: int = DEFAULT_SEED) -> np.random.Generator:
    """컴포넌트 전용 numpy Generator를 반환한다."""
    return np.random.default_rng(derive_seed(component, base_seed))

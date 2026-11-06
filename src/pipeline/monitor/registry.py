"""모델 버전 디렉터리 읽기 (계약 src/contracts/model_registry.py, D 쪽).

CURRENT가 가리키는 버전과 그 meta.json을 읽는다. CT 모니터가 쓰고, 서빙의 모델 로딩도 쓸 예정이다.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from src.contracts.model_registry import (
    CURRENT_FILE,
    META_FILE,
    ModelMeta,
    ModelName,
    parse_version,
    version_dir,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CurrentVersion:
    model: ModelName
    path: Path
    meta: ModelMeta


def read_current(models_dir: Path, model: ModelName) -> CurrentVersion | None:
    """CURRENT 버전을 읽는다. CURRENT나 meta.json(미완성 버전)이 없으면 None."""
    current = models_dir / model / CURRENT_FILE
    if not current.exists():
        return None
    version = parse_version(current.read_text(encoding="utf-8"))
    path = version_dir(models_dir, model, version)
    meta_path = path / META_FILE
    if not meta_path.exists():
        logger.warning(
            "%s: CURRENT가 가리키는 %s에 %s가 없다 (미완성 버전)", model, path, META_FILE
        )
        return None
    meta = ModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    return CurrentVersion(model=model, path=path, meta=meta)

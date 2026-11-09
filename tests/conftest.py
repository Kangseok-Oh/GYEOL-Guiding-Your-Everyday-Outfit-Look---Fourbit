from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from src.common.config import get_config

# 테스트가 기본으로 읽는 데이터·모델 경로. 저장소의 data/, models/에 실제 파일이 생겨도
# 테스트는 샘플 카탈로그·stub 모델로 돈다. 파일이 필요한 테스트는 config 복사본에 경로를 직접 준다.
ISOLATED_PATHS = {
    "products": "data/processed/products.parquet",
    "users": "data/processed/users.parquet",
    "events": "data/processed/events.parquet",
    "live_events": "data/live/events.jsonl",
    "splits_dir": "data/splits",
    "search_testset": "data/processed/search_testset.parquet",
    "models_dir": "models",
    "index_dir": "models/faiss",
}


@pytest.fixture(autouse=True, scope="session")
def _isolated_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """paths의 데이터·모델 경로를 빈 임시 디렉터리 아래로 바꾼 설정을 GYEOL_CONFIG_PATH로 쓴다.

    다른 값(하이퍼파라미터 등)은 configs/config.yaml 그대로다.
    POST /api/events가 저장소의 data/live에 쓰지 않게 하는 것도 이 설정이다.
    """
    root = tmp_path_factory.mktemp("isolated")
    config = get_config()
    for key, relative in ISOLATED_PATHS.items():
        config["paths"][key] = str(root / relative)
    path = tmp_path_factory.mktemp("config") / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GYEOL_CONFIG_PATH", str(path))
        yield root


@pytest.fixture(autouse=True)
def _clear_live_event_log(_isolated_root: Path) -> Iterator[None]:
    """테스트마다 실시간 로그를 비운다.

    앞 테스트가 보낸 이벤트가 인기 집계·CT 카운트에 섞이지 않게 한다.
    """
    yield
    (_isolated_root / ISOLATED_PATHS["live_events"]).unlink(missing_ok=True)

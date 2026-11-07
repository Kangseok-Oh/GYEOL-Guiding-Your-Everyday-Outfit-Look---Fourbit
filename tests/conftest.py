from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from src.common.config import get_config


@pytest.fixture(autouse=True, scope="session")
def _live_event_log_path(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """테스트가 POST /api/events로 저장소의 data/live 실시간 로그에 쓰지 않게 한다.

    paths.live_events만 임시 디렉터리로 바꾼 설정을 GYEOL_CONFIG_PATH로 쓴다. 다른 값은 그대로다.
    """
    live = tmp_path_factory.mktemp("live") / "events.jsonl"
    config = get_config()
    config["paths"]["live_events"] = str(live)
    path = tmp_path_factory.mktemp("config") / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GYEOL_CONFIG_PATH", str(path))
        yield live


@pytest.fixture(autouse=True)
def _clear_live_event_log(_live_event_log_path: Path) -> Iterator[None]:
    """테스트마다 실시간 로그를 비운다.

    앞 테스트가 보낸 이벤트가 인기 집계·CT 카운트에 섞이지 않게 한다.
    """
    yield
    _live_event_log_path.unlink(missing_ok=True)

import pytest
from fastapi.testclient import TestClient

from src.common.settings import Settings, get_settings
from src.serving.app import app, warm_up_search


def test_health_reports_redis_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_PORT", "1")  # 연결될 수 없는 포트
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            resp = client.get("/health")
    finally:
        get_settings.cache_clear()
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "redis": "unavailable", "feature_store": "memory"}


def test_settings_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_HOST", "redis")
    monkeypatch.setenv("API_PORT", "9000")
    settings = Settings(_env_file=None)
    assert settings.redis_host == "redis"
    assert settings.api_port == 9000


class _RecordingEngine:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str | None, bool, int]] = []
        self._fail = fail

    def search(self, text: str | None, image: object, k: int) -> list[object]:
        self.calls.append((text, image is not None, k))
        if self._fail:
            raise RuntimeError("encoder broken")
        return []


def test_warm_up_search_runs_text_and_image_once() -> None:
    engine = _RecordingEngine()
    warm_up_search(engine)  # type: ignore[arg-type]
    assert [(text is not None, has_image) for text, has_image, _ in engine.calls] == [
        (True, False),
        (False, True),
    ]


def test_warm_up_search_failure_does_not_stop_startup(caplog: pytest.LogCaptureFixture) -> None:
    warm_up_search(_RecordingEngine(fail=True))  # type: ignore[arg-type]
    assert "검색 워밍업 실패" in caplog.text

import pytest
from fastapi.testclient import TestClient

from src.common.settings import Settings, get_settings
from src.serving.app import app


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

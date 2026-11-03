import copy
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.common.config import get_config
from src.common.settings import get_settings
from src.serving.app import app
from src.serving.benchmark import (
    WARM_USER,
    http_caller,
    main,
    run_benchmark,
    to_json,
)


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEATURE_STORE_BACKEND", "memory")
        get_settings.cache_clear()
        with TestClient(app) as c:
            yield c
    get_settings.cache_clear()


def _small_config() -> dict[str, Any]:
    config = copy.deepcopy(get_config())
    config["latency"]["warmup_calls"] = 1
    config["latency"]["measured_calls"] = 3
    return config


def test_run_benchmark_covers_all_budgets(client: TestClient) -> None:
    def call(method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        resp = client.request(method, path, json=body)
        resp.raise_for_status()
        result: dict[str, Any] = resp.json()
        return result

    store = client.app.state.services.feature_store  # type: ignore[attr-defined]
    results = run_benchmark(call, store, _small_config())

    assert [m.name for m in results] == [
        "search_text", "search_image", "search_hybrid", "recommend_cold", "recommend_warm",
        "candidate_generation", "feature_lookup",
    ]  # fmt: skip
    assert {m.budget_key for m in results} == set(get_config()["latency"]["budgets_ms"])
    assert all(m.report.n_calls == 3 and m.report.p95_ms >= 0 for m in results)
    # 이력 있는 사용자는 3-Stage 경로를 탄다 (cold start 폴백이 아님)
    warm = call("GET", f"/api/recommend?user_id={WARM_USER}", None)
    assert any(r["reason"] == "personalized" for r in warm["recommendations"])

    report = to_json(results, "testclient", "memory")
    assert report["hardware"]["cpu_count"]
    assert len(report["results"]) == 7
    assert {"p95_ms", "budget_ms", "ok"} <= set(report["results"][0])
    json.dumps(report)  # 파일로 저장할 수 있어야 한다


def test_http_caller_sends_json() -> None:
    class Echo(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps({"path": self.path, "got": json.loads(body)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Echo)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    call = http_caller(f"http://127.0.0.1:{server.server_port}")
    assert call("POST", "/api/search", {"query_text": "니트"}) == {
        "path": "/api/search",
        "got": {"query_text": "니트"},
    }
    thread.join(timeout=5)
    server.server_close()


def test_main_reports_unreachable_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FEATURE_STORE_BACKEND", "memory")
    get_settings.cache_clear()
    try:
        out = tmp_path / "latency.json"
        assert main(["--base-url", "http://127.0.0.1:9", "--output", str(out)]) == 2
        assert not out.exists()
    finally:
        get_settings.cache_clear()

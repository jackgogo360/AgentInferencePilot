from fastapi.testclient import TestClient

from aip.config import AIPSettings, PolicyKind
from aip.main import create_app


def test_healthz_and_metrics_endpoints() -> None:
    app = create_app(AIPSettings(policy=PolicyKind.CACHE_AWARE_ONLY))
    client = TestClient(app)

    health_resp = client.get("/healthz")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["policy"] == "cache_aware_only"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "python_info" in metrics_resp.text or "process_" in metrics_resp.text

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

CONFIG_PATH = Path(__file__).parents[2] / "configs" / "demo.yaml"


def test_health_and_readiness_endpoints() -> None:
    client = TestClient(create_app(CONFIG_PATH))

    health = client.get("/health")
    readiness = client.get("/ready")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert readiness.status_code == 200
    assert readiness.json()["status"] == "ready"
    assert readiness.json()["shared_state_backend"] == "local"
    assert readiness.json()["streaming_backend"] == "local"


def test_api_key_protection_is_opt_in_and_keeps_health_public(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "protected.yaml"
    config_path.write_text(
        f"extends: {CONFIG_PATH}\nsecurity:\n  require_api_key: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SMARTREC_API_KEY", "test-secret")
    client = TestClient(create_app(config_path))

    assert client.get("/health").status_code == 200
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"X-API-Key": "test-secret"}).status_code == 200

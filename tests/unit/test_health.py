"""Unit tests for health endpoint, config loading, and RFC 7807 error handling."""

from fastapi.testclient import TestClient
from pydantic import BaseModel

from platform_api.config import load_thresholds_config, load_vllm_config
from platform_api.errors import PROBLEM_MEDIA_TYPE, QualityGateError
from platform_api.main import create_app


class _SamplePayload(BaseModel):
    count: int


def test_healthz_returns_ok_and_subsystem_status() -> None:
    """Verify GET /healthz returns expected liveness and subsystem keys."""
    client = TestClient(create_app())
    response = client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mlflow"] == "configured"
    assert body["feast"] in {"configured", "ready"}
    assert body["qdrant"] == "configured"
    assert body["llm"] == "mock"


def test_configs_load_from_yaml() -> None:
    """Verify thresholds.yaml and vllm.yaml parse into typed config models."""
    thresholds = load_thresholds_config()
    vllm = load_vllm_config()

    assert thresholds.quality_gates.min_f1 == 0.80
    assert thresholds.quality_gates.max_demographic_parity_diff == 0.10
    assert thresholds.drift_monitoring.psi_retrain_threshold == 0.25
    assert vllm.serving.backend == "mock"


def test_platform_error_returns_rfc7807_problem_details() -> None:
    """Verify PlatformError maps to RFC 7807 application/problem+json payload."""
    app = create_app()

    @app.get("/api/v1/test-quality-gate")
    def _raise_gate_error() -> None:
        raise QualityGateError("Fairness demographic parity difference 0.14 exceeds threshold 0.10")

    client = TestClient(app)
    response = client.get("/api/v1/test-quality-gate", headers={"X-Trace-Id": "otel-7f3c91a2"})

    assert response.status_code == 422
    assert response.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert response.json() == {
        "type": "https://platform.internal/errors/quality-gate-failed",
        "title": "Quality Gate Failed",
        "status": 422,
        "detail": "Fairness demographic parity difference 0.14 exceeds threshold 0.10",
        "instance": "/api/v1/test-quality-gate",
        "trace_id": "otel-7f3c91a2",
    }


def test_not_found_and_validation_errors_use_problem_details() -> None:
    """Verify 404 and 422 framework errors return RFC 7807 ProblemDetails."""
    app = create_app()

    @app.post("/api/v1/test-validate")
    def _validate(payload: _SamplePayload) -> dict[str, int]:
        return {"count": payload.count}

    client = TestClient(app)

    missing = client.get("/api/v1/nonexistent")
    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    missing_body = missing.json()
    assert missing_body["status"] == 404
    assert missing_body["instance"] == "/api/v1/nonexistent"
    assert missing_body["trace_id"].startswith("otel-")

    invalid = client.post("/api/v1/test-validate", json={"count": "not-an-int"})
    assert invalid.status_code == 422
    assert invalid.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    invalid_body = invalid.json()
    assert invalid_body["title"] == "Request Validation Failed"
    assert invalid_body["instance"] == "/api/v1/test-validate"

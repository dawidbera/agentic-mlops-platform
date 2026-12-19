"""End-to-end FastAPI integration tests covering MLOps, agents, RFC 7807, and persistence."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mlops.feature_store import bootstrap_feature_store
from platform_api.config import PlatformSettings
from platform_api.errors import PROBLEM_MEDIA_TYPE
from platform_api.main import create_app


def _build_test_settings(tmp_path: Path) -> PlatformSettings:
    """Create isolated PlatformSettings pointing to temporary SQLite/Feast stores."""
    source_repo = Path(__file__).resolve().parents[2] / "feature_repo"
    temp_feast = tmp_path / "feature_repo"
    temp_feast.mkdir(parents=True, exist_ok=True)
    shutil.copy(source_repo / "feature_store.yaml", temp_feast / "feature_store.yaml")
    shutil.copy(source_repo / "features.py", temp_feast / "features.py")
    bootstrap_feature_store(temp_feast, n_samples=240, seed=42)

    return PlatformSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        feast_repo_path=temp_feast,
        qdrant_in_memory=True,
        checkpointer_dsn=f"sqlite:///{tmp_path / 'checkpoints.db'}",
    )


def test_end_to_end_mlops_and_agent_checkpoint_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full API lifecycle: retrain, status, predict, RFC 7807, and HITL resume."""
    monkeypatch.chdir(tmp_path)
    settings = _build_test_settings(tmp_path)

    with TestClient(create_app(settings)) as client:
        # 1. Predicting before any champion is registered yields RFC 7807 404 ProblemDetails.
        missing_pred = client.post(
            "/api/v1/predict",
            json={"entity_id": "asset-0001"},
            headers={"X-Trace-Id": "otel-e2e-01"},
        )
        assert missing_pred.status_code == 404
        assert missing_pred.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
        assert missing_pred.json()["trace_id"] == "otel-e2e-01"

        # 2. Trigger retraining & promotion via /api/v1/pipelines/retrain.
        retrain_resp = client.post(
            "/api/v1/pipelines/retrain",
            json={"force_promote": True},
        )
        assert retrain_resp.status_code == 200
        retrain_body = retrain_resp.json()
        assert retrain_body["status"] == "retrained"
        assert retrain_body["candidate_version"] == "1"

        # 3. Verify /api/v1/models/status reports champion + latest drift snapshot.
        status_resp = client.get("/api/v1/models/status?model_name=predictive_maintenance")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["champion"]["version"] == "1"
        assert status_body["champion"]["metrics"]["f1"] >= 0.80
        assert "max_psi" in status_body["latest_drift"]

        # 4. Run /api/v1/predict with Feast online lookup + features_override + SHAP drivers.
        pred_resp = client.post(
            "/api/v1/predict",
            json={
                "entity_id": "asset-0001",
                "features_override": {"temperature_c": 95.0, "vibration_mm_s": 7.5},
            },
            headers={"X-Trace-Id": "otel-pred-99"},
        )
        assert pred_resp.status_code == 200
        pred_body = pred_resp.json()
        assert pred_body["prediction"] in {0, 1}
        assert 0.0 <= pred_body["probability"] <= 1.0
        assert pred_body["model_version"] == "1"
        assert len(pred_body["top_drivers"]) == 3
        assert pred_body["trace_id"] == "otel-pred-99"

        # 5. Run standard RAG agent query.
        rag_resp = client.post(
            "/api/v1/agent/query",
            json={"query": "What is the Fairlearn parity threshold?"},
        )
        assert rag_resp.status_code == 200
        rag_body = rag_resp.json()
        assert rag_body["status"] == "completed"
        assert rag_body["route"] == "haystack_rag"
        assert len(rag_body["citations"]) >= 1

        # 6. Trigger high-risk interrupt -> 202 awaiting_approval.
        hitl_resp = client.post(
            "/api/v1/agent/query",
            json={
                "query": "Shutdown asset-0001 immediately",
                "thread_id": "thread-restart-e2e",
                "require_approval_for_actions": True,
            },
        )
        assert hitl_resp.status_code == 202
        assert hitl_resp.json()["status"] == "awaiting_approval"

        # Verify Prometheus metrics endpoint is populated.
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "platform_http_requests_total" in metrics_resp.text

    # 7. Simulate API process restart with a new FastAPI instance and resume thread.
    with TestClient(create_app(settings)) as restarted_client:
        resume_resp = restarted_client.post(
            "/api/v1/agent/resume/thread-restart-e2e",
            json={"approved": True, "reviewer": "lead.engineer", "comment": "Verified"},
        )
        assert resume_resp.status_code == 200
        resume_body = resume_resp.json()
        assert resume_body["status"] == "completed"
        assert resume_body["thread_id"] == "thread-restart-e2e"
        assert resume_body["result"]["approved"] is True

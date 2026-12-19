"""Liveness and dependency readiness endpoint."""

from fastapi import APIRouter, Request

from platform_api.config import PlatformSettings, load_vllm_config
from platform_api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse, summary="Liveness and readiness probe")
async def healthz(request: Request) -> HealthResponse:
    """Return service liveness and configured subsystem readiness statuses."""
    settings: PlatformSettings = request.app.state.settings
    vllm_config = load_vllm_config(settings.config_dir)

    mlflow_status = "configured" if settings.mlflow_tracking_uri else "unconfigured"
    feast_status = "ready" if settings.feast_repo_path.exists() else "configured"
    qdrant_status = "configured" if settings.qdrant_url else "unconfigured"
    llm_status = vllm_config.serving.backend

    return HealthResponse(
        status="ok",
        mlflow=mlflow_status,
        feast=feast_status,
        qdrant=qdrant_status,
        llm=llm_status,
    )

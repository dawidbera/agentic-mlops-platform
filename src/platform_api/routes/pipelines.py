"""Retraining pipeline trigger and MLflow/drift status endpoints."""

from fastapi import APIRouter, Query, Request

from platform_api.schemas import ModelStatusResponse, RetrainRequest, RetrainResponse
from platform_api.services import PlatformServices

router = APIRouter(prefix="/api/v1", tags=["mlops-pipelines"])


@router.post(
    "/pipelines/retrain",
    response_model=RetrainResponse,
    summary="Trigger drift-aware Prefect retraining workflow",
)
async def retrain_pipeline_endpoint(payload: RetrainRequest, request: Request) -> RetrainResponse:
    """Evaluate drift and execute Prefect/MLflow training & quality-gate promotion."""
    services: PlatformServices = request.app.state.services
    result = services.trigger_retrain(
        dataset_path=payload.dataset_path,
        force_promote=payload.force_promote,
    )
    return RetrainResponse(
        run_id=str(result["run_id"]),
        status=str(result["status"]),
        candidate_version=(
            str(result["candidate_version"]) if result["candidate_version"] is not None else None
        ),
    )


@router.get(
    "/models/status",
    response_model=ModelStatusResponse,
    summary="Retrieve champion/challenger metadata and latest drift report",
)
async def model_status_endpoint(
    request: Request,
    model_name: str = Query(default="predictive_maintenance"),
) -> ModelStatusResponse:
    """Return champion/challenger registry versions and latest Evidently drift snapshot."""
    services: PlatformServices = request.app.state.services
    status_payload = services.get_model_status(model_name=model_name)
    return ModelStatusResponse(
        champion=status_payload["champion"],
        challenger=status_payload["challenger"],
        latest_drift=status_payload["latest_drift"],
    )

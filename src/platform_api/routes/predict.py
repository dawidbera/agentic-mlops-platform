"""Online ML prediction endpoint backed by Feast and MLflow champion models."""

from fastapi import APIRouter, Request

from platform_api.errors import resolve_trace_id
from platform_api.schemas import PredictRequest, PredictResponse
from platform_api.services import PlatformServices

router = APIRouter(prefix="/api/v1", tags=["ml-inference"])


@router.post("/predict", response_model=PredictResponse, summary="Predict asset failure risk")
async def predict_endpoint(payload: PredictRequest, request: Request) -> PredictResponse:
    """Fetch online features, run champion model inference, and return SHAP drivers."""
    services: PlatformServices = request.app.state.services
    trace_id = resolve_trace_id(request)
    result = services.predict(
        entity_id=payload.entity_id,
        features_override=payload.features_override,
        trace_id=trace_id,
    )
    return PredictResponse(
        prediction=int(result["prediction"]),
        probability=float(result["probability"]),
        model_version=str(result["model_version"]),
        top_drivers=list(result["top_drivers"]),
        trace_id=str(result["trace_id"]),
    )

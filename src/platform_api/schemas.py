"""Pydantic API schemas shared across platform endpoints."""

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response payload for GET /healthz liveness and dependency status."""

    status: str = Field(..., examples=["ok"])
    mlflow: str = Field(..., examples=["configured"])
    feast: str = Field(..., examples=["configured"])
    qdrant: str = Field(..., examples=["configured"])
    llm: str = Field(..., examples=["mock"])


class ProblemDetails(BaseModel):
    """RFC 7807 problem details response schema."""

    type: str = Field(..., examples=["https://platform.internal/errors/quality-gate-failed"])
    title: str = Field(..., examples=["Quality Gate Failed"])
    status: int = Field(..., ge=400, le=599, examples=[422])
    detail: str = Field(
        ...,
        examples=["Fairness demographic parity difference 0.14 exceeds threshold 0.10"],
    )
    instance: str = Field(..., examples=["/api/v1/pipelines/retrain"])
    trace_id: str = Field(..., examples=["otel-7f3c91a2"])


class PredictRequest(BaseModel):
    """Request payload for POST /api/v1/predict online ML inference."""

    entity_id: str = Field(..., min_length=1, examples=["asset-0001"])
    features_override: dict[str, float | int] | None = None


class PredictResponse(BaseModel):
    """Response payload for POST /api/v1/predict."""

    prediction: int
    probability: float
    model_version: str
    top_drivers: list[dict[str, float | str]]
    trace_id: str


class AgentQueryRequest(BaseModel):
    """Request payload for POST /api/v1/agent/query."""

    query: str = Field(..., min_length=1)
    thread_id: str | None = None
    require_approval_for_actions: bool = True


class AgentQueryResponse(BaseModel):
    """Response payload for POST /api/v1/agent/query."""

    status: str
    thread_id: str
    answer: str
    citations: list[dict[str, Any]]
    route: str


class AgentResumeRequest(BaseModel):
    """Request payload for POST /api/v1/agent/resume/{thread_id}."""

    approved: bool
    reviewer: str = Field(..., min_length=1)
    comment: str | None = None


class AgentResumeResponse(BaseModel):
    """Response payload for POST /api/v1/agent/resume/{thread_id}."""

    status: str
    thread_id: str
    result: dict[str, Any]


class RetrainRequest(BaseModel):
    """Request payload for POST /api/v1/pipelines/retrain."""

    dataset_path: str | None = None
    force_promote: bool = False


class RetrainResponse(BaseModel):
    """Response payload for POST /api/v1/pipelines/retrain."""

    run_id: str
    status: str
    candidate_version: str | None = None


class ModelStatusResponse(BaseModel):
    """Response payload for GET /api/v1/models/status."""

    champion: dict[str, Any] | None
    challenger: dict[str, Any] | None
    latest_drift: dict[str, Any]

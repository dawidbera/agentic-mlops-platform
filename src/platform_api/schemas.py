"""Pydantic API schemas shared across platform endpoints."""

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

"""RFC 7807 ProblemDetails exceptions and FastAPI error handlers."""

from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from platform_api.schemas import ProblemDetails

PROBLEM_MEDIA_TYPE = "application/problem+json"


class PlatformError(Exception):
    """Base domain exception mapped to an RFC 7807 ProblemDetails payload."""

    def __init__(
        self,
        *,
        status_code: int,
        error_type: str,
        title: str,
        detail: str,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_type = error_type
        self.title = title
        self.detail = detail


class QualityGateError(PlatformError):
    """Raised when an ML model fails quality or Fairlearn parity gates."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            status_code=422,
            error_type="https://platform.internal/errors/quality-gate-failed",
            title="Quality Gate Failed",
            detail=detail,
        )


class ResourceNotFoundError(PlatformError):
    """Raised when a requested model version, thread, or artifact does not exist."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            status_code=404,
            error_type="https://platform.internal/errors/not-found",
            title="Resource Not Found",
            detail=detail,
        )


def resolve_trace_id(request: Request) -> str:
    """Extract X-Trace-Id header or generate a deterministic-format trace identifier."""
    header_trace_id = request.headers.get("X-Trace-Id")
    if header_trace_id and header_trace_id.strip():
        return header_trace_id.strip()
    return f"otel-{uuid4().hex[:8]}"


def build_problem_response(
    *,
    request: Request,
    status_code: int,
    error_type: str,
    title: str,
    detail: str,
) -> JSONResponse:
    """Create a JSONResponse conforming to RFC 7807 ProblemDetails."""
    payload = ProblemDetails(
        type=error_type,
        title=title,
        status=status_code,
        detail=detail,
        instance=request.url.path,
        trace_id=resolve_trace_id(request),
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        media_type=PROBLEM_MEDIA_TYPE,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach RFC 7807 exception handlers for domain, HTTP, validation, and server errors."""

    @app.exception_handler(PlatformError)
    async def handle_platform_error(request: Request, exc: PlatformError) -> JSONResponse:
        return build_problem_response(
            request=request,
            status_code=exc.status_code,
            error_type=exc.error_type,
            title=exc.title,
            detail=exc.detail,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = str(exc.detail) if exc.detail else "HTTP error"
        return build_problem_response(
            request=request,
            status_code=exc.status_code,
            error_type=f"https://platform.internal/errors/http-{exc.status_code}",
            title=f"HTTP {exc.status_code}",
            detail=detail,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        return build_problem_response(
            request=request,
            status_code=422,
            error_type="https://platform.internal/errors/validation-error",
            title="Request Validation Failed",
            detail=errors or "Invalid request payload",
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        return build_problem_response(
            request=request,
            status_code=500,
            error_type="https://platform.internal/errors/internal-error",
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
        )

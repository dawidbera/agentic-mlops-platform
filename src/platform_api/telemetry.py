"""OpenTelemetry tracing and Prometheus metrics instrumentation."""

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUEST_COUNT = Counter(
    "platform_http_requests_total",
    "Total HTTP requests served by the platform API",
    ["method", "path", "status"],
)
REQUEST_LATENCY = Histogram(
    "platform_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
PREDICTION_COUNT = Counter(
    "platform_ml_predictions_total",
    "Total online ML predictions served",
    ["model_name", "prediction"],
)
AGENT_QUERY_COUNT = Counter(
    "platform_agent_queries_total",
    "Total stateful LangGraph agent queries",
    ["route", "status"],
)


def configure_telemetry(service_name: str = "agentic-mlops-platform") -> trace.Tracer:
    """Initialize an OpenTelemetry TracerProvider once and return the platform tracer."""
    current_provider = trace.get_tracer_provider()
    if not isinstance(current_provider, TracerProvider):
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)


def attach_telemetry(app: FastAPI) -> None:
    """Register request tracing middleware and /metrics Prometheus scrape endpoint."""
    tracer = configure_telemetry()

    @app.middleware("http")
    async def otel_and_metrics_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
            span.set_attribute("http.method", request.method)
            span.set_attribute("http.target", request.url.path)
            response = await call_next(request)
            span.set_attribute("http.status_code", response.status_code)

        elapsed = time.perf_counter() - start
        REQUEST_COUNT.labels(
            method=request.method,
            path=request.url.path,
            status=str(response.status_code),
        ).inc()
        REQUEST_LATENCY.labels(method=request.method, path=request.url.path).observe(elapsed)
        return response

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        """Expose Prometheus metrics in text exposition format."""
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

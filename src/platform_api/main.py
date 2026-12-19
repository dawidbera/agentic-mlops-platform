"""FastAPI application entrypoint for the Agentic MLOps Platform."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from platform_api.config import PlatformSettings, get_settings
from platform_api.errors import register_exception_handlers
from platform_api.routes.agents import router as agents_router
from platform_api.routes.health import router as health_router
from platform_api.routes.pipelines import router as pipelines_router
from platform_api.routes.predict import router as predict_router
from platform_api.services import PlatformServices
from platform_api.telemetry import attach_telemetry


def create_app(settings: PlatformSettings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    services = PlatformServices(resolved_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            services.close()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.services = services

    register_exception_handlers(application)
    attach_telemetry(application)
    application.include_router(health_router)
    application.include_router(predict_router)
    application.include_router(agents_router)
    application.include_router(pipelines_router)
    return application


app = create_app()

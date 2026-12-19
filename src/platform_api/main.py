"""FastAPI application entrypoint for the Agentic MLOps Platform."""

from fastapi import FastAPI

from platform_api.config import PlatformSettings, get_settings
from platform_api.errors import register_exception_handlers
from platform_api.routes.health import router as health_router


def create_app(settings: PlatformSettings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
    )
    application.state.settings = resolved_settings
    register_exception_handlers(application)
    application.include_router(health_router)
    return application


app = create_app()

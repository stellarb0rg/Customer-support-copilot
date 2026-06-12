"""
api/routes/health.py — GET /health endpoint.

Returns the application health status and version. Used by Docker health
checks, load balancers, and monitoring tools.

Requirements: 8.1, 8.5
"""

from fastapi import APIRouter
from api.schemas import HealthResponse
from app.config import settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """
    Return the API health status and version.

    This endpoint is intentionally lightweight — it reads only from the
    in-memory settings object, so it responds within milliseconds under
    normal conditions (Requirement 8.5).

    Returns:
        HealthResponse with status="ok" and the configured APP_VERSION.
    """
    return HealthResponse(status="ok", version=settings.APP_VERSION)

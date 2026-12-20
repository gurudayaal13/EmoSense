"""Liveness and readiness endpoints."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.api.schemas.health import HealthResponse, ReadinessResponse


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(request: Request) -> ReadinessResponse:
    if getattr(request.app.state, "frame_processor", None) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The emotion detection service is not ready.",
        )
    return ReadinessResponse(status="ready")

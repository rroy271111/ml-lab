from fastapi import APIRouter, status
from pydantic import BaseModel

router = APIRouter(tags=["Health"]) 

class HealthResponse(BaseModel):
    status: str = "healthy"

@router.get(
        "/health",
        summary="Perform a Health Check",
        status_code=status.HTTP_200_OK,
        response_model=HealthResponse,
)

async def health_check() -> HealthResponse:
    return HealthResponse(status="healthy")

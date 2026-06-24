from collections.abc import AsyncGenerator
from fastapi import FastAPI, status
from httpx import ASGITransport, AsyncClient
import pytest

from support_ai.api.routes.health import router

@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    app = FastAPI()
    app.include_router(router)
    async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
    ) as ac:
        yield ac

@pytest.mark.anyio
async def test_health_check_returns_200_and_healthy_status(
        client: AsyncClient,
) -> None:
    response = await client.get("/health")

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"status": "healthy"}

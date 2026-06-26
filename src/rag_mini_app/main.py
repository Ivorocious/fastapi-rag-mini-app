from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from rag_mini_app.config import get_settings
from rag_mini_app.routers.documents import router as documents_router
from rag_mini_app.routers.query import router as query_router
from rag_mini_app.routers.search import router as search_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = get_settings()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        current_settings = get_settings()
        return {
            "status": "ok",
            "app_name": current_settings.app_name,
            "environment": current_settings.environment,
        }

    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(query_router)

    return app


app = create_app()

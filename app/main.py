"""
LLM Service — FastAPI application.

Production-grade LLM backend with:
- Ollama integration
- Redis-backed session memory
- Streaming support (SSE)
- Structured logging
- Health checks
"""

from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.dependencies import get_redis_client
from app.middleware.auth import AuthMiddleware
from app.middleware.error_handler import ErrorHandlerMiddleware
from app.middleware.logging import RequestLoggingMiddleware
from app.routers import agent, chat, health, models, rag, sessions


def configure_logging() -> None:
    """Configure structlog for structured JSON logging."""
    import logging

    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if not settings.is_production
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    configure_logging()
    logger = structlog.get_logger()

    logger.info(
        "starting",
        service="llm-service",
        port=settings.port,
        ollama_url=settings.ollama_url,
        model=settings.ollama_default_model,
    )

    # Verify Redis connection
    try:
        redis = get_redis_client()
        await redis.ping()
        logger.info("redis_connected", url=settings.redis_url)
    except Exception as e:
        logger.warning("redis_unavailable", error=str(e))

    yield

    # Shutdown
    try:
        redis = get_redis_client()
        await redis.aclose()
    except Exception:
        pass
    logger.info("shutdown_complete")


def create_app() -> FastAPI:
    """Application factory."""
    app = FastAPI(
        title="LLM Service",
        description="Production-grade LLM backend — Ollama + Redis + RAG + Agents",
        version="2.0.0",
        lifespan=lifespan,
    )

    # Middleware (order matters: outermost first)
    app.add_middleware(AuthMiddleware)
    app.add_middleware(ErrorHandlerMiddleware)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(chat.router)
    app.include_router(sessions.router)
    app.include_router(models.router)
    app.include_router(agent.router)
    app.include_router(rag.router)
    app.include_router(health.router)

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.port,
        reload=not settings.is_production,
    )

"""
Auth + rate limiting middleware.

Strategy:
- API key set → require X-API-Key header for all protected routes
- No API key set → auth disabled (open access)
- Unauthenticated requests → rate limited (N req/min per IP)
- Exceed rate limit repeatedly → IP permanently blocked in Redis

Certain routes are always exempt: /health, /docs, /redoc, /openapi.json
"""

import structlog
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.dependencies import get_redis_client

logger = structlog.get_logger()

# Routes exempt from auth
EXEMPT_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
BLOCK_KEY_PREFIX = "llm:blocked:"
RATE_KEY_PREFIX = "llm:ratelimit:"
VIOLATION_KEY_PREFIX = "llm:violations:"


class AuthMiddleware(BaseHTTPMiddleware):
    """API key auth with rate limiting and IP blocking."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        from app.config import settings

        path = request.url.path

        # Skip auth for exempt routes
        if path in EXEMPT_PATHS:
            return await call_next(request)

        # If no API key configured, auth is disabled
        if not settings.api_key:
            return await call_next(request)

        client_ip = _get_client_ip(request)
        api_key = request.headers.get("X-API-Key", "")

        # Check if IP is permanently blocked
        try:
            redis = get_redis_client()
            is_blocked = await redis.exists(f"{BLOCK_KEY_PREFIX}{client_ip}")
            if is_blocked:
                logger.warning("blocked_request", ip=client_ip, path=path)
                return JSONResponse(
                    status_code=403,
                    content={"error": "Forbidden", "detail": "IP permanently blocked"},
                )
        except Exception:
            # Redis down → skip blocking check, fail open
            pass

        # Valid API key → full access
        if api_key == settings.api_key:
            return await call_next(request)

        # No key or wrong key → rate limit
        if api_key and api_key != settings.api_key:
            logger.warning("invalid_api_key", ip=client_ip, path=path)

        # Check rate limit
        try:
            is_allowed = await _check_rate_limit(
                redis, client_ip, settings.rate_limit_rpm, settings.rate_limit_block_after
            )
            if not is_allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "detail": "Too many unauthenticated requests. Use X-API-Key header.",
                    },
                )
        except Exception:
            # Redis down → allow request (fail open)
            pass

        return await call_next(request)


async def _check_rate_limit(redis, client_ip: str, rpm: int, block_threshold: int) -> bool:
    """
    Check and enforce rate limit for an IP.

    Returns True if request is allowed, False if rate limited.
    Blocks IP permanently after block_threshold violations.
    """
    rate_key = f"{RATE_KEY_PREFIX}{client_ip}"
    violation_key = f"{VIOLATION_KEY_PREFIX}{client_ip}"

    # Increment request count
    count = await redis.incr(rate_key)
    if count == 1:
        # First request in window — set TTL
        await redis.expire(rate_key, 60)

    if count > rpm:
        # Rate limit exceeded
        violations = await redis.incr(violation_key)
        if violations == 1:
            await redis.expire(violation_key, 3600)  # Track violations for 1 hour

        logger.warning(
            "rate_limit_exceeded",
            ip=client_ip,
            count=count,
            violations=violations,
        )

        # Auto-block after repeated violations
        if violations >= block_threshold:
            await redis.set(f"{BLOCK_KEY_PREFIX}{client_ip}", "1")
            logger.error("ip_blocked", ip=client_ip, violations=violations)

        return False

    return True


def _get_client_ip(request: Request) -> str:
    """Extract client IP, respecting X-Forwarded-For."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

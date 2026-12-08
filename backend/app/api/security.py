"""
SETU — Optional API Key Authentication & Bounded Sliding-Window Rate Limiting.
Stays frictionless on localhost when SETU_API_KEY is unset and fails closed when configured.
"""

from __future__ import annotations

from collections import deque
import hmac
import os
import threading
import time
from typing import Callable, Deque, Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request, WebSocket, status

_MAX_BUCKETS = 4096
_rate_lock = threading.Lock()
# ponytail: in-memory single-process rate limiter; replace with Redis if horizontally scaled.
_rate_buckets: Dict[Tuple[str, str], Deque[float]] = {}


def get_configured_api_key() -> str:
    return os.getenv("SETU_API_KEY", "").strip()


def _extract_bearer(authorization: Optional[str]) -> str:
    if not authorization:
        return ""
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() == "bearer":
        return token.strip()
    return ""


def is_api_key_valid(
    x_api_key: Optional[str],
    authorization: Optional[str],
    query_key: Optional[str] = None,
) -> bool:
    expected = get_configured_api_key()
    if not expected:
        return True
    for candidate in (x_api_key or "", _extract_bearer(authorization), query_key or ""):
        token = candidate.strip()
        if token and hmac.compare_digest(token, expected):
            return True
    return False


async def require_api_key_if_configured(request: Request) -> None:
    """Enforce X-API-Key or Bearer token when SETU_API_KEY is configured."""
    if not is_api_key_valid(
        request.headers.get("x-api-key"),
        request.headers.get("authorization"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def is_websocket_authorized(websocket: WebSocket) -> bool:
    """Validate WS handshake credentials when SETU_API_KEY is configured."""
    return is_api_key_valid(
        websocket.headers.get("x-api-key"),
        websocket.headers.get("authorization"),
        websocket.query_params.get("api_key"),
    )


def reset_rate_limiter() -> None:
    """Clear rate-limit buckets (used by unit tests)."""
    with _rate_lock:
        _rate_buckets.clear()


def _resolve_rate_limit(default_limit: int) -> int:
    raw = os.getenv("SETU_WRITE_RATE_LIMIT")
    if raw is None or not raw.strip():
        return default_limit
    try:
        return int(raw.strip())
    except ValueError:
        return default_limit


def rate_limit_dependency(
    scope: str,
    default_limit: int = 60,
    window_seconds: float = 60.0,
) -> Callable[[Request], None]:
    """Create a FastAPI dependency enforcing a bounded sliding-window rate limit."""

    async def _limiter(request: Request) -> None:
        limit = _resolve_rate_limit(default_limit)
        if limit <= 0:
            return
        client_host = request.client.host if request.client else "unknown"
        key = (scope, client_host)
        now = time.monotonic()
        cutoff = now - window_seconds

        with _rate_lock:
            bucket = _rate_buckets.get(key)
            if bucket is None:
                if len(_rate_buckets) >= _MAX_BUCKETS:
                    oldest_key = next(iter(_rate_buckets))
                    _rate_buckets.pop(oldest_key, None)
                bucket = deque()
                _rate_buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int(bucket[0] + window_seconds - now) + 1)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please retry shortly.",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

    return _limiter


__all__ = [
    "require_api_key_if_configured",
    "is_websocket_authorized",
    "is_api_key_valid",
    "rate_limit_dependency",
    "reset_rate_limiter",
]

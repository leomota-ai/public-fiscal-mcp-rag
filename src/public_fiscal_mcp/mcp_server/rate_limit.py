"""Lightweight dependency-free per-IP sliding-window rate limiter for remote MCP endpoints."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client identifier."""

    def __init__(
        self,
        *,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be positive.")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    @property
    def max_requests(self) -> int:
        """Maximum allowed requests per window."""
        return self._max_requests

    @property
    def window_seconds(self) -> float:
        """Sliding window length in seconds."""
        return self._window_seconds

    def check(self, client_id: str) -> tuple[bool, int, float]:
        """Record a request attempt and return ``(allowed, remaining, retry_after_seconds)``."""
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._hits[client_id]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(0.0, (bucket[0] + self._window_seconds) - now)
                return False, 0, retry_after
            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return True, remaining, 0.0


def _extract_client_ip(scope: Scope) -> str:
    headers: list[tuple[bytes, bytes]] = scope.get("headers") or []
    for raw_name, raw_value in headers:
        if raw_name.lower() == b"x-forwarded-for":
            forwarded = raw_value.decode("latin-1").strip()
            if forwarded:
                return forwarded.split(",", 1)[0].strip() or "unknown"
    client: Any = scope.get("client")
    if isinstance(client, (tuple, list)) and client:
        return str(client[0])
    return "unknown"


class RateLimitMiddleware:
    """Pure ASGI middleware enforcing per-IP rate limiting on HTTP MCP routes."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limiter: SlidingWindowRateLimiter | None = None,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        exempt_paths: tuple[str, ...] = ("/health",),
    ) -> None:
        self._app = app
        self._limiter = limiter or SlidingWindowRateLimiter(
            max_requests=max_requests,
            window_seconds=window_seconds,
        )
        self._exempt_paths = set(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path", "") in self._exempt_paths:
            await self._app(scope, receive, send)
            return

        client_ip = _extract_client_ip(scope)
        allowed, remaining, retry_after = self._limiter.check(client_ip)
        limit_str = str(self._limiter.max_requests).encode("latin-1")

        if not allowed:
            retry_int = max(1, math.ceil(retry_after))
            body = json.dumps(
                {
                    "error": "rate_limit_exceeded",
                    "retry_after_seconds": round(retry_after, 3),
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 429,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"retry-after", str(retry_int).encode("latin-1")),
                        (b"x-ratelimit-limit", limit_str),
                        (b"x-ratelimit-remaining", b"0"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        remaining_bytes = str(remaining).encode("latin-1")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                headers.append((b"x-ratelimit-limit", limit_str))
                headers.append((b"x-ratelimit-remaining", remaining_bytes))
                message["headers"] = headers
            await send(message)

        await self._app(scope, receive, send_with_headers)

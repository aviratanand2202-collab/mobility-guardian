"""
In-process sliding-window rate limiting for authentication & telemetry ingestion endpoints.

Limitations:
- State is held in-memory within the single FastAPI/uvicorn process documented in
  `docs/deployment.md` and `docs/limitations.md`.
- Does not share counters across multiple hosts or multi-worker deployments;
  horizontal deployments require externalized/reverse-proxy rate limiting.
"""
from __future__ import annotations

from collections import deque
import hashlib
import math
import threading
import time
from typing import Optional

from fastapi import HTTPException, Request, status

from app.config import get_rate_limit_settings, is_rate_limiting_enabled

_MAX_TRACKED_KEYS = 8192


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window request counter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _evict_if_full(self, cutoff: float) -> None:
        if len(self._buckets) < _MAX_TRACKED_KEYS:
            return
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            self._buckets.pop(k, None)
        if len(self._buckets) >= _MAX_TRACKED_KEYS:
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)

    def check_and_record(self, key: str, *, max_requests: int, window_sec: int) -> tuple[bool, int]:
        """Atomically record a request if under limit; return `(allowed, retry_after_sec)`."""
        now = time.monotonic()
        cutoff = now - float(window_sec)
        with self._lock:
            self._evict_if_full(cutoff)
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            else:
                self._prune(dq, cutoff)

            if len(dq) >= max_requests:
                retry_after = max(1, int(math.ceil(dq[0] + float(window_sec) - now)))
                return False, retry_after
            dq.append(now)
            return True, 0

    def is_limited(self, key: str, *, max_requests: int, window_sec: int) -> tuple[bool, int]:
        """Inspect whether `key` has reached `max_requests` within `window_sec` without recording."""
        now = time.monotonic()
        cutoff = now - float(window_sec)
        with self._lock:
            dq = self._buckets.get(key)
            if not dq:
                return False, 0
            self._prune(dq, cutoff)
            if not dq:
                self._buckets.pop(key, None)
                return False, 0
            if len(dq) >= max_requests:
                retry_after = max(1, int(math.ceil(dq[0] + float(window_sec) - now)))
                return True, retry_after
            return False, 0

    def record(self, key: str, *, window_sec: int) -> None:
        """Record an event timestamp (used for failed authentication attempts)."""
        now = time.monotonic()
        cutoff = now - float(window_sec)
        with self._lock:
            self._evict_if_full(cutoff)
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            else:
                self._prune(dq, cutoff)
            dq.append(now)

    def clear_key(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)

    def clear_all(self) -> None:
        with self._lock:
            self._buckets.clear()


_login_ip_limiter = SlidingWindowLimiter()
_login_fail_limiter = SlidingWindowLimiter()
_register_ip_limiter = SlidingWindowLimiter()
_telemetry_patient_limiter = SlidingWindowLimiter()
_telemetry_ip_limiter = SlidingWindowLimiter()


def extract_client_ip(request: Optional[Request]) -> str:
    """
    Extract peer IP populated by ASGI / trusted `--proxy-headers`.
    Falls back to `"local"` for direct internal invocations without a Request object.
    """
    if request is None:
        return "local"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    return str(host).strip() if host else "unknown"


def _hash_key_part(raw: str) -> str:
    return hashlib.sha256((raw or "").strip().lower().encode("utf-8")).hexdigest()[:24]


def _raise_429(detail: str, retry_after: int) -> None:
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(max(1, int(retry_after)))},
    )


def check_login_rate_limit(request: Optional[Request], email: str) -> None:
    """Enforce per-IP login request limit and per-(IP, account) failed-attempt cooldown."""
    if not is_rate_limiting_enabled():
        return
    cfg = get_rate_limit_settings()
    ip = extract_client_ip(request)
    allowed_ip, retry_ip = _login_ip_limiter.check_and_record(
        f"login:ip:{ip}",
        max_requests=cfg["login_ip_max"],
        window_sec=cfg["login_window_sec"],
    )
    if not allowed_ip:
        _raise_429("Too many authentication attempts. Please try again later.", retry_ip)

    acct_key = f"login:fail:{ip}:{_hash_key_part(email)}"
    limited_acct, retry_acct = _login_fail_limiter.is_limited(
        acct_key,
        max_requests=cfg["login_max_attempts"],
        window_sec=cfg["login_window_sec"],
    )
    if limited_acct:
        _raise_429("Too many authentication attempts. Please try again later.", retry_acct)


def record_login_failure(request: Optional[Request], email: str) -> None:
    """Record a failed login attempt against `(client_ip, hashed_email)`."""
    if not is_rate_limiting_enabled():
        return
    cfg = get_rate_limit_settings()
    ip = extract_client_ip(request)
    acct_key = f"login:fail:{ip}:{_hash_key_part(email)}"
    _login_fail_limiter.record(acct_key, window_sec=cfg["login_window_sec"])


def clear_login_failures(request: Optional[Request], email: str) -> None:
    """Reset failed login streak on successful authentication."""
    ip = extract_client_ip(request)
    _login_fail_limiter.clear_key(f"login:fail:{ip}:{_hash_key_part(email)}")


def check_register_rate_limit(request: Optional[Request]) -> None:
    """Enforce per-IP registration rate limit to prevent automated account creation."""
    if not is_rate_limiting_enabled():
        return
    cfg = get_rate_limit_settings()
    ip = extract_client_ip(request)
    allowed, retry_after = _register_ip_limiter.check_and_record(
        f"register:ip:{ip}",
        max_requests=cfg["register_max_attempts"],
        window_sec=cfg["register_window_sec"],
    )
    if not allowed:
        _raise_429("Too many registration attempts. Please try again later.", retry_after)


def check_telemetry_rate_limit(request: Optional[Request], patient_id: str) -> None:
    """Enforce per-patient and per-IP sliding-window limits on telemetry ingestion."""
    if not is_rate_limiting_enabled():
        return
    cfg = get_rate_limit_settings()
    ip = extract_client_ip(request)
    allowed_pat, retry_pat = _telemetry_patient_limiter.check_and_record(
        f"telemetry:pat:{ip}:{_hash_key_part(patient_id)}",
        max_requests=cfg["telemetry_max_requests"],
        window_sec=cfg["telemetry_window_sec"],
    )
    if not allowed_pat:
        _raise_429("Telemetry rate limit exceeded. Slow down request frequency.", retry_pat)

    allowed_ip, retry_ip = _telemetry_ip_limiter.check_and_record(
        f"telemetry:ip:{ip}",
        max_requests=cfg["telemetry_ip_max"],
        window_sec=cfg["telemetry_window_sec"],
    )
    if not allowed_ip:
        _raise_429("Telemetry rate limit exceeded. Slow down request frequency.", retry_ip)


def reset_rate_limiters() -> None:
    """Reset all in-process sliding-window rate-limit buckets (for isolated tests)."""
    for limiter in (
        _login_ip_limiter,
        _login_fail_limiter,
        _register_ip_limiter,
        _telemetry_patient_limiter,
        _telemetry_ip_limiter,
    ):
        limiter.clear_all()

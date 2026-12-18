"""Production safety controls shared by the public API and worker queues."""
from __future__ import annotations

import os
import shutil
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, TypeVar

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

T = TypeVar("T")

MAX_UPLOAD_BYTES = int(os.getenv("GLYDENTIFY_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_DATA_BYTES = int(float(os.getenv("GLYDENTIFY_DATA_MAX_GB", "50")) * 1024**3)
MIN_FREE_BYTES = int(float(os.getenv("GLYDENTIFY_MIN_FREE_GB", "20")) * 1024**3)
_capacity_lock = threading.Lock()
_capacity_cache: dict[str, tuple[float, int]] = {}


class QueueFullError(RuntimeError):
    """Raised when a bounded public work queue has no remaining slots."""


class GpuGate:
    """Serialize GPU work while allowing only a bounded number of waiters."""

    def __init__(self, max_waiting: int = 8) -> None:
        self.max_waiting = max(0, max_waiting)
        self._gpu = threading.Lock()
        self._state = threading.Lock()
        self._waiting = 0
        self._running = 0
        self._operation = ""
        self._started_at = 0.0

    @contextmanager
    def slot(self, operation: str = "gpu") -> Iterator[None]:
        waiting_registered = False
        with self._state:
            if self._gpu.locked() and self._waiting >= self.max_waiting:
                raise QueueFullError("GPU queue is full; try again later.")
            self._waiting += 1
            waiting_registered = True
        try:
            self._gpu.acquire()
            with self._state:
                self._waiting -= 1
                waiting_registered = False
                self._running = 1
                self._operation = operation
                self._started_at = time.time()
            try:
                yield
            finally:
                with self._state:
                    self._running = 0
                    self._operation = ""
                    self._started_at = 0.0
                self._gpu.release()
        except BaseException:
            if waiting_registered:
                with self._state:
                    self._waiting -= 1
            raise

    def run(self, fn: Callable[[], T], operation: str = "gpu") -> T:
        from .usage import emitter as usage, context as usage_context
        submitted = time.monotonic()
        jid = usage_context.get().get("job_id") if operation.startswith("prediction:") else None
        with self.slot(operation=operation):
            started = time.monotonic()
            if jid:
                # Mutate the shared context dict so the endpoint avoids double failure events.
                usage_context.get()["prediction_started"] = True
                usage.emit("prediction_started", job_id=jid, queue_wait_ms=(started-submitted)*1000)
            try:
                result = fn()
            except BaseException:
                if jid: usage.emit("prediction_failed", job_id=jid, error_code="compute", duration_ms=(time.monotonic()-started)*1000)
                raise
            else:
                if jid: usage.emit("prediction_completed", job_id=jid, duration_ms=(time.monotonic()-started)*1000)
                return result

    def status(self) -> dict[str, int | str]:
        with self._state:
            status: dict[str, int | str] = {
                "running": self._running,
                "waiting": self._waiting,
                "max_waiting": self.max_waiting,
            }
            if self._running and self._operation:
                status["operation"] = self._operation
                status["elapsed_seconds"] = int(time.time() - self._started_at)
            return status


def assert_data_capacity(data_dir: Path) -> None:
    """Refuse new retained work before it can exhaust the compute node."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_key = str(data_dir.resolve())
    now = time.monotonic()
    with _capacity_lock:
        cached = _capacity_cache.get(cache_key)
    if cached and now - cached[0] < 60:
        total = cached[1]
    else:
        total = sum(path.stat().st_size for path in data_dir.rglob("*") if path.is_file())
        with _capacity_lock:
            _capacity_cache[cache_key] = (now, total)
    free = shutil.disk_usage(data_dir).free
    if total >= MAX_DATA_BYTES or free < MIN_FREE_BYTES:
        raise HTTPException(
            status_code=507,
            detail="Storage safety limit reached; new jobs are temporarily disabled.",
        )


class PublicRateLimitMiddleware(BaseHTTPMiddleware):
    """Small in-process limiter for the single-worker public deployment."""

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.enabled = os.getenv("GLYDENTIFY_PUBLIC_LIMITS", "0") == "1"
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    @staticmethod
    def _bucket(request: Request) -> tuple[str, int, int]:
        path = request.url.path
        if request.method == "POST" and path == "/api/predict":
            return "prediction", 10, 3600
        if request.method == "POST" and path == "/api/evidence/verify":
            return "evidence", 3, 3600
        return "general", 60, 60

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if not self.enabled or request.url.path == "/api/health":
            return await call_next(request)
        forwarded = request.headers.get("x-forwarded-for", "").split(",", 1)[0].strip()
        client = forwarded or (request.client.host if request.client else "unknown")
        bucket, limit, window = self._bucket(request)
        now = time.monotonic()
        key = (client, bucket)
        with self._lock:
            events = self._events[key]
            while events and events[0] <= now - window:
                events.popleft()
            if len(events) >= limit:
                retry_after = max(1, int(events[0] + window - now))
                return JSONResponse(
                    {"detail": "Request limit reached; try again later."},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )
            events.append(now)
        return await call_next(request)

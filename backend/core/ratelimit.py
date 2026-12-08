"""A small in-memory rate limiter, used to slow down password-guessing against the login endpoint.

Without this, the PBKDF2 password hashing and JWT signing in ``backend/core/auth.py`` guard against
a stolen database and a forged token, but nothing stops an attacker from simply trying passwords
over the network as fast as it responds. This is deliberately scoped to the login endpoint only
(see ``backend/api/routes.py``), not every API route: throttling every endpoint has different
tradeoffs (exempting health checks, already-authenticated callers, the heavier upload endpoint
needing its own limit, and so on), so it is listed as a separate, not-yet-done roadmap item rather
than folded into this.

This is in-memory and per-process by design, which is the right tradeoff for how VisionGuard ships
today: one API process, one SQLite database, one admin account. It resets if the process restarts,
and -- this is the one real limit worth knowing -- it does **not** share state across multiple API
processes or replicas. If VisionGuard is ever run with more than one API worker/replica behind a
load balancer, an attacker could spread guesses across them and this limiter would not see the
combined rate; that would need a shared store such as Redis instead. Documented in the roadmap as a
known limit, not hidden.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class RateLimiter:
    """A fixed-window limiter keyed by an arbitrary string (here, the caller's IP address).

    ``max_attempts`` attempts are allowed per ``window_seconds``, counted per key independently.
    Thread-safe: FastAPI/Starlette can run sync route dependencies in a thread pool, so two login
    attempts can genuinely race here.
    """

    max_attempts: int
    window_seconds: float
    _attempts: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

    def check(self, key: str, *, now: float | None = None) -> float | None:
        """Record an attempt for ``key`` unless the limit is already hit.

        Returns ``None`` if the attempt is allowed (and records it), or the number of seconds
        until the next attempt would be allowed if the caller has hit the limit (and does *not*
        record this one -- a request that gets rejected doesn't also consume a future slot).
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            attempts = self._attempts.setdefault(key, deque())
            cutoff = now - self.window_seconds
            while attempts and attempts[0] <= cutoff:
                attempts.popleft()
            if len(attempts) >= self.max_attempts:
                retry_after = attempts[0] + self.window_seconds - now
                return max(retry_after, 0.0)
            attempts.append(now)
            return None

    def reset(self, key: str) -> None:
        """Forget a key's attempts, e.g. after a successful login, so a legitimate user who
        mistyped their password a few times isn't then throttled on their very next, correct
        attempt."""
        with self._lock:
            self._attempts.pop(key, None)

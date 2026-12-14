"""Brute-force protection for the login endpoint.

HIPAA's Security Rule asks for log-in monitoring (45 CFR 164.308(a)(5)(ii)(C)).
After `login_max_failures` failed attempts for one username within
`login_window_seconds`, further attempts for that username are refused with
429 and a Retry-After header until the window has passed, even with the right
password. A successful login clears the counter.

The state is per process. That is enough for a single API instance; with
several replicas, move it to Redis or the database.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable


class LoginGuard:
    def __init__(self, max_failures: int, window_seconds: int, clock: Callable[[], float] = time.monotonic):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._clock = clock
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @staticmethod
    def _key(username: str) -> str:
        return username.strip().lower()

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._failures[key]
        while attempts and now - attempts[0] >= self.window_seconds:
            attempts.popleft()
        return attempts

    def retry_after(self, username: str) -> int:
        """Seconds until this username may try again; 0 if it is not locked."""
        if self.max_failures <= 0:
            return 0
        key = self._key(username)
        with self._lock:
            now = self._clock()
            attempts = self._prune(key, now)
            if len(attempts) < self.max_failures:
                return 0
            return max(1, int(attempts[0] + self.window_seconds - now + 0.999))

    def record_failure(self, username: str) -> None:
        key = self._key(username)
        with self._lock:
            now = self._clock()
            self._prune(key, now).append(now)

    def record_success(self, username: str) -> None:
        with self._lock:
            self._failures.pop(self._key(username), None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()


_guard: LoginGuard | None = None


def get_login_guard() -> LoginGuard:
    global _guard
    if _guard is None:
        from app.config import get_settings

        s = get_settings()
        _guard = LoginGuard(s.login_max_failures, s.login_window_seconds)
    return _guard

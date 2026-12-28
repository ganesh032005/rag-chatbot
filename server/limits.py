"""In-memory sliding-window rate limiter (one process; use Redis for several)."""
from __future__ import annotations

import math
import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, limit: int, seconds: float):
        self.limit, self.seconds = limit, seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> int | None:
        """Count one attempt. Returns None if allowed, else how many seconds to wait."""
        t = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:  # forget idle keys so memory stays bounded
                self._hits = {k: q for k, q in self._hits.items() if q and q[-1] > t - self.seconds}
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= t - self.seconds:
                q.popleft()
            if len(q) >= self.limit:
                return math.ceil(q[0] + self.seconds - t)
            q.append(t)
            return None

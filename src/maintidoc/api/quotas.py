"""Per-user request quota (brief §9): at most N questions per sliding hour, else HTTP 429."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

WINDOW_S = 3600.0


class RequestQuota:
    def __init__(self, per_hour: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_hour, self.clock = per_hour, clock
        self._times: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        """Count the request if the user is under the quota; False means: refuse it."""
        now = self.clock()
        with self._lock:
            times = self._times[user_id]
            while times and now - times[0] >= WINDOW_S:
                times.popleft()
            if len(times) >= self.per_hour:
                return False
            times.append(now)
            return True

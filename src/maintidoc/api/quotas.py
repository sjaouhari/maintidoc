"""Per-user quotas (brief §9): questions per sliding hour and GPU seconds per day, else 429."""

from __future__ import annotations

import datetime as dt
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


def utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


class GpuQuota:
    """Per-user daily cap of GPU seconds, as reported by the model server (brief §9).

    The question that crosses the cap is answered; the next ones get HTTP 429 until the next
    UTC day. The mock and CPU backends report 0 s.
    """

    def __init__(self, per_day: float, today: Callable[[], dt.date] = utc_today) -> None:
        self.per_day, self.today = per_day, today
        self._used: dict[tuple[str, dt.date], float] = defaultdict(float)
        self._lock = threading.Lock()

    def exhausted(self, user_id: str) -> bool:
        with self._lock:
            return self._used[(user_id, self.today())] >= self.per_day

    def add(self, user_id: str, seconds: float) -> None:
        with self._lock:
            self._used[(user_id, self.today())] += max(seconds, 0.0)

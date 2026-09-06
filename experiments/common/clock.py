"""Injectable clocks.

Every deadline and sleep in a runner goes through one of these. That is what
lets a 12 h endurance script be exercised end to end in a few seconds, which in
turn is the only practical way to debug it before the hand is on the bench.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """The slice of time a runner is allowed to depend on."""

    def monotonic(self) -> float: ...

    def wall(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class RealClock:
    """Wall-clock time."""

    def monotonic(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class SimClock:
    """Virtual time. ``sleep`` advances the clock instead of blocking.

    Args:
        time_scale: How much faster than real time to run. ``inf`` (the
            default) makes sleeps free, so a 12 h run finishes as fast as the
            code can execute. A finite value still sleeps, which is useful when
            you want to watch the console scroll at a readable pace.
        start_wall: Fixed epoch seconds, so runs are reproducible.
    """

    def __init__(self, time_scale: float = float("inf"), start_wall: float = 1_800_000_000.0) -> None:
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        self.time_scale = float(time_scale)
        self._start_wall = float(start_wall)
        self._t = 0.0

    def monotonic(self) -> float:
        return self._t

    def wall(self) -> float:
        return self._start_wall + self._t

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        self._t += float(seconds)
        if self.time_scale != float("inf"):
            time.sleep(seconds / self.time_scale)

    def advance(self, seconds: float) -> None:
        """Move virtual time forward without pretending to sleep."""
        self._t += float(seconds)

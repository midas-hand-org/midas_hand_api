"""Communication statistics and rate-limited logging for the Dynamixel bus.

The SDK's sync readers cache the last successful reply and return it verbatim
when a transaction fails, so a dropped packet is indistinguishable from "the
value did not change" unless the failure is counted. Over a long unattended run
that turns a comms fault into what looks like perfect tracking. :class:`CommStats`
makes the failures observable, and :class:`RateLimitedLogger` keeps a flapping
connector from writing gigabytes of identical error lines.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class CommStats:
    """Counters for one :class:`~.dynamixel_client.DynamixelClient`.

    Attributes:
        reads: Sync-read transactions attempted.
        read_failures: Sync-read transactions that exhausted their retries.
        stale_returns: Reads that returned cached data because of a failure.
            Every one of these is a sample the caller must not treat as fresh.
        unavailable: Per-motor count of replies missing from an otherwise
            successful sync read, keyed by motor ID.
        writes / write_failures: The same for sync and byte writes.
        alerts: Replies carrying only the Dynamixel alert bit (0x80). These do
            not fail the transaction but do mean a motor has raised a hardware
            error, so they are worth surfacing.
        by_comm_result: Raw SDK ``COMM_*`` result code histogram, which
            separates bus timeouts from CRC corruption.
    """

    reads: int = 0
    read_failures: int = 0
    stale_returns: int = 0
    unavailable: Dict[int, int] = field(default_factory=dict)
    writes: int = 0
    write_failures: int = 0
    alerts: int = 0
    by_comm_result: Dict[int, int] = field(default_factory=dict)

    def record_unavailable(self, motor_id: int) -> None:
        self.unavailable[int(motor_id)] = self.unavailable.get(int(motor_id), 0) + 1

    def record_comm_result(self, comm_result: int) -> None:
        key = int(comm_result)
        self.by_comm_result[key] = self.by_comm_result.get(key, 0) + 1

    @property
    def read_failure_rate(self) -> float:
        """Failed sync reads as a fraction of attempts (0.0 when idle)."""
        return self.read_failures / self.reads if self.reads else 0.0

    def snapshot(self) -> dict:
        """Return a plain dict suitable for logging or serialisation."""
        return {
            "reads": self.reads,
            "read_failures": self.read_failures,
            "read_failure_rate": self.read_failure_rate,
            "stale_returns": self.stale_returns,
            "unavailable_total": sum(self.unavailable.values()),
            "unavailable": dict(self.unavailable),
            "writes": self.writes,
            "write_failures": self.write_failures,
            "alerts": self.alerts,
            "by_comm_result": dict(self.by_comm_result),
        }

    def reset(self) -> None:
        """Zero every counter, for per-window rate measurements."""
        self.reads = 0
        self.read_failures = 0
        self.stale_returns = 0
        self.unavailable = {}
        self.writes = 0
        self.write_failures = 0
        self.alerts = 0
        self.by_comm_result = {}


class RateLimitedLogger:
    """Emit at most one message per key per ``interval_s``, counting the rest.

    A bad connector can fault every transaction. At sync-read rates that is
    hundreds of identical log lines per second, which both floods the disk and
    slows the control loop enough to cause further faults.
    """

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = float(interval_s)
        self._last: Dict[object, float] = {}
        self._suppressed: Dict[object, int] = {}

    def log(
        self,
        level: int,
        key: object,
        message: str,
        *args: object,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        log = logger or logging.getLogger()
        now = time.monotonic()
        last = self._last.get(key)
        if last is not None and (now - last) < self.interval_s:
            self._suppressed[key] = self._suppressed.get(key, 0) + 1
            return
        suppressed = self._suppressed.pop(key, 0)
        self._last[key] = now
        if suppressed:
            log.log(level, message + " (%d similar suppressed)", *args, suppressed)
        else:
            log.log(level, message, *args)

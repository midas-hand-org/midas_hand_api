"""A stand-in for :class:`PaxiniHandSensor` with drift and dropout injection."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

FINGER_POINTS = {"thumb": 127, "index": 52, "middle": 52, "ring": 52}


class FakeTactileSensor:
    """Mirrors the parts of PaxiniHandSensor the runners touch."""

    def __init__(
        self,
        clock,
        *,
        fingers=("thumb", "index", "middle", "ring"),
        drift_n_per_hour: float = 0.05,
        disconnect_after_s: Optional[float] = None,
        seed: int = 0,
    ) -> None:
        self.clock = clock
        self.fingers = list(fingers)
        self.drift_n_per_hour = float(drift_n_per_hour)
        self.disconnect_after_s = disconnect_after_s
        self._rng = np.random.default_rng(seed)
        self._t0 = clock.monotonic()
        self._connected = True
        self._error: Optional[str] = None
        self._seq = 0
        self._grasping = False
        self._reconnects = 0

    # -- state the runner drives -------------------------------------------

    def set_grasping(self, grasping: bool) -> None:
        self._grasping = bool(grasping)

    # -- sensor surface ----------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    @property
    def frame_seq(self) -> int:
        return self._seq

    @property
    def last_frame_monotonic(self) -> float:
        return self.clock.monotonic()

    @property
    def reconnect_count(self) -> int:
        return self._reconnects

    def is_streaming(self, max_age_s: float = 1.0) -> bool:
        self._maybe_drop()
        return self._connected

    def connect(self) -> None:
        self._connected = True
        self._error = None

    def disconnect(self) -> None:
        self._connected = False

    def close(self) -> None:
        self.disconnect()

    def reconnect(self, settle_s: float = 0.5) -> None:
        self.disconnect_after_s = None
        self._connected = True
        self._error = None
        self._reconnects += 1

    def recalibrate(self, settle_s: float = 0.5) -> None:
        return None

    def _maybe_drop(self) -> None:
        if (
            self.disconnect_after_s is not None
            and (self.clock.monotonic() - self._t0) >= self.disconnect_after_s
            and self._connected
        ):
            self._connected = False
            self._error = "simulated Paxini serial connection lost"

    def read_latest(self) -> Dict[str, np.ndarray]:
        self._maybe_drop()
        if not self._connected:
            raise RuntimeError(f"PaxiniHandSensor reader is stopped: {self._error}")
        self._seq += 1
        hours = (self.clock.monotonic() - self._t0) / 3600.0
        drift = self.drift_n_per_hour * hours
        out = {}
        for name in self.fingers:
            n = FINGER_POINTS[name]
            frame = np.zeros((n, 3))
            frame[:, 2] = drift + self._rng.normal(0.0, 0.01, n)
            if self._grasping:
                # A localised contact patch of ~12 taxels.
                patch = slice(n // 2 - 6, n // 2 + 6)
                frame[patch, 2] += 0.35 + self._rng.normal(0.0, 0.01, 12)
            out[name] = frame
        return out

    def read_tactile_fz(self) -> Dict[str, np.ndarray]:
        return {k: v[:, 2] for k, v in self.read_latest().items()}

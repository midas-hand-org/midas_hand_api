"""Abort and cool-down logic for unattended runs.

Kept as a pure function of a sample plus internal timers so the whole decision
table can be unit-tested without a hand attached. The runner owns the motion
response (open the hand, disable torque, wait); this module only decides.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


class Action(enum.Enum):
    """What the runner should do about the current sample."""

    OK = "ok"
    WARN = "warn"
    PAUSE_COOL = "pause_cool"
    ABORT = "abort"


# Dynamixel Hardware Error Status(70) bits.
HW_ERR_INPUT_VOLTAGE = 0b0000_0001
HW_ERR_OVERHEATING = 0b0000_0100
HW_ERR_MOTOR_ENCODER = 0b0000_1000
HW_ERR_ELECTRICAL_SHOCK = 0b0001_0000
HW_ERR_OVERLOAD = 0b0010_0000

HW_ERROR_NAMES = {
    HW_ERR_INPUT_VOLTAGE: "input voltage",
    HW_ERR_OVERHEATING: "overheating",
    HW_ERR_MOTOR_ENCODER: "motor encoder",
    HW_ERR_ELECTRICAL_SHOCK: "electrical shock",
    HW_ERR_OVERLOAD: "overload",
}


@dataclass(frozen=True)
class SafetyLimits:
    """Thresholds for the endurance run.

    Temperature defaults sit well below the XM335's own 80 deg C shutdown so an
    abort is a decision we made, not a protection we tripped. v1 reached thermal
    equilibrium near 49 deg C, so 62 deg C should never be seen; seeing it is
    itself a finding.
    """

    temp_warn_c: float = 55.0
    temp_pause_c: float = 62.0
    temp_abort_c: float = 72.0
    temp_resume_c: float = 48.0

    volt_min_v: float = 10.5
    volt_max_v: float = 14.5

    comm_fail_rate_warn: float = 0.02
    comm_fail_rate_abort: float = 0.25

    # Hardware error bits that end the run. Encoder, shock, overload and
    # overheat all mean the mechanism is in trouble.
    hw_error_abort_mask: int = (
        HW_ERR_OVERHEATING
        | HW_ERR_MOTOR_ENCODER
        | HW_ERR_ELECTRICAL_SHOCK
        | HW_ERR_OVERLOAD
    )

    # Tracking error is NOT an abort criterion. In a current-limited grasp the
    # object stopping the finger short of its commanded position is the whole
    # design, so a large error is normal operation, not a fault. Left here as
    # infinity so the code path stays testable.
    track_err_abort_rad: float = float("inf")
    track_err_abort_cycles: int = 10

    min_free_gb: float = 2.0


@dataclass
class SafetySample:
    """One observation for :meth:`SafetyMonitor.evaluate`."""

    t: float
    track_err_motor: Optional[int] = None
    temperatures_c: Sequence[float] = ()
    voltages_v: Sequence[float] = ()
    hw_error_bits: Sequence[int] = ()
    torque_enabled: Sequence[int] = ()
    comm_fail_rate: float = 0.0
    max_track_err_rad: float = 0.0
    free_gb: float = float("inf")


@dataclass
class SafetyMonitor:
    """Stateful evaluator. One instance per run."""

    limits: SafetyLimits = field(default_factory=SafetyLimits)
    _track_err_streak: int = 0
    _cooling: bool = False

    @property
    def cooling(self) -> bool:
        return self._cooling

    def evaluate(self, sample: SafetySample) -> Tuple[Action, List[str]]:
        """Return the action to take and the reasons for it."""

        reasons: List[str] = []
        action = Action.OK

        def escalate(new: Action, reason: str) -> None:
            nonlocal action
            reasons.append(reason)
            order = [Action.OK, Action.WARN, Action.PAUSE_COOL, Action.ABORT]
            if order.index(new) > order.index(action):
                action = new

        temps = np.asarray(sample.temperatures_c, dtype=float)
        if temps.size:
            hottest = float(np.max(temps))
            motor = int(np.argmax(temps))
            if hottest >= self.limits.temp_abort_c:
                escalate(Action.ABORT, f"motor {motor} at {hottest:.0f} C >= abort {self.limits.temp_abort_c:.0f} C")
            elif hottest >= self.limits.temp_pause_c:
                escalate(Action.PAUSE_COOL, f"motor {motor} at {hottest:.0f} C >= pause {self.limits.temp_pause_c:.0f} C")
            elif hottest >= self.limits.temp_warn_c:
                escalate(Action.WARN, f"motor {motor} at {hottest:.0f} C >= warn {self.limits.temp_warn_c:.0f} C")

        volts = np.asarray(sample.voltages_v, dtype=float)
        if volts.size:
            lo, hi = float(np.min(volts)), float(np.max(volts))
            if lo < self.limits.volt_min_v:
                escalate(Action.ABORT, f"bus voltage {lo:.1f} V below {self.limits.volt_min_v:.1f} V")
            elif hi > self.limits.volt_max_v:
                escalate(Action.ABORT, f"bus voltage {hi:.1f} V above {self.limits.volt_max_v:.1f} V")

        for motor, bits in enumerate(sample.hw_error_bits):
            flagged = int(bits) & self.limits.hw_error_abort_mask
            if flagged:
                names = ", ".join(
                    name for bit, name in HW_ERROR_NAMES.items() if flagged & bit
                )
                escalate(Action.ABORT, f"motor {motor} hardware error: {names}")
            elif int(bits):
                escalate(Action.WARN, f"motor {motor} hardware error bits 0x{int(bits):02x}")

        for motor, enabled in enumerate(sample.torque_enabled):
            if not enabled:
                escalate(Action.ABORT, f"motor {motor} torque disabled itself")

        if sample.comm_fail_rate >= self.limits.comm_fail_rate_abort:
            escalate(Action.ABORT, f"comm failure rate {sample.comm_fail_rate:.1%}")
        elif sample.comm_fail_rate >= self.limits.comm_fail_rate_warn:
            escalate(Action.WARN, f"comm failure rate {sample.comm_fail_rate:.1%}")

        if sample.max_track_err_rad >= self.limits.track_err_abort_rad:
            self._track_err_streak += 1
            if self._track_err_streak >= self.limits.track_err_abort_cycles:
                escalate(
                    Action.ABORT,
                    f"free-pose tracking error {sample.max_track_err_rad:.2f} rad"
                    + (f" on motor {sample.track_err_motor}"
                       if sample.track_err_motor is not None else "")
                    + f" for {self._track_err_streak} cycles",
                )
            else:
                escalate(Action.WARN,
                         f"free-pose tracking error {sample.max_track_err_rad:.2f} rad")
        else:
            self._track_err_streak = 0

        if sample.free_gb < self.limits.min_free_gb:
            escalate(Action.ABORT, f"only {sample.free_gb:.1f} GB free")

        if action is Action.PAUSE_COOL:
            self._cooling = True
        return action, reasons

    def cooldown_done(self, temperatures_c: Sequence[float]) -> bool:
        """True once the hand is cool enough to resume cycling."""

        temps = np.asarray(temperatures_c, dtype=float)
        if not temps.size:
            return True
        done = float(np.max(temps)) <= self.limits.temp_resume_c
        if done:
            self._cooling = False
        return done

"""Triggered high-rate capture for impact events.

A pendulum strike deflects the joint for roughly 10-50 ms, so the capture has to
already be running when it happens. This keeps a preallocated ring buffer of the
most recent samples, watches for a velocity or current excursion, then keeps
sampling for a post-trigger window and dumps the whole span.

Velocity is the primary trigger: during a torqued hold the velocity baseline is
essentially zero, whereas absolute current is pose-dependent. Current is kept as
a secondary, baseline-relative trigger. Every channel is stored raw so the
trigger decision can be re-derived offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TriggerConfig:
    velocity_rad_s: float = 1.0
    current_delta_ma: float = 150.0
    baseline_window_s: float = 0.5
    hold_samples: int = 2
    refractory_s: float = 3.0


@dataclass(frozen=True)
class CaptureConfig:
    pre_s: float = 2.0
    post_s: float = 2.0
    expected_hz: float = 500.0
    trigger: TriggerConfig = field(default_factory=TriggerConfig)

    @property
    def capacity(self) -> int:
        return max(16, int(np.ceil((self.pre_s + self.post_s + 0.5) * self.expected_hz)))


@dataclass
class ImpactEvent:
    """One captured strike."""

    index: int
    trigger_t: float
    trigger_reason: str
    t: np.ndarray            # (n,) sample times, seconds
    pos_rad: np.ndarray      # (n, m)
    vel_rad_s: np.ndarray
    cur_ma: np.ndarray
    read_ok: np.ndarray
    motor_ids: Tuple[int, ...]
    hold_target_rad: np.ndarray
    sample_hz_mean: float
    sample_hz_p99_gap_s: float

    def summary(self, settle_s: float = 1.5, settle_window_s: float = 0.5) -> Dict[str, float]:
        """Peak deflection, recovery, and the residual offset.

        The residual -- settled pose after the strike minus settled pose before
        it -- is the damage indicator, and it is only meaningful if the hand is
        not re-homed between strikes. Trend ``residual_signed_rad``, never
        ``residual_max_rad``: see the comment in the body.
        """

        rel = self.t - self.trigger_t
        pre = rel < 0
        post = rel >= settle_s
        post_window = post & (rel < settle_s + settle_window_s)
        out: Dict[str, float] = {}
        if pre.any():
            before = self.pos_rad[pre].mean(axis=0)
        else:
            before = self.pos_rad[0]
        after = (
            self.pos_rad[post_window].mean(axis=0)
            if post_window.any()
            else self.pos_rad[-1]
        )
        deviation = np.abs(self.pos_rad - before)
        out["peak_deflection_rad"] = float(deviation.max())
        out["peak_deflection_motor"] = int(np.unravel_index(deviation.argmax(), deviation.shape)[1])
        out["peak_current_ma"] = float(np.abs(self.cur_ma).max())
        out["peak_velocity_rad_s"] = float(np.abs(self.vel_rad_s).max())

        # Residual: settled pose after the strike minus settled pose before it.
        #
        # BOTH signs are reported, and the distinction matters more than it
        # looks. A magnitude-only residual is non-negative by construction, so
        # summing it across strikes climbs even when the true drift is exactly
        # zero -- 30 strikes of symmetric noise at 1 mrad accumulate a spurious
        # 2.2 deg of "damage". Cumulative-drift analysis must use the SIGNED
        # value; the magnitude is only useful per strike.
        residual = after - before
        worst = int(np.abs(residual).argmax())
        out["residual_max_rad"] = float(np.abs(residual).max())
        out["residual_signed_rad"] = float(residual[worst])
        out["residual_motor"] = worst
        out["residual_per_motor_rad"] = [float(v) for v in residual]
        # Recovery: first post-trigger time the deflection falls back inside band.
        band = 0.02
        after_trigger = rel >= 0
        if after_trigger.any():
            dev = deviation[after_trigger].max(axis=1)
            times = rel[after_trigger]
            inside = np.where(dev <= band)[0]
            out["recovery_s"] = float(times[inside[0]]) if inside.size else float("nan")
        out["samples"] = int(self.t.size)
        return out


class RingCapture:
    """Preallocated ring buffer with a velocity/current trigger."""

    def __init__(
        self,
        read_fn: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
        clock,
        config: CaptureConfig,
        motor_ids: Sequence[int],
        *,
        read_ok_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.read_fn = read_fn
        self.clock = clock
        self.config = config
        self.motor_ids = tuple(int(m) for m in motor_ids)
        self.read_ok_fn = read_ok_fn or (lambda: True)
        m, cap = len(self.motor_ids), config.capacity
        self._t = np.zeros(cap)
        self._pos = np.zeros((cap, m), dtype=np.float32)
        self._vel = np.zeros((cap, m), dtype=np.float32)
        self._cur = np.zeros((cap, m), dtype=np.float32)
        self._ok = np.zeros(cap, dtype=np.uint8)
        self._write = 0
        self._filled = 0
        self._hold = 0
        self._last_event_t = -np.inf
        self.hold_target = np.zeros(m)
        self.events_captured = 0

    def arm(self, hold_target_rad: Sequence[float]) -> None:
        """Reset the buffer for a new strike.

        Arming clears the refractory timer as well. The refractory exists to
        suppress the pendulum's rebound *within* one strike; arming is an
        explicit "ready for the next one", so it must not be gated by it.
        """

        self.hold_target = np.asarray(hold_target_rad, dtype=float)
        self._write = 0
        self._filled = 0
        self._hold = 0
        self._last_event_t = -np.inf

    def poll_once(self) -> Tuple[bool, str]:
        """Take one sample. Returns ``(triggered, reason)``."""

        pos, vel, cur = self.read_fn()
        i = self._write % self.config.capacity
        self._t[i] = self.clock.monotonic()
        self._pos[i] = pos
        self._vel[i] = vel
        self._cur[i] = cur
        self._ok[i] = 1 if self.read_ok_fn() else 0
        self._write += 1
        self._filled = min(self._filled + 1, self.config.capacity)

        trig = self.config.trigger
        reason = ""
        if float(np.abs(vel).max()) >= trig.velocity_rad_s:
            reason = "velocity"
        else:
            baseline = self._current_baseline()
            if baseline is not None and float(np.abs(np.abs(cur) - baseline).max()) >= trig.current_delta_ma:
                reason = "current"
        if reason:
            self._hold += 1
            if (
                self._hold >= trig.hold_samples
                and (self._t[i] - self._last_event_t) >= trig.refractory_s
            ):
                return True, reason
        else:
            self._hold = 0
        return False, ""

    def _current_baseline(self) -> Optional[np.ndarray]:
        if self._filled < 8:
            return None
        n = min(self._filled, int(self.config.trigger.baseline_window_s * self.config.expected_hz))
        n = max(4, n)
        idx = (self._write - np.arange(1, n + 1)) % self.config.capacity
        return np.median(np.abs(self._cur[idx]), axis=0)

    def _ordered(self) -> Tuple[np.ndarray, ...]:
        cap = self.config.capacity
        if self._filled < cap:
            sl = slice(0, self._write)
            return self._t[sl], self._pos[sl], self._vel[sl], self._cur[sl], self._ok[sl]
        order = (self._write + np.arange(cap)) % cap
        return self._t[order], self._pos[order], self._vel[order], self._cur[order], self._ok[order]

    def capture(self, trigger_reason: str, poll_interval_s: float = 0.0) -> ImpactEvent:
        """Keep sampling for the post window, then return the captured span."""

        trigger_t = self.clock.monotonic()
        end = trigger_t + self.config.post_s
        while self.clock.monotonic() < end:
            self.poll_once()
            if poll_interval_s:
                self.clock.sleep(poll_interval_s)
        self._last_event_t = trigger_t

        t, pos, vel, cur, ok = self._ordered()
        keep = (t >= trigger_t - self.config.pre_s) & (t <= trigger_t + self.config.post_s)
        t, pos, vel, cur, ok = t[keep], pos[keep], vel[keep], cur[keep], ok[keep]
        gaps = np.diff(t) if t.size > 1 else np.array([0.0])
        self.events_captured += 1
        return ImpactEvent(
            index=self.events_captured,
            trigger_t=trigger_t,
            trigger_reason=trigger_reason,
            t=t, pos_rad=pos, vel_rad_s=vel, cur_ma=cur, read_ok=ok,
            motor_ids=self.motor_ids,
            hold_target_rad=self.hold_target.copy(),
            sample_hz_mean=float(1.0 / gaps.mean()) if gaps.mean() > 0 else 0.0,
            sample_hz_p99_gap_s=float(np.percentile(gaps, 99)) if gaps.size else 0.0,
        )


def write_event(event: ImpactEvent, out_dir: Path | str, metadata: Dict) -> Path:
    """Save one event as .npz plus a human-readable .yaml sidecar."""

    import yaml

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"strike_{event.index:04d}"
    npz = out_dir / f"{stem}.npz"
    np.savez_compressed(
        npz,
        t=event.t, pos_rad=event.pos_rad, vel_rad_s=event.vel_rad_s,
        cur_ma=event.cur_ma, read_ok=event.read_ok,
        motor_ids=np.asarray(event.motor_ids), hold_target_rad=event.hold_target_rad,
        trigger_t=event.trigger_t,
    )
    payload = {
        "index": event.index,
        "trigger_reason": event.trigger_reason,
        "sample_hz_mean": round(event.sample_hz_mean, 1),
        "sample_p99_gap_ms": round(event.sample_hz_p99_gap_s * 1000, 3),
        "motor_ids": list(event.motor_ids),
        "summary": {k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in event.summary().items()},
        **metadata,
    }
    (out_dir / f"{stem}.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    return npz


def pendulum_energy(mass_kg: float, length_m: float, angle_deg: float) -> Dict[str, float]:
    """Release energy and impact speed for a simple pendulum."""

    theta = np.radians(angle_deg)
    drop = length_m * (1.0 - np.cos(theta))
    energy = mass_kg * 9.80665 * drop
    return {
        "energy_j": float(energy),
        "impact_speed_m_s": float(np.sqrt(2 * 9.80665 * drop)),
        "momentum_ns": float(mass_kg * np.sqrt(2 * 9.80665 * drop)),
        "drop_m": float(drop),
    }

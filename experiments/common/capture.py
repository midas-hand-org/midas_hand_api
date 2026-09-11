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

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Sequence, Tuple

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
        # Pace on a schedule: a fixed sleep after each read would add the read
        # time (~2 ms on the real bus) to every period and halve the rate.
        next_poll = trigger_t
        while self.clock.monotonic() < end:
            self.poll_once()
            if poll_interval_s:
                next_poll += poll_interval_s
                delay = next_poll - self.clock.monotonic()
                if delay > 0:
                    self.clock.sleep(delay)
                else:
                    next_poll = self.clock.monotonic()  # fell behind; do not try to catch up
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


#: Paxini full scale is 25 N per taxel. An unsigned Fz that wrapped from one LSB
#: below zero decodes to 25.5 N, so anything above this can only be a wrap.
TACTILE_WRAP_N = 25.2


class TactileTrace:
    """Raw tactile frames for one finger, time-stamped on the host clock.

    The Paxini board streams at ~83-90 Hz while the impact capture polls the
    motors several times faster, so :meth:`sample` is called on every motor
    poll and keeps a frame only when the sensor's frame counter has advanced.
    Frames sit in a bounded deque sized like the motor ring buffer;
    :meth:`window` cuts the span around a trigger for the npz, and
    :func:`tactile_window_summary` reduces it to the per-strike columns.

    At 83 Hz a 10 ms contact transient is aliased, not measured. What the trace
    can show is that contact happened where and when the video says it did, and
    that the pad's baseline is the same before and after the strike.
    """

    def __init__(self, capacity: int) -> None:
        self._t: Deque[float] = deque(maxlen=capacity)
        self._seq: Deque[int] = deque(maxlen=capacity)
        self._fz: Deque[np.ndarray] = deque(maxlen=capacity)
        self.last_seq: Optional[int] = None
        self.read_failures = 0

    def reset(self) -> None:
        self._t.clear()
        self._seq.clear()
        self._fz.clear()
        self.last_seq = None

    def sample(self, t: float, seq: int, fz: np.ndarray) -> bool:
        """Store ``fz`` if ``seq`` advanced since the last stored frame."""

        if self.last_seq is not None and int(seq) == self.last_seq:
            return False
        self.last_seq = int(seq)
        self._t.append(float(t))
        self._seq.append(int(seq))
        self._fz.append(np.asarray(fz, dtype=np.float32).copy())
        return True

    def window(self, trigger_t: float, pre_s: float, post_s: float) -> Dict[str, np.ndarray]:
        """Frames within ``[trigger_t - pre_s, trigger_t + post_s]``, absolute time."""

        t = np.asarray(self._t, dtype=float)
        if t.size == 0:
            return {
                "tac_t": np.zeros(0),
                "tac_seq": np.zeros(0, dtype=np.int64),
                "tac_fz_n": np.zeros((0, 0), dtype=np.float32),
            }
        keep = (t >= trigger_t - pre_s) & (t <= trigger_t + post_s)
        fz = np.stack(list(self._fz))
        return {
            "tac_t": t[keep],
            "tac_seq": np.asarray(self._seq, dtype=np.int64)[keep],
            "tac_fz_n": fz[keep],
        }


def tactile_window_summary(
    window: Dict[str, np.ndarray],
    trigger_t: float,
    *,
    active_threshold_n: float = 0.2,
    contact_threshold_n: float = 0.5,
    pre_s: float = 0.5,
    peak_s: float = 0.3,
    settle_s: float = 1.5,
    settle_window_s: float = 0.5,
) -> Dict[str, float]:
    """Reduce one strike's tactile window to the ``tac_*`` columns.

    Summed Fz over the pad, with wrapped taxels (above :data:`TACTILE_WRAP_N`)
    zeroed and counted rather than summed as 25.5 N spikes. ``tac_contact`` is 1
    when the peak in the ``peak_s`` after the trigger rises at least
    ``contact_threshold_n`` above the pre-strike mean; ``tac_shift_fz_n`` is the
    settled post-strike mean minus the pre-strike mean, the baseline-integrity
    check.
    """

    t = np.asarray(window.get("tac_t", np.zeros(0)), dtype=float)
    fz = np.asarray(window.get("tac_fz_n", np.zeros((0, 0))), dtype=float)
    nan = float("nan")
    out: Dict[str, float] = {
        "tac_frames": int(t.size), "tac_frame_hz": nan, "tac_pre_fz_n": nan,
        "tac_peak_fz_n": nan, "tac_post_fz_n": nan, "tac_shift_fz_n": nan,
        "tac_peak_taxels": 0, "tac_wrapped": 0, "tac_contact": 0,
    }
    if t.size == 0 or fz.ndim != 2 or fz.shape[0] != t.size:
        return out
    wrapped = fz > TACTILE_WRAP_N
    corrected = np.where(wrapped, 0.0, np.clip(fz, 0.0, None))
    fz_sum = corrected.sum(axis=1)
    n_active = (corrected > active_threshold_n).sum(axis=1)
    rel = t - trigger_t
    out["tac_wrapped"] = int(wrapped.sum())
    if t.size > 1 and t[-1] > t[0]:
        out["tac_frame_hz"] = float((t.size - 1) / (t[-1] - t[0]))
    pre = (rel < 0) & (rel >= -pre_s)
    peak = (rel >= 0) & (rel <= peak_s)
    post = (rel >= settle_s) & (rel < settle_s + settle_window_s)
    if pre.any():
        out["tac_pre_fz_n"] = float(fz_sum[pre].mean())
    if peak.any():
        out["tac_peak_fz_n"] = float(fz_sum[peak].max())
        out["tac_peak_taxels"] = int(n_active[peak].max())
    if post.any():
        out["tac_post_fz_n"] = float(fz_sum[post].mean())
    if pre.any() and post.any():
        out["tac_shift_fz_n"] = out["tac_post_fz_n"] - out["tac_pre_fz_n"]
    if pre.any() and peak.any():
        out["tac_contact"] = int(out["tac_peak_fz_n"] - out["tac_pre_fz_n"] >= contact_threshold_n)
    return out


def write_event(
    event: ImpactEvent,
    out_dir: Path | str,
    metadata: Dict,
    extra_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Save one event as .npz plus a human-readable .yaml sidecar.

    ``extra_arrays`` are stored alongside the motor channels -- the tactile
    window from :class:`TactileTrace` goes in this way.
    """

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
        **(extra_arrays or {}),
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
        "type": "bob",
        "energy_j": float(energy),
        "impact_speed_m_s": float(np.sqrt(2 * 9.80665 * drop)),
        "momentum_ns": float(mass_kg * np.sqrt(2 * 9.80665 * drop)),
        "drop_m": float(drop),
    }


def rod_pendulum_energy(
    mass_kg: float,
    length_m: float,
    angle_deg: float,
    *,
    pivot_offset_m: float = 0.0,
    tip_mass_kg: float = 0.0,
) -> Dict[str, float]:
    """Release energy and tip speed for a uniform rod swung about a hole near one end.

    The rod pivots ``pivot_offset_m`` from one end and strikes with the other; an
    optional point mass ``tip_mass_kg`` (a hemispherical striker cap) sits at the
    striking end. The keys shared with :func:`pendulum_energy` keep their meaning
    at the contact point: ``impact_speed_m_s`` is the tip speed and
    ``momentum_ns`` is ``m_eff * v_tip`` with ``m_eff = I / r**2`` -- the mass
    the finger actually collides with, one third of the rod mass for a uniform
    rod struck at its end. ``drop_m`` is the centre-of-mass drop.

    ``period_s`` is the small-angle free-swing period. It is the bench check on
    the uniform-rod assumption: time 20 swings and compare.
    """

    g = 9.80665
    m, length, a, m_tip = float(mass_kg), float(length_m), float(pivot_offset_m), float(tip_mass_kg)
    if m <= 0 or length <= 0:
        raise ValueError("Rod mass and length must be positive")
    if not 0.0 <= a < length / 2.0:
        raise ValueError("The pivot must lie between the end and the middle of the rod")
    if m_tip < 0:
        raise ValueError("tip_mass_kg cannot be negative")

    radius = length - a                       # pivot to the striking tip
    total = m + m_tip
    # Uniform rod about a pivot a from one end: two cantilevered segments.
    inertia = (m / length) * ((length - a) ** 3 + a**3) / 3.0 + m_tip * radius**2
    com = (m * (length / 2.0 - a) + m_tip * radius) / total

    theta = np.radians(angle_deg)
    drop = com * (1.0 - np.cos(theta))
    energy = total * g * drop
    omega = np.sqrt(2.0 * energy / inertia)
    v_tip = omega * radius
    m_eff = inertia / radius**2
    return {
        "type": "uniform_rod",
        "energy_j": float(energy),
        "impact_speed_m_s": float(v_tip),
        "momentum_ns": float(m_eff * v_tip),
        "drop_m": float(drop),
        "effective_mass_kg": float(m_eff),
        "inertia_kgm2": float(inertia),
        "com_m": float(com),
        "strike_radius_m": float(radius),
        "omega_rad_s": float(omega),
        "period_s": float(2.0 * np.pi * np.sqrt(inertia / (total * g * com))),
    }

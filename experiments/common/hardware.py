"""Bring-up, teardown, and the real-vs-simulated wiring.

``MidasHand.wait_until_reached`` sleeps on the real clock, so a runner that used
it would take 12 real hours even under ``SimClock``. :func:`move_and_settle` is
the clock-aware equivalent, and both the hardware and dry-run paths use it so
the code under test is the same either way.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from midas_hand_api import (
    DEFAULT_CONFIG_PATH,
    HandConfig,
    MidasHand,
    PaxiniConfig,
    PaxiniHandSensor,
)

from .clock import Clock, RealClock


@dataclass
class Rig:
    """Everything a runner talks to."""

    hand: MidasHand
    clock: Clock
    tactile: Optional[object] = None
    simulated: bool = False
    _closed: bool = False

    @property
    def n_motors(self) -> int:
        return len(self.hand.motor_ids)

    def close(self) -> None:
        """Disable torque and release the ports. Safe to call more than once.

        Idempotent on purpose: runners close explicitly at the end of a happy
        path *and* from a ``finally``, and a second ``shutdown()`` against a
        closed client would otherwise spend five retries printing errors.
        """

        if self._closed:
            return
        self._closed = True
        try:
            self.hand.shutdown()
        finally:
            if self.tactile is not None:
                try:
                    self.tactile.close()
                except Exception:
                    pass


def load_config(hand_port: Optional[str] = None, config_path=None) -> HandConfig:
    """Load pinned calibration, falling back to code defaults."""

    path = config_path or DEFAULT_CONFIG_PATH
    config = HandConfig.load(path) if Path_exists(path) else HandConfig()
    if hand_port:
        from dataclasses import replace

        config = replace(config, port=hand_port)
    return config


def Path_exists(path) -> bool:
    from pathlib import Path

    try:
        return Path(path).exists()
    except TypeError:
        return False


def build_rig(
    *,
    dry_run: bool = False,
    hand_port: Optional[str] = None,
    config_path=None,
    need_tactile: bool = False,
    tactile_port: Optional[str] = None,
    fz_wrap_threshold_n: Optional[float] = None,
    clock: Optional[Clock] = None,
    time_scale: float = float("inf"),
    sim_fault=None,
    tactile_disconnect_after_s: Optional[float] = None,
    operating_mode: Optional[int] = None,
    tactile_median_window: Optional[int] = None,
    tactile_publish_rate_hz: Optional[float] = None,
) -> Rig:
    """Construct a real or simulated rig. The single place that branches.

    ``operating_mode`` overrides ``HandConfig.operating_mode`` (which is a code
    default, not persisted in the saved calibration). Use
    ``ct.OPERATING_MODE_POSITION`` (3) for free-space metrology, where the
    current cap of mode 5 would otherwise leave the servo short of target by a
    variable amount and inflate the measured spread. Keep the default mode 5 for
    anything that makes contact: a force-limited grasp and a joint that yields
    under impact both depend on it.
    """

    if dry_run:
        from ..sim.fake_client import SimDynamixelClient
        from ..sim.fake_tactile import FakeTactileSensor
        from .clock import SimClock

        sim_clock = clock or SimClock(time_scale=time_scale)
        # Use the same saved calibration a real run would, so the dry run
        # exercises the actual home_offsets and sign conventions rather than
        # code defaults. That is the whole point of rehearsing.
        config = load_config(hand_port, config_path)
        if operating_mode is not None:
            config = replace(config, operating_mode=int(operating_mode))
        hand = MidasHand(config, autoconnect=False)
        hand.dxl_client = SimDynamixelClient(
            config.motor_ids, clock=sim_clock, config=config, fault=sim_fault
        )
        tactile = (
            FakeTactileSensor(sim_clock, disconnect_after_s=tactile_disconnect_after_s)
            if need_tactile
            else None
        )
        hand.tactile_sensor = tactile
        return Rig(hand=hand, clock=sim_clock, tactile=tactile, simulated=True)

    real_clock = clock or RealClock()
    config = load_config(hand_port, config_path)
    if operating_mode is not None:
        config = replace(config, operating_mode=int(operating_mode))
    tactile = None
    if need_tactile:
        # The impact capture wants every raw frame: median_window=1 and a
        # publish rate above the board's ~90 Hz so read_latest() never lags.
        paxini_kwargs = {"port": tactile_port, "fz_wrap_threshold_n": fz_wrap_threshold_n}
        if tactile_median_window is not None:
            paxini_kwargs["median_window"] = int(tactile_median_window)
        if tactile_publish_rate_hz is not None:
            paxini_kwargs["publish_rate_hz"] = float(tactile_publish_rate_hz)
        tactile = PaxiniHandSensor(PaxiniConfig(**paxini_kwargs))
    hand = MidasHand(config, tactile_sensor=tactile)
    return Rig(hand=hand, clock=real_clock, tactile=tactile, simulated=False)


def move_and_settle(
    rig: Rig,
    target_rad: Sequence[float],
    *,
    tolerance_rad: Optional[float] = 0.02,
    velocity_threshold_rad_s: float = 0.05,
    timeout_s: float = 6.0,
    poll_interval_s: float = 0.02,
    dwell_s: float = 0.0,
    motor_indices: Optional[Sequence[int]] = None,
    should_stop=None,
    require_motion: bool = True,
    motion_grace_s: float = 0.5,
) -> Tuple[bool, float]:
    """Command a pose and wait for it to settle, on the injected clock.

    Settling requires the position tolerance *and* the velocity threshold to
    hold, then an optional dwell. Sampling before that point measures the
    commanded velocity profile rather than steady-state tracking.

    Pass ``tolerance_rad=None`` to gate on velocity alone. That is the correct
    mode for a pose that ends in **contact**: the object stops the finger short
    of its commanded position, so a position tolerance can never be met and the
    move would always report unsettled no matter how still the hand is. A
    current-limited grasp is *supposed* to sit with a large position error --
    that error is the grasp force.

    ``motor_indices`` restricts both gates to those motors. Use it: a settled
    joint still reports one or two encoder counts of apparent velocity from
    quantisation (~0.024-0.048 rad/s here), so requiring all thirteen motors to
    be simultaneously under a tight threshold is a gate that rarely closes, and
    the move silently runs to its timeout instead.

    ``require_motion`` guards the case that makes a velocity-only gate
    dangerous: at the instant a move is commanded the joint has not begun
    accelerating, so it is *already* below the velocity threshold and the gate
    closes immediately. The move then reports success without the hand having
    gone anywhere. With this set, stillness only counts once motion has actually
    been observed, or once ``motion_grace_s`` has passed without any (which is
    the legitimate no-op case where the hand is already at the target).

    Returns:
        ``(settled, seconds_taken)``.
    """

    hand, clock = rig.hand, rig.clock
    target = np.asarray(target_rad, dtype=np.float64)
    hand.set_positions(target, clip=True)
    start = clock.monotonic()
    deadline = start + timeout_s
    settled_at: Optional[float] = None
    seen_motion = not require_motion

    while clock.monotonic() < deadline:
        if should_stop is not None and should_stop():
            return False, clock.monotonic() - start
        pos, vel, _cur = hand.read_pos_vel_cur()
        if motor_indices is not None:
            sel = list(motor_indices)
            pos_err = np.abs(target[sel] - pos[sel])
            speed = np.abs(vel[sel])
        else:
            pos_err = np.abs(target - pos)
            speed = np.abs(vel)
        position_ok = True if tolerance_rad is None else bool(np.all(pos_err <= tolerance_rad))
        moving = bool(np.any(speed > velocity_threshold_rad_s))
        if moving:
            seen_motion = True
        elif not seen_motion and (clock.monotonic() - start) >= motion_grace_s:
            # Never moved: the hand was already there.
            seen_motion = True
        ok = position_ok and not moving and seen_motion
        if ok:
            if settled_at is None:
                settled_at = clock.monotonic()
            if clock.monotonic() - settled_at >= dwell_s:
                return True, clock.monotonic() - start
        else:
            settled_at = None
        clock.sleep(poll_interval_s)
    return False, clock.monotonic() - start


def bring_up(
    rig: Rig,
    *,
    enable_torque: bool = True,
    profile_velocity_rad_s: Optional[float] = 3.0,
    profile_acceleration_rad_s2: Optional[float] = 25.0,
    recalibrate_tactile: bool = True,
) -> dict:
    """Configure the hand and return a health report for the manifest."""

    hand = rig.hand
    report: dict = {}
    report["ping"] = {int(k): int(v) for k, v in hand.ping().items()}
    report["model_mismatches"] = {int(k): int(v) for k, v in hand.verify_models().items()}
    hand.configure(enable_torque=False)
    hand.set_motion_profile(
        profile_velocity_rad_s=profile_velocity_rad_s,
        profile_acceleration_rad_s2=profile_acceleration_rad_s2,
    )
    if enable_torque:
        hand.enable_torque()
    report["hardware_error_status"] = {
        int(k): int(v) for k, v in hand.read_hardware_error_status().items()
    }
    try:
        volts, temps = hand.read_volt_temp()
        report["voltage_v"] = [round(float(v), 2) for v in volts]
        report["temperature_c"] = [float(t) for t in temps]
    except Exception as exc:  # a missing register should not stop a run
        report["volt_temp_error"] = str(exc)

    if rig.tactile is not None and recalibrate_tactile:
        try:
            rig.tactile.recalibrate()
            report["tactile_recalibrated"] = True
        except Exception as exc:
            report["tactile_recalibrated"] = False
            report["tactile_error"] = str(exc)
    return report


def measure_loop_rate(rig: Rig, samples: int = 200) -> dict:
    """Measure the achieved sync-read rate, for the manifest."""

    import time as _time

    hand = rig.hand
    periods = []
    last = _time.perf_counter()
    for _ in range(samples):
        hand.read_pos_vel_cur()
        now = _time.perf_counter()
        periods.append(now - last)
        last = now
    arr = np.asarray(periods[1:])
    return {
        "samples": int(arr.size),
        "mean_hz": float(1.0 / arr.mean()) if arr.size else 0.0,
        "median_hz": float(1.0 / np.median(arr)) if arr.size else 0.0,
        "p99_period_ms": float(np.percentile(arr, 99) * 1000.0) if arr.size else 0.0,
    }

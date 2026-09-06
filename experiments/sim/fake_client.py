"""A duck-typed stand-in for :class:`DynamixelClient`.

``MidasHand`` only reaches the bus through ``self.dxl_client``, so injecting
this exercises the real calibration, expansion and FK code paths with no
hardware. It models enough physics -- first-order position tracking, current
proportional to tracking error and clipped at the goal-current limit, and a
lumped thermal rise -- to drive the thermal guard and produce plausible logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from midas_hand_api.actuators import control_table as ct
from midas_hand_api.actuators.comm_stats import CommStats, RateLimitedLogger
from midas_hand_api.config import HandConfig


@dataclass
class FaultSpec:
    """Faults to inject, so recovery paths get exercised in dry runs."""

    read_fail_prob: float = 0.0
    overheat_after_s: Optional[float] = None
    hw_error_after_s: Optional[float] = None
    seed: int = 0


class SimDynamixelClient:
    """Simulated bus. Positions in/out are RAW (pre-offset), like the real client."""

    def __init__(
        self,
        motor_ids: Sequence[int],
        *,
        clock,
        config: Optional[HandConfig] = None,
        tau_s: float = 0.08,
        ambient_c: float = 24.0,
        steady_state_c: float = 49.0,
        thermal_tau_s: float = 900.0,
        fault: Optional[FaultSpec] = None,
    ) -> None:
        self.motor_ids = [int(m) for m in motor_ids]
        self.clock = clock
        self.config = config or HandConfig(motor_ids=tuple(self.motor_ids))
        self.n = len(self.motor_ids)
        self.tau_s = float(tau_s)
        self.ambient_c = float(ambient_c)
        self.steady_state_c = float(steady_state_c)
        self.thermal_tau_s = float(thermal_tau_s)
        self.fault = fault or FaultSpec()
        self._rng = np.random.default_rng(self.fault.seed)

        self.pos_scale = ct.XM335_T323_POSITION_UNIT_RAD
        self.vel_scale = ct.XM335_T323_VELOCITY_UNIT_RAD_S
        self.cur_scale = ct.XM335_T323_CURRENT_UNIT_MA

        self.stats = CommStats()
        self.last_read_ok = True
        self._log_limiter = RateLimitedLogger(interval_s=1.0)

        self._raw_pos = np.array(self.config.home_offsets_array, dtype=float)
        self._goal_raw = self._raw_pos.copy()
        self._vel = np.zeros(self.n)
        self._cur = np.zeros(self.n)
        self._temp = np.full(self.n, self.ambient_c)
        self._volt = np.full(self.n, 12.0)
        self._hw_err = np.zeros(self.n, dtype=int)
        self._torque = np.zeros(self.n, dtype=int)
        self._goal_current = np.full(self.n, float(self.config.goal_current_limit))
        self._t_last = clock.monotonic()
        self._t0 = clock.monotonic()
        self._contact_raw: Optional[np.ndarray] = None
        self.is_connected = True
        self.writes: List[tuple] = []

    # -- physics -----------------------------------------------------------

    def _step(self) -> None:
        now = self.clock.monotonic()
        dt = max(0.0, now - self._t_last)
        self._t_last = now
        if dt == 0.0:
            return

        target = self._goal_raw.copy()
        if self._contact_raw is not None:
            # A compliant object: the finger cannot close past the contact.
            target = np.maximum(target, self._contact_raw)

        alpha = 1.0 - np.exp(-dt / self.tau_s)
        err = np.where(self._torque > 0, target - self._raw_pos, 0.0)
        step = err * alpha
        self._vel = step / dt
        self._raw_pos = self._raw_pos + step

        # Current tracks the residual error and saturates at the goal current.
        residual = np.abs(self._goal_raw - self._raw_pos)
        self._cur = np.clip(residual * 4000.0, 0.0, self._goal_current) * (
            self._torque > 0
        )

        # Lumped thermal model driven by dissipated power.
        duty = np.clip(self._cur / max(1.0, float(np.max(self._goal_current))), 0.0, 1.0)
        equilibrium = self.ambient_c + duty * (self.steady_state_c - self.ambient_c)
        self._temp += (equilibrium - self._temp) * (1.0 - np.exp(-dt / self.thermal_tau_s))

        elapsed = now - self._t0
        if self.fault.overheat_after_s is not None and elapsed >= self.fault.overheat_after_s:
            self._temp[0] = 80.0
        if self.fault.hw_error_after_s is not None and elapsed >= self.fault.hw_error_after_s:
            self._hw_err[0] = 0b0010_0000  # overload

    def set_contact(self, contact_raw: Optional[np.ndarray]) -> None:
        """Set a raw-space closing limit, modelling a grasped object."""
        self._contact_raw = None if contact_raw is None else np.asarray(contact_raw, float)

    def inject_impact(self, motor_index: int, delta_rad: float) -> None:
        """Displace one joint instantaneously, as a pendulum strike would."""
        self._raw_pos[motor_index] += float(delta_rad)

    # -- client surface ----------------------------------------------------

    def connect(self) -> None:
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        if disable_torque:
            self._torque[:] = 0
        self.is_connected = False

    def check_connected(self) -> None:
        if not self.is_connected:
            raise OSError("Must call connect() first.")

    def ping(self, motor_ids=None, retries: int = 3, retry_interval: float = 0.05):
        ids = self.motor_ids if motor_ids is None else [int(m) for m in motor_ids]
        return {m: ct.XM335_T323_MODEL_NUMBER for m in ids}

    def set_torque_enabled(self, motor_ids, enabled, retries=1, retry_interval=0.1, verify=False):
        for motor_id in motor_ids:
            self._torque[self.motor_ids.index(int(motor_id))] = int(bool(enabled))

    def write_byte(self, motor_ids, value, address):
        self.stats.writes += 1
        if address == ct.ADDR_TORQUE_ENABLE:
            self.set_torque_enabled(motor_ids, bool(value))
        return []

    def read_byte_data(self, motor_ids, address) -> Dict[int, int]:
        self._step()
        out = {}
        for motor_id in motor_ids:
            i = self.motor_ids.index(int(motor_id))
            if address == ct.ADDR_HARDWARE_ERROR_STATUS:
                out[int(motor_id)] = int(self._hw_err[i])
            elif address == ct.ADDR_TORQUE_ENABLE:
                out[int(motor_id)] = int(self._torque[i])
            else:
                out[int(motor_id)] = 0
        return out

    def read_hardware_error_status(self, motor_ids=None) -> Dict[int, int]:
        ids = self.motor_ids if motor_ids is None else motor_ids
        return self.read_byte_data(ids, ct.ADDR_HARDWARE_ERROR_STATUS)

    def sync_write(self, motor_ids, values, address, size) -> None:
        self.stats.writes += 1
        self.writes.append((list(motor_ids), list(values), address, size))
        if address == ct.ADDR_GOAL_POSITION:
            for motor_id, raw in zip(motor_ids, values):
                self._goal_raw[self.motor_ids.index(int(motor_id))] = float(raw) * self.pos_scale
        elif address == ct.ADDR_GOAL_CURRENT:
            for motor_id, raw in zip(motor_ids, values):
                self._goal_current[self.motor_ids.index(int(motor_id))] = float(raw)

    def write_desired_pos(self, motor_ids, positions_rad) -> None:
        self.sync_write(
            motor_ids,
            [float(p) / self.pos_scale for p in positions_rad],
            ct.ADDR_GOAL_POSITION,
            ct.LEN_GOAL_POSITION,
        )

    def _maybe_fail(self) -> bool:
        self.stats.reads += 1
        if self.fault.read_fail_prob and self._rng.random() < self.fault.read_fail_prob:
            self.stats.read_failures += 1
            self.stats.stale_returns += 1
            self.last_read_ok = False
            return True
        self.last_read_ok = True
        return False

    def read_pos(self) -> np.ndarray:
        self._step()
        self._maybe_fail()
        return self._raw_pos.copy()

    def read_vel(self) -> np.ndarray:
        self._step()
        self._maybe_fail()
        return self._vel.copy()

    def read_cur(self) -> np.ndarray:
        self._step()
        self._maybe_fail()
        return self._cur.copy()

    def read_pos_vel(self) -> Tuple[np.ndarray, np.ndarray]:
        self._step()
        self._maybe_fail()
        return self._raw_pos.copy(), self._vel.copy()

    def read_pos_vel_cur(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._step()
        self._maybe_fail()
        return self._raw_pos.copy(), self._vel.copy(), self._cur.copy()

    def read_volt_temp(self) -> Tuple[np.ndarray, np.ndarray]:
        self._step()
        self._maybe_fail()
        return self._volt.copy(), np.round(self._temp).copy()

    def read_temperature(self) -> np.ndarray:
        return self.read_volt_temp()[1]

    def read_voltage(self) -> np.ndarray:
        return self.read_volt_temp()[0]

    def set_bus_watchdog(self, period_s) -> None:
        self.stats.writes += 1

    def set_return_delay_time_us(self, delay_us: float = 0.0) -> None:
        self.stats.writes += 1

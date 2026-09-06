"""Kinematic coupling for Midas hand passive DIP joints.

The 3 non-thumb fingers each have a passive DIP joint mechanically coupled
to the PIP joint via a rigid linkage. The functions below interpolate the
four-bar lookup table generated from the MIDAS finger linkage geometry.

Full 16-DOF joint-space layout (joint index 0–15):

    Joint | Motor ID | Finger | Joint name      | Type
    ------|----------|--------|-----------------|-------
    0     | 0        | Thumb  | IP              | active
    1     | 1        | Thumb  | MCP             | active
    2     | 2        | Thumb  | CMC flex        | active
    3     | 3        | Thumb  | CMC abduct      | active
    4     | 4        | Index  | PIP             | active
    5     | —        | Index  | DIP             | passive (coupled to joint 4)
    6     | 5        | Index  | MCP flex        | active
    7     | 6        | Index  | MCP abduct      | active
    8     | 7        | Middle | PIP             | active
    9     | —        | Middle | DIP             | passive (coupled to joint 8)
    10    | 8        | Middle | MCP flex        | active
    11    | 9        | Middle | MCP abduct      | active
    12    | 10       | Ring   | PIP             | active
    13    | —        | Ring   | DIP             | passive (coupled to joint 12)
    14    | 11       | Ring   | MCP flex        | active
    15    | 12       | Ring   | MCP abduct      | active

Passive joints sit at indices (5, 9, 13). The driving PIP motors are at
0-indexed positions (4, 7, 10) in the 13-element motor array (motor IDs 4, 7, 10).

Two sign conventions meet in this module; mixing them silently yields zeros.

* **Lookup convention** -- ``pip_dip_linkage_lookup.csv`` is tabulated over
  ``q_pip in [0, +1.4835]`` rad (0..85 deg) with ``q_dip`` running 0..-1.94 rad.
  :func:`pip_to_dip_position` and friends speak this convention.
* **Motor convention** -- the hand homes PIP toward its ``+1`` hard stop with a
  negative CAD offset (see ``homing.FINGER_HOMING_TABLE``), so *flexion is
  negative* in motor space: the URDF limit is ``[-1.45, 0]`` and example grasps
  command ``-0.514``.

Feeding a motor-space PIP angle straight into :func:`pip_to_dip_position` puts
every real flexion below the table's lower bound, where ``clamp=True`` pins it
to ``q_pip=0`` and returns ``q_dip=0``. Use
:func:`passive_dip_from_pip_motor` (and :func:`passive_dip_velocity_from_pip_motor`)
whenever the input comes from motor space.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np

from .fourbar_lookup import PipDipLookup

_LOOKUP_FILENAME = "pip_dip_linkage_lookup.csv"


@lru_cache(maxsize=1)
def _pip_dip_lookup() -> PipDipLookup:
    """Load the packaged PIP-DIP lookup table once."""

    resource = resources.files(__package__).joinpath("assets", _LOOKUP_FILENAME)
    with resources.as_file(resource) as path:
        return PipDipLookup.from_csv(path)


@lru_cache(maxsize=1)
def _pip_dip_jacobian_table() -> tuple[np.ndarray, np.ndarray]:
    lookup = _pip_dip_lookup()
    return lookup.q_pip, np.gradient(lookup.q_dip, lookup.q_pip)


def _is_scalar(value: Any) -> bool:
    return np.isscalar(value) or np.asarray(value).ndim == 0


def _maybe_scalar(reference: Any, value: np.ndarray | float) -> np.ndarray | float:
    return float(value) if _is_scalar(reference) else value


def pip_to_dip_position(
    pip_rad: float | np.ndarray,
    *,
    clamp: bool = True,
) -> float | np.ndarray:
    """Map PIP joint position to the coupled passive DIP position.

    Args:
        pip_rad: PIP simulator joint position in radians.
        clamp: Clip PIP positions outside the lookup range to the nearest
            endpoint before interpolation.
    """

    q_dip = _pip_dip_lookup().evaluate(pip_rad, clamp=clamp)["q_dip"]
    return _maybe_scalar(pip_rad, q_dip)


def pip_to_dip_jacobian(
    pip_rad: float | np.ndarray,
    *,
    clamp: bool = True,
) -> float | np.ndarray:
    """Return ``d(DIP position) / d(PIP position)`` from the lookup table."""

    q_pip, jacobian = _pip_dip_jacobian_table()
    q = np.asarray(pip_rad, dtype=float)
    q_eval = np.clip(q, q_pip[0], q_pip[-1]) if clamp else q
    result = np.interp(q_eval, q_pip, jacobian)
    return _maybe_scalar(pip_rad, result)


def pip_to_dip_velocity(
    pip_vel_rad_s: float | np.ndarray,
    pip_rad: float | np.ndarray = 0.0,
    *,
    clamp: bool = True,
) -> float | np.ndarray:
    """Map PIP velocity to coupled passive DIP velocity.

    The four-bar coupling is nonlinear, so velocity is
    ``pip_to_dip_jacobian(pip_rad) * pip_vel_rad_s``. ``pip_rad`` defaults to
    zero for backwards compatibility with the previous one-argument API.
    """

    result = np.asarray(pip_to_dip_jacobian(pip_rad, clamp=clamp)) * np.asarray(
        pip_vel_rad_s,
        dtype=float,
    )
    if _is_scalar(pip_vel_rad_s) and _is_scalar(pip_rad):
        return float(result)
    return result


# ---------------------------------------------------------------------------
# Motor-space wrappers
#
# The lookup table is tabulated for positive PIP flexion; the hand's motor
# space uses negative flexion. These wrappers do the conversion in one place so
# callers cannot silently land outside the table domain and read back zero.
# ---------------------------------------------------------------------------

_DOMAIN_WARNED = False


def _warn_if_outside_domain(q_pip_lookup: float | np.ndarray) -> None:
    """Warn once if a lookup-convention angle falls outside the table domain.

    Reported in motor space, since that is what the caller supplied.
    """

    global _DOMAIN_WARNED
    if _DOMAIN_WARNED:
        return
    lookup = _pip_dip_lookup()
    q = np.asarray(q_pip_lookup, dtype=float)
    # Tolerance, not 1e-9: a settled joint at the open pose sits a few encoder
    # counts either side of zero, and a PIP reading +0.002 rad is measurement
    # noise about zero flexion, not a sign-convention mistake. One encoder count
    # is 1.53 mrad; 0.01 rad is ~6.5 counts.
    edge = 0.01
    if np.any(q < lookup.q_pip[0] - edge) or np.any(q > lookup.q_pip[-1] + edge):
        _DOMAIN_WARNED = True
        logging.warning(
            "Motor-space PIP angle %s rad is outside the coupled-DIP lookup range "
            "[%.4f, %.4f] rad; the DIP estimate is clamped and will understate "
            "flexion. Motor-space PIP flexion is negative -- a positive value "
            "here usually means a sign-convention mistake.",
            np.array2string(-q, precision=4),
            -lookup.q_pip[-1],
            -lookup.q_pip[0],
        )


def passive_dip_from_pip_motor(
    pip_motor_rad: float | np.ndarray,
    *,
    clamp: bool = True,
) -> float | np.ndarray:
    """Return the coupled passive DIP angle for a *motor-space* PIP angle.

    Motor-space PIP flexion is negative while the four-bar lookup table is
    tabulated over positive PIP angles, so the argument is negated before the
    lookup. The returned DIP angle is negative in flexion, matching both the
    URDF ``<finger>_dip_joint`` convention and the sign of ``q_dip`` in the
    table.

    Args:
        pip_motor_rad: PIP angle in motor space (flexion negative).
        clamp: Clip out-of-range angles to the nearest table endpoint.
    """

    q_lookup = -np.asarray(pip_motor_rad, dtype=float)
    _warn_if_outside_domain(q_lookup)
    q_dip = _pip_dip_lookup().evaluate(q_lookup, clamp=clamp)["q_dip"]
    return _maybe_scalar(pip_motor_rad, q_dip)


def passive_dip_velocity_from_pip_motor(
    pip_motor_vel_rad_s: float | np.ndarray,
    pip_motor_rad: float | np.ndarray = 0.0,
    *,
    clamp: bool = True,
) -> float | np.ndarray:
    """Return the coupled passive DIP velocity for *motor-space* inputs.

    With ``q_dip(q) = f(-q)`` the chain rule gives
    ``dq_dip/dt = -f'(-q) * dq/dt``, so the jacobian is evaluated at the
    negated angle and the result negated.
    """

    q_lookup = -np.asarray(pip_motor_rad, dtype=float)
    _warn_if_outside_domain(q_lookup)
    jac = np.asarray(pip_to_dip_jacobian(q_lookup, clamp=clamp))
    result = -jac * np.asarray(pip_motor_vel_rad_s, dtype=float)
    if _is_scalar(pip_motor_vel_rad_s) and _is_scalar(pip_motor_rad):
        return float(result)
    return result

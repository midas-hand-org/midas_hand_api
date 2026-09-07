"""Named poses for the characterisation runs.

Flexion is negative in motor space. Finger triples are ordered
(PIP, MCP flex, MCP abduct); the thumb is (IP, MCP, CMC side, CMC roll).
Values follow the existing examples so the experiments exercise the same
configurations the hand is already demonstrated in.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

THUMB_MOTORS = (0, 1, 2, 3)
FINGER_MOTORS: Dict[str, tuple] = {
    "index": (4, 5, 6),
    "middle": (7, 8, 9),
    "ring": (10, 11, 12),
}
FINGER_NAMES = tuple(FINGER_MOTORS)

#: Fully open: every joint at its software zero.
OPEN = np.zeros(13)

#: Per-finger flexion for a power grasp, from examples/kapandji_test.py.
GRASP_FINGER = np.array([-0.514, -0.953, 0.0])

#: Thumb opposition for the grasp, from examples/finger_touch.py ("middle").
GRASP_THUMB = np.array([0.1273, -0.9434, 0.5016, 1.5585])


def _apply(target: np.ndarray, motors: Sequence[int], values: Sequence[float]) -> np.ndarray:
    for motor_id, value in zip(motors, values):
        target[motor_id] = value
    return target


def grasp_pose(depth: float = 1.0) -> np.ndarray:
    """Closed pose for the endurance cycle.

    Args:
        depth: Scales finger and thumb flexion. Tune this on the actual object
            until the contact motors reach the goal-current limit -- a
            force-limited grasp is insensitive to sub-millimetre object drift,
            a position-limited one is not.
    """

    target = np.zeros(13)
    for motors in FINGER_MOTORS.values():
        _apply(target, motors, GRASP_FINGER * depth)
    _apply(target, THUMB_MOTORS, GRASP_THUMB * depth)
    return target


def open_pose() -> np.ndarray:
    return OPEN.copy()


def repeatability_pose(digit: str) -> np.ndarray:
    """Dial-indicator target pose, one digit flexed and the rest at zero."""

    target = np.zeros(13)
    if digit == "thumb":
        _apply(target, THUMB_MOTORS, GRASP_THUMB)
    elif digit in FINGER_MOTORS:
        _apply(target, FINGER_MOTORS[digit], GRASP_FINGER)
    else:
        raise KeyError(f"Unknown digit {digit!r}; expected thumb or one of {FINGER_NAMES}")
    return target


def approach_pose(digit: str, overshoot_rad: float) -> np.ndarray:
    """Staging pose approached from one side, for backlash measurement.

    Positive ``overshoot_rad`` stages from the extension side, negative from the
    flexion side. Always approaching the target from the same direction is what
    makes unidirectional repeatability meaningful.
    """

    target = repeatability_pose(digit)
    driven = THUMB_MOTORS[0] if digit == "thumb" else FINGER_MOTORS[digit][0]
    target[driven] += overshoot_rad
    return target


def impact_hold_pose(digit: str = "index") -> np.ndarray:
    """Mid-range hold for the pendulum test.

    Deliberately away from the extension hard stop: at the stop the joint cannot
    yield, so the test would characterise the stop rather than the compliance.
    """

    target = np.zeros(13)
    motors = FINGER_MOTORS[digit]
    _apply(target, motors, np.array([-0.52, -0.52, 0.0]))
    return target


def check_within_mechanical_limits(
    target_rad: Sequence[float], label: str = "pose"
) -> list:
    """Return a list of joints that exceed the URDF mechanical limits.

    Worth calling before any unattended run. A saved calibration typically
    carries ``joint_lower/upper_limits`` of +-pi -- wide open -- so
    ``MidasHand.set_positions(clip=True)`` will happily command a joint past its
    hard stop. The URDF limits are the real mechanical range.
    """

    from midas_hand_api import fk

    model = fk.hand_model()
    violations = []
    for motor, joint_name in fk.MOTOR_TO_URDF_JOINT.items():
        if motor >= len(target_rad):
            continue
        joint = model.joints[joint_name]
        value = float(target_rad[motor])
        if joint.lower is not None and value < joint.lower - 1e-9:
            violations.append(
                f"{label}: {joint_name} = {value:+.3f} below lower limit {joint.lower:+.3f}"
            )
        if joint.upper is not None and value > joint.upper + 1e-9:
            violations.append(
                f"{label}: {joint_name} = {value:+.3f} above upper limit {joint.upper:+.3f}"
            )
    return violations


def assert_within_mechanical_limits(target_rad: Sequence[float], label: str = "pose") -> None:
    """Raise if a pose would drive a joint into its hard stop."""

    violations = check_within_mechanical_limits(target_rad, label)
    if violations:
        raise ValueError(
            "Pose exceeds the mechanical range:\n  " + "\n  ".join(violations)
        )


def clamp_to_mechanical_limits(target_rad: Sequence[float]) -> tuple:
    """Clamp a pose into the URDF mechanical range.

    A hand-posed joint routinely rests a few thousandths of a radian outside its
    nominal limit -- slack, gravity, and the fact that the URDF range is nominal
    rather than a measured hard stop. Rejecting such a pose is unhelpful when an
    operator has physically set it, so it is clamped instead.

    Returns ``(clamped, adjustments)`` where ``adjustments`` maps motor index to
    how far it moved, so a caller can report anything more than slack.
    """

    import numpy as np

    from midas_hand_api import fk

    model = fk.hand_model()
    out = np.asarray(target_rad, dtype=float).copy()
    moved = {}
    for motor, joint_name in fk.MOTOR_TO_URDF_JOINT.items():
        if motor >= out.size:
            continue
        joint = model.joints[joint_name]
        before = float(out[motor])
        if joint.lower is not None:
            out[motor] = max(out[motor], joint.lower)
        if joint.upper is not None:
            out[motor] = min(out[motor], joint.upper)
        if abs(out[motor] - before) > 1e-9:
            moved[motor] = float(out[motor] - before)
    return out, moved

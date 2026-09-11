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


def strike_geometry(target_rad: Sequence[float], digit: str = "index") -> Dict[str, float]:
    """Where a pendulum strike lands on this pose, from the FK model.

    Everything the impact SOP needs to align the rig and read the result, for
    the pose actually used rather than a coded default:

    * ``free_travel_pip_deg`` / ``free_travel_mcp_deg`` -- rotation left toward
      the extension hard stop. A strike into the stop characterises the stop, not
      the compliance; the SOP wants at least 20 deg.
    * ``pad_normal_deg_from_palm`` and ``pad_normal_toward`` -- where the
      fingertip pad faces. With the coupled DIP the pad turns well away from the
      palm normal, so the hand has to be tilted for a horizontal swing to hit it
      squarely. ``tilt_palm_up_deg`` is that tilt for a palm-up mount: positive
      is nose-down with the fingers toward the striker, negative nose-up with
      the striker coming from the wrist side.
    * ``torque_arm_mcp_mm`` / ``torque_arm_pip_mm`` -- lever arm of a force
      normal to the pad about each joint: breakaway torque -> force at the pad.
    * ``fingertip_mm_per_rad_mcp`` / ``_pip`` -- fingertip displacement per
      radian of joint rotation, for expressing residual joint drift in mm.
    """

    import numpy as np

    from midas_hand_api import fk

    if digit not in FINGER_MOTORS:
        raise KeyError(f"strike_geometry is for a finger, got {digit!r}")
    model = fk.hand_model()
    target = np.asarray(target_rad, dtype=float)
    q = fk.motor_to_urdf_q(target)
    link, offset = fk.FINGERTIP_FRAME[digit]

    def contact_point(qq):
        pose = model.link_pose(link, qq, base=fk.PALM_LINK)
        return pose[:3, 3] + pose[:3, :3] @ offset

    def joint_frame(name):
        joint = model.joints[name]
        child = model.link_pose(joint.child, q, base=fk.PALM_LINK)
        return joint, child[:3, 3], child[:3, :3] @ joint.axis

    contact = contact_point(q)
    _dip, dip_origin, dip_axis = joint_frame(f"{digit}_dip_joint")
    phalanx = contact - dip_origin
    phalanx /= np.linalg.norm(phalanx)
    normal = np.cross(dip_axis, phalanx)
    normal /= np.linalg.norm(normal)
    palm_normal = np.array([0.0, 0.0, -1.0])  # palmar side of the palm frame
    if np.dot(normal, palm_normal) < 0:
        normal = -normal
    pad_angle = float(np.degrees(np.arccos(np.clip(np.dot(normal, palm_normal), -1.0, 1.0))))
    toward = "fingertips" if normal[1] >= 0 else "wrist"
    # Palm-up mount: the palm normal points up, the pad normal sits pad_angle
    # from vertical. Tilting by (90 - pad_angle) brings it horizontal.
    tilt = 90.0 - pad_angle if toward == "fingertips" else -(90.0 - pad_angle)

    out: Dict[str, float] = {
        "pad_normal_deg_from_palm": pad_angle,
        "pad_normal_toward": toward,
        "tilt_palm_up_deg": float(tilt),
        "contact_palm_mm": [float(v * 1000.0) for v in contact],
    }
    force = -normal  # the striker pushes into the pad
    for short, name in (("mcp", f"{digit}_mcp_pitch_joint"), ("pip", f"{digit}_pip_joint")):
        joint, origin, axis = joint_frame(name)
        torque_per_n = float(np.dot(np.cross(contact - origin, force), axis))
        out[f"torque_arm_{short}_mm"] = abs(torque_per_n) * 1000.0
        value = float(q[name])
        upper = joint.upper if joint.upper is not None else float("inf")
        out[f"free_travel_{short}_deg"] = float(np.degrees(upper - value))
    pip_motor, mcp_motor = FINGER_MOTORS[digit][0], FINGER_MOTORS[digit][1]
    for short, motor in (("mcp", mcp_motor), ("pip", pip_motor)):
        nudged = target.copy()
        nudged[motor] += 0.01
        moved = contact_point(fk.motor_to_urdf_q(nudged))
        out[f"fingertip_mm_per_rad_{short}"] = float(np.linalg.norm(moved - contact) / 0.01 * 1000.0)
    out["torque_arm_mm"] = 0.5 * (out["torque_arm_mcp_mm"] + out["torque_arm_pip_mm"])
    out["fingertip_mm_per_rad"] = 0.5 * (out["fingertip_mm_per_rad_mcp"] + out["fingertip_mm_per_rad_pip"])
    return out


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

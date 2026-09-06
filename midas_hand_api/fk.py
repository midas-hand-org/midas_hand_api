"""Forward kinematics for the MIDAS Hand.

Maps the 13 actuator angles onto the URDF kinematic tree and returns fingertip
poses. Used to express joint tracking error at the fingertip.

What this does and does not measure
-----------------------------------
Fingertip positions here are computed from *actuator encoders* through the
*nominal CAD* kinematic model. That makes them a faithful picture of how well
the servos hold a commanded configuration, and of how that changes over time.
It is **not** a measurement of Cartesian accuracy: everything distal to the
actuator output -- linkage backlash, printed-part deflection, fingertip
mounting -- is invisible to it, and the link lengths come from CAD rather than
from measurement. Characterise distal mechanical state separately.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .kinematics import passive_dip_from_pip_motor
from .urdf import UrdfModel

_URDF_FILENAME = "midas_hand_urdf.urdf"

#: Link the hand is mounted by; fingertip positions are reported in this frame.
PALM_LINK = "palm_base"

#: Actuator index (position in the 13-motor array) -> URDF joint name.
#:
#: The thumb naming is the subtle part. ``kinematics.py``'s docstring labels
#: motors 2 and 3 "CMC flex" and "CMC abduct", but ``homing.FINGER_HOMING_TABLE``
#: calls them "Thumb CMC side" and "Thumb CMC roll", and the URDF joint limits
#: settle it: motor 2 is commanded to -0.32 rad in the Kapandji example, which
#: ``thumb_cmc_roll_joint`` (lower limit 0) cannot reach, while motor 3 reaches
#: 2.03 rad, which ``thumb_cmc_side_joint`` (upper limit 0.9) cannot.
MOTOR_TO_URDF_JOINT: Dict[int, str] = {
    0: "thumb_dip_joint",        # "Thumb IP"
    1: "thumb_mcp_joint",        # "Thumb MCP"
    2: "thumb_cmc_side_joint",   # "Thumb CMC side"
    3: "thumb_cmc_roll_joint",   # "Thumb CMC roll"
    4: "index_pip_joint",
    5: "index_mcp_pitch_joint",
    6: "index_mcp_abad_joint",
    7: "middle_pip_joint",
    8: "middle_mcp_pitch_joint",
    9: "middle_mcp_abad_joint",
    10: "ring_pip_joint",
    11: "ring_mcp_pitch_joint",
    12: "ring_mcp_abad_joint",
}

#: Passive DIP joint -> the motor array index of the PIP that drives it.
PASSIVE_DIP_DRIVEN_BY: Dict[str, int] = {
    "index_dip_joint": 4,
    "middle_dip_joint": 7,
    "ring_dip_joint": 10,
}

#: Fingertip contact point per finger, as (link, offset in that link's frame).
#:
#: These are not in the URDF. They are the MJCF default classes
#: ``fingertip_contact`` and ``thumb_dip_contact`` from
#: ``midas_hand_mujoco/assets/midas_description/midas_whole_hand.xml``.
FINGERTIP_FRAME: Dict[str, tuple] = {
    "thumb": ("thumb_dip", np.array([-0.004, 0.023, -0.017])),
    "index": ("index_dip_link", np.array([0.0016, 0.021, -0.0085])),
    "middle": ("middle_dip_link", np.array([0.0016, 0.021, -0.0085])),
    "ring": ("ring_dip_link", np.array([0.0016, 0.021, -0.0085])),
}

FINGERS = ("thumb", "index", "middle", "ring")


@lru_cache(maxsize=1)
def hand_model() -> UrdfModel:
    """Load and cache the packaged MIDAS Hand URDF."""

    resource = resources.files(__package__).joinpath("assets", _URDF_FILENAME)
    with resources.as_file(resource) as path:
        return UrdfModel.from_file(path)


def motor_to_urdf_q(
    motor_pos_rad: Sequence[float],
    motor_ids: Optional[Sequence[int]] = None,
    *,
    include_passive: bool = True,
) -> Dict[str, float]:
    """Convert motor-space angles into a URDF joint configuration.

    Args:
        motor_pos_rad: Calibrated motor angles, as returned by
            :meth:`~midas_hand_api.hand.MidasHand.read_pos`.
        motor_ids: Motor IDs matching ``motor_pos_rad``. Defaults to 0..12.
            Only IDs present here are populated, so a subset config works.
        include_passive: Also derive the coupled DIP joints from their PIP.
    """

    values = np.asarray(motor_pos_rad, dtype=np.float64)
    ids = list(range(len(values))) if motor_ids is None else [int(m) for m in motor_ids]
    if len(ids) != len(values):
        raise ValueError(
            f"motor_ids has {len(ids)} entries but motor_pos_rad has {len(values)}"
        )

    index_of_motor_id = {motor_id: i for i, motor_id in enumerate(ids)}
    q: Dict[str, float] = {}
    for motor_id, joint_name in MOTOR_TO_URDF_JOINT.items():
        i = index_of_motor_id.get(motor_id)
        if i is not None:
            q[joint_name] = float(values[i])

    if include_passive:
        for dip_joint, pip_motor_id in PASSIVE_DIP_DRIVEN_BY.items():
            i = index_of_motor_id.get(pip_motor_id)
            if i is not None:
                q[dip_joint] = float(passive_dip_from_pip_motor(values[i]))
    return q


def fingertip_poses(
    motor_pos_rad: Sequence[float],
    motor_ids: Optional[Sequence[int]] = None,
    *,
    frame: str = PALM_LINK,
    fingers: Sequence[str] = FINGERS,
) -> Dict[str, np.ndarray]:
    """Return each fingertip's 4x4 pose in ``frame``."""

    q = motor_to_urdf_q(motor_pos_rad, motor_ids)
    return _poses_from_q(q, frame, fingers)


def fingertip_positions(
    motor_pos_rad: Sequence[float],
    motor_ids: Optional[Sequence[int]] = None,
    *,
    frame: str = PALM_LINK,
    fingers: Sequence[str] = FINGERS,
) -> Dict[str, np.ndarray]:
    """Return each fingertip position in ``frame``, in metres."""

    return {
        name: pose[:3, 3]
        for name, pose in fingertip_poses(
            motor_pos_rad, motor_ids, frame=frame, fingers=fingers
        ).items()
    }


def fingertip_positions_from_q(
    q: Mapping[str, float],
    *,
    frame: str = PALM_LINK,
    fingers: Sequence[str] = FINGERS,
) -> Dict[str, np.ndarray]:
    """Return fingertip positions for an explicit URDF joint configuration."""

    return {name: pose[:3, 3] for name, pose in _poses_from_q(dict(q), frame, fingers).items()}


def fingertip_error_mm(
    commanded_rad: Sequence[float],
    measured_rad: Sequence[float],
    motor_ids: Optional[Sequence[int]] = None,
    *,
    frame: str = PALM_LINK,
    fingers: Sequence[str] = FINGERS,
) -> Dict[str, float]:
    """Return the fingertip-referred tracking error per finger, in millimetres.

    This is the Euclidean distance between the fingertip position implied by the
    commanded joint angles and the one implied by the measured angles. See the
    module docstring for what that does and does not mean.
    """

    want = fingertip_positions(commanded_rad, motor_ids, frame=frame, fingers=fingers)
    got = fingertip_positions(measured_rad, motor_ids, frame=frame, fingers=fingers)
    return {name: float(np.linalg.norm(want[name] - got[name]) * 1000.0) for name in want}


def _poses_from_q(
    q: Dict[str, float], frame: str, fingers: Sequence[str]
) -> Dict[str, np.ndarray]:
    model = hand_model()
    out: Dict[str, np.ndarray] = {}
    for name in fingers:
        if name not in FINGERTIP_FRAME:
            raise KeyError(f"Unknown finger {name!r}; expected one of {FINGERS}")
        link, offset = FINGERTIP_FRAME[name]
        pose = model.link_pose(link, q, base=frame).copy()
        pose[:3, 3] = pose[:3, 3] + pose[:3, :3] @ offset
        out[name] = pose
    return out

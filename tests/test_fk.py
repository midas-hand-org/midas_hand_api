"""Forward-kinematics tests for the MIDAS Hand.

The golden values below were produced by this implementation and independently
cross-checked against pinocchio's URDF forward kinematics (agreement to 9e-17 m
across all 21 links over 300 random configurations). Pinocchio is not a test
dependency, so the verified numbers are frozen here instead.
"""

import numpy as np
import pytest

from midas_hand_api import fk
from midas_hand_api.config import DEFAULT_MOTOR_IDS, HandConfig
from midas_hand_api.urdf import UrdfModel, axis_angle_to_matrix, rpy_to_matrix

# Fingertip positions in the palm frame, metres.
GOLDEN_ZERO = {
    "thumb": (-0.1208250103872738, 0.11558455792727292, -0.0054590972725347044),
    "index": (-0.03312486479452567, 0.20014189824428158, -0.011074988838359152),
    "middle": (-0.0025248647945256717, 0.20514189824428158, -0.011074988838359152),
    "ring": (0.028075135205474326, 0.20014189824428158, -0.011074988838359152),
}

# motors: 0 = -0.3 (thumb IP), 3 = 1.2 (thumb CMC roll), 4 = -0.514, 5 = -0.953
GOLDEN_POSED = {
    "thumb": (-0.07621358344626353, 0.12841634064561575, -0.07069664708457801),
    "index": (-0.03311193818586951, 0.11726533409522956, -0.08316619430946359),
    "middle": (-0.0025248647945256717, 0.20514189824428158, -0.011074988838359152),
    "ring": (0.028075135205474326, 0.20014189824428158, -0.011074988838359152),
}


def _posed():
    q = np.zeros(13)
    q[0], q[3], q[4], q[5] = -0.3, 1.2, -0.514, -0.953
    return q


# --- parser ---------------------------------------------------------------


def test_rpy_matrix_is_orthonormal_and_right_handed() -> None:
    r = rpy_to_matrix((0.3, -0.7, 1.1))

    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)


def test_axis_angle_rotates_about_a_non_axis_aligned_axis() -> None:
    axis = np.array([-0.532844, 0.0683447, 0.843449])  # the thumb MCP axis
    r = axis_angle_to_matrix(axis, 0.9)

    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)
    # A rotation leaves its own axis fixed.
    assert np.allclose(r @ (axis / np.linalg.norm(axis)), axis / np.linalg.norm(axis))


def test_unsupported_joint_type_raises_rather_than_being_ignored() -> None:
    xml = """<robot name="t">
      <link name="a"/><link name="b"/>
      <joint name="j" type="prismatic">
        <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
      </joint>
    </robot>"""

    with pytest.raises(ValueError, match="unsupported type"):
        UrdfModel.from_string(xml)


def test_packaged_model_topology() -> None:
    model = fk.hand_model()

    assert model.root_link == "root"
    assert len(model.links) == 21
    assert [j.name for j in model.chain_to("index_dip_link")] == [
        "fastened_1_0",
        "index_mcp_abad_joint",
        "index_mcp_pitch_joint",
        "index_pip_joint",
        "index_dip_joint",
    ]


# --- motor mapping --------------------------------------------------------


def test_motor_map_covers_every_actuator_exactly_once() -> None:
    assert sorted(fk.MOTOR_TO_URDF_JOINT) == list(DEFAULT_MOTOR_IDS)
    assert len(set(fk.MOTOR_TO_URDF_JOINT.values())) == 13


def test_mapped_joints_all_exist_and_are_actuated() -> None:
    model = fk.hand_model()

    for name in fk.MOTOR_TO_URDF_JOINT.values():
        assert name in model.joints, name
        assert model.joints[name].is_actuated, name


def test_thumb_cmc_mapping_is_consistent_with_urdf_limits() -> None:
    """Motor 2 is CMC *side* and motor 3 is CMC *roll*.

    ``kinematics.py``'s docstring says otherwise; the limits decide it. The
    Kapandji example commands motor 2 to -0.32 rad and motor 3 to 2.03 rad.
    """
    model = fk.hand_model()

    side = model.joints[fk.MOTOR_TO_URDF_JOINT[2]]
    roll = model.joints[fk.MOTOR_TO_URDF_JOINT[3]]

    assert side.lower <= -0.32, "motor 2 must reach the negative angles it is commanded to"
    assert roll.upper >= 2.03, "motor 3 must reach the large positive angles it is commanded to"
    assert roll.lower == 0.0, "cmc_roll cannot go negative, so motor 2 is not roll"


def test_passive_dip_is_derived_from_its_pip_motor() -> None:
    q = np.zeros(13)
    q[4] = -0.514

    mapped = fk.motor_to_urdf_q(q)

    assert mapped["index_pip_joint"] == pytest.approx(-0.514)
    assert mapped["index_dip_joint"] == pytest.approx(-0.998362, abs=1e-5)
    # Untouched fingers stay at zero.
    assert mapped["middle_dip_joint"] == pytest.approx(0.0)


def test_motor_ids_subset_maps_only_present_motors() -> None:
    mapped = fk.motor_to_urdf_q([0.1, 0.2, 0.3], motor_ids=[4, 5, 6])

    assert mapped["index_pip_joint"] == pytest.approx(0.1)
    assert "middle_pip_joint" not in mapped
    assert "index_dip_joint" in mapped  # driven by motor 4, which is present


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="motor_ids"):
        fk.motor_to_urdf_q([0.0, 0.0], motor_ids=[4, 5, 6])


# --- fingertip FK ---------------------------------------------------------


@pytest.mark.parametrize("finger", list(GOLDEN_ZERO))
def test_zero_pose_matches_golden(finger: str) -> None:
    got = fk.fingertip_positions(np.zeros(13))[finger]

    assert np.allclose(got, GOLDEN_ZERO[finger], atol=1e-12)


@pytest.mark.parametrize("finger", list(GOLDEN_POSED))
def test_posed_matches_golden(finger: str) -> None:
    got = fk.fingertip_positions(_posed())[finger]

    assert np.allclose(got, GOLDEN_POSED[finger], atol=1e-12)


def test_identical_finger_modules_are_geometrically_identical() -> None:
    """Index, middle and ring are the same module, so equal joint angles must
    give tip positions differing only by their palm mounting offset."""
    q = np.zeros(13)
    for pip in (4, 7, 10):
        q[pip] = -0.6
    for mcp in (5, 8, 11):
        q[mcp] = -0.9

    tips = fk.fingertip_positions(q)

    for a, b in (("index", "middle"), ("middle", "ring")):
        delta = tips[a] - tips[b]
        # Differ in the mediolateral axis only.
        assert abs(delta[1]) < 6e-3
        assert abs(delta[2]) < 1e-9


def test_hand_is_human_scale() -> None:
    tips = fk.fingertip_positions(np.zeros(13))

    # Fingertips ~200 mm from the wrist, matching the 205 mm hand length.
    for name in ("index", "middle", "ring"):
        assert 0.19 < tips[name][1] < 0.21


def test_flexion_curls_the_fingertip_toward_the_palm() -> None:
    tips_open = fk.fingertip_positions(np.zeros(13))
    q = np.zeros(13)
    q[4], q[5] = -0.514, -0.953
    tips_closed = fk.fingertip_positions(q)

    assert tips_closed["index"][1] < tips_open["index"][1]  # shorter reach
    assert tips_closed["index"][2] < tips_open["index"][2]  # curled palmward


def test_fingertip_error_is_zero_for_identical_configurations() -> None:
    q = _posed()

    assert all(v == pytest.approx(0.0) for v in fk.fingertip_error_mm(q, q).values())


def test_fingertip_error_scales_with_joint_error() -> None:
    commanded = _posed()
    small = commanded.copy()
    small[4] += 0.007
    large = commanded.copy()
    large[4] += 0.014

    e_small = fk.fingertip_error_mm(commanded, small)["index"]
    e_large = fk.fingertip_error_mm(commanded, large)["index"]

    assert 0.0 < e_small < e_large
    assert e_large == pytest.approx(2 * e_small, rel=0.02)
    # Only the index moved.
    assert fk.fingertip_error_mm(commanded, large)["ring"] == pytest.approx(0.0)


def test_urdf_limits_are_compatible_with_configured_joint_limits() -> None:
    model = fk.hand_model()
    config = HandConfig()

    for motor_id, joint_name in fk.MOTOR_TO_URDF_JOINT.items():
        joint = model.joints[joint_name]
        assert joint.lower is not None and joint.upper is not None
        assert joint.lower < joint.upper
        idx = list(config.motor_ids).index(motor_id)
        assert config.joint_lower_limits_array[idx] <= joint.lower + 1e-9
        assert config.joint_upper_limits_array[idx] >= joint.upper - 1e-9

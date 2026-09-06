from importlib import resources

import numpy as np

from midas_hand_api.fourbar_lookup import FourBarPipDipMapping, PipDipLookup
from midas_hand_api.hand import MidasHand
from midas_hand_api.kinematics import (
    passive_dip_from_pip_motor,
    passive_dip_velocity_from_pip_motor,
    pip_to_dip_jacobian,
    pip_to_dip_position,
    pip_to_dip_velocity,
)


def _packaged_lookup() -> PipDipLookup:
    resource = resources.files("midas_hand_api").joinpath(
        "assets",
        "pip_dip_linkage_lookup.csv",
    )
    with resources.as_file(resource) as path:
        return PipDipLookup.from_csv(path)


def test_packaged_lookup_interpolates_midpoint() -> None:
    lookup = _packaged_lookup()
    index = 123
    q_pip = 0.5 * (lookup.q_pip[index] + lookup.q_pip[index + 1])
    expected_q_dip = 0.5 * (lookup.q_dip[index] + lookup.q_dip[index + 1])

    assert np.isclose(pip_to_dip_position(q_pip), expected_q_dip)


def test_lookup_matches_default_fourbar_geometry() -> None:
    q_pip = np.deg2rad(40.0)
    expected = FourBarPipDipMapping().solve(q_pip)["q_dip"]

    assert np.isclose(pip_to_dip_position(q_pip), expected, atol=1e-10)


def test_position_clamps_to_lookup_range() -> None:
    lookup = _packaged_lookup()

    assert np.isclose(pip_to_dip_position(-0.1), lookup.q_dip[0])
    assert np.isclose(pip_to_dip_position(10.0), lookup.q_dip[-1])


def test_velocity_uses_jacobian_at_current_pip_position() -> None:
    q_pip = np.deg2rad(35.0)
    pip_vel = 0.42

    assert np.isclose(
        pip_to_dip_velocity(pip_vel, pip_rad=q_pip),
        pip_to_dip_jacobian(q_pip) * pip_vel,
    )


def test_velocity_keeps_one_argument_home_position_default() -> None:
    pip_vel = 0.42

    assert np.isclose(
        pip_to_dip_velocity(pip_vel),
        pip_to_dip_jacobian(0.0) * pip_vel,
    )


def test_hand_velocity_expansion_uses_pip_positions_for_passive_joints() -> None:
    hand = MidasHand(autoconnect=False)
    # Motor-space flexion is negative, so sweep into the flexed half-range.
    motor_pos = np.linspace(0.0, -0.6, hand.config.n_motors)
    motor_vel = np.linspace(0.1, 1.3, hand.config.n_motors)

    expanded = hand._expand_velocities(motor_vel, motor_pos)

    for passive_dof, pip_motor in zip(
        hand.config.passive_joint_indices,
        hand.config.pip_motor_indices,
    ):
        assert np.isclose(
            expanded[passive_dof],
            passive_dip_velocity_from_pip_motor(
                motor_vel[pip_motor], pip_motor_rad=motor_pos[pip_motor]
            ),
        )


def test_motor_space_flexion_produces_nonzero_dip() -> None:
    """Regression: motor-space PIP flexion is negative, and feeding it straight
    into the positive-domain lookup clamped every real pose to DIP = 0."""

    for pip_motor_rad in (-0.2, -0.514, -1.0, -1.45):
        dip = passive_dip_from_pip_motor(pip_motor_rad)
        assert dip < -0.4, f"DIP collapsed to {dip} for PIP {pip_motor_rad}"
        # DIP flexes further than PIP through the four-bar (amplifying linkage).
        assert dip < pip_motor_rad


def test_motor_space_dip_matches_negated_lookup() -> None:
    for pip_motor_rad in (-0.05, -0.3, -0.9, -1.4):
        assert np.isclose(
            passive_dip_from_pip_motor(pip_motor_rad),
            pip_to_dip_position(-pip_motor_rad),
        )


def test_hand_position_expansion_flexes_passive_dip() -> None:
    hand = MidasHand(autoconnect=False)
    motor_pos = np.zeros(hand.config.n_motors)
    for pip_motor in hand.config.pip_motor_indices:
        motor_pos[pip_motor] = -0.514

    expanded = hand._expand_positions(motor_pos)

    for passive_dof in hand.config.passive_joint_indices:
        assert np.isclose(expanded[passive_dof], -0.998362, atol=1e-5)


def test_lookup_domain_covers_full_pip_travel() -> None:
    """The PIP travels to -1.45 rad (83.1 deg); the table must not clamp there."""

    lookup = _packaged_lookup()
    assert lookup.q_pip[-1] >= 1.45

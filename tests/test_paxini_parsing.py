"""Force-vector decoding tests for the Paxini tactile driver."""

import numpy as np

from midas_hand_api.tactile.paxini import _parse_force_vectors


SCALE = 0.1


def _bytes(triples) -> bytes:
    out = bytearray()
    for fx, fy, fz in triples:
        out += bytes([fx & 0xFF, fy & 0xFF, fz & 0xFF])
    return bytes(out)


def test_fx_fy_are_signed_and_fz_is_unsigned_by_default() -> None:
    data = _bytes([(0xFF, 0xFF, 0xFF)])

    v = _parse_force_vectors(data, 1, scale_n=SCALE, signed_z=False)

    assert np.isclose(v[0, 0], -0.1)
    assert np.isclose(v[0, 1], -0.1)
    # The protocol's unsigned Fz turns one LSB of negative drift into full scale.
    assert np.isclose(v[0, 2], 25.5)


def test_wrap_guard_folds_full_scale_back_to_small_negative() -> None:
    data = _bytes([(0, 0, 0xFF), (0, 0, 0xFE)])

    v = _parse_force_vectors(
        data, 2, scale_n=SCALE, signed_z=False, fz_wrap_threshold_n=20.0
    )

    assert np.isclose(v[0, 2], -0.1)
    assert np.isclose(v[1, 2], -0.2)


def test_wrap_guard_leaves_genuine_forces_below_threshold_alone() -> None:
    # 150 counts = 15.0 N, a real grasp force, must not be folded.
    data = _bytes([(0, 0, 150)])

    v = _parse_force_vectors(
        data, 1, scale_n=SCALE, signed_z=False, fz_wrap_threshold_n=20.0
    )

    assert np.isclose(v[0, 2], 15.0)


def test_wrap_guard_is_off_by_default() -> None:
    data = _bytes([(0, 0, 0xFF)])

    v = _parse_force_vectors(data, 1, scale_n=SCALE, signed_z=False)

    assert np.isclose(v[0, 2], 25.5)


def test_signed_z_bypasses_the_wrap_guard() -> None:
    data = _bytes([(0, 0, 0xFF)])

    v = _parse_force_vectors(
        data, 1, scale_n=SCALE, signed_z=True, fz_wrap_threshold_n=20.0
    )

    assert np.isclose(v[0, 2], -0.1)

"""Verify the kinematics before any millimetre number is trusted.

Three independent checks, in increasing order of what they need:

``--against-pinocchio``
    Offline. Compares this package's URDF forward kinematics against
    pinocchio's over random configurations. Proves the parser, the rpy
    convention and the Rodrigues rotation. Needs pinocchio, which is not a
    declared dependency.

``--check-signs``
    Needs the hand. Reads the loaded calibration and confirms that commanding
    flexion actually moves the PIP negative. **The coupled-DIP fix assumes
    motor-space flexion is negative**; if a saved config carries
    ``joint_signs = -1`` on a PIP motor that assumption inverts, and every
    FK-derived fingertip position would be wrong.

``--sweep``
    Needs the hand. Sweeps one joint through its range and fits a circle to the
    FK fingertip path. The residual is a self-consistency check and the fitted
    radius should match the CAD link length.

``--poses``
    Needs the hand and a ruler. Commands a few poses and prints the FK-predicted
    fingertip position so it can be compared against a physical measurement.
    This is the only check that validates the motor-to-URDF-joint mapping and
    the fingertip offsets against reality.

Usage::

    python -m experiments.bench.check_fk --against-pinocchio
    python -m experiments.bench.check_fk --check-signs --sweep --poses
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np

from midas_hand_api import fk
from midas_hand_api.kinematics import passive_dip_from_pip_motor

from experiments.common import poses as pose_lib
from experiments.common.hardware import build_rig, bring_up, move_and_settle


def check_against_pinocchio(trials: int = 300) -> bool:
    try:
        import pinocchio as pin
    except ImportError:
        print("SKIP  pinocchio is not installed (pip install pin)")
        return True

    from importlib import resources

    resource = resources.files("midas_hand_api").joinpath("assets", "midas_hand_urdf.urdf")
    with resources.as_file(resource) as path:
        model = pin.buildModelFromUrdf(str(path))
    data = model.createData()
    mine = fk.hand_model()
    names = [model.names[i] for i in range(1, model.njoints)]
    rng = np.random.default_rng(0)

    worst, worst_link = 0.0, None
    for _ in range(trials):
        q = np.zeros(model.nq)
        qmap = {}
        for i, name in enumerate(names):
            angle = float(rng.uniform(-1.4, 1.4))
            q[model.idx_qs[i + 1]] = angle
            qmap[name] = angle
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        for link in mine.links:
            if not model.existFrame(link):
                continue
            ref = data.oMf[model.getFrameId(link)].translation
            err = float(np.linalg.norm(ref - mine.link_pose(link, qmap)[:3, 3]))
            if err > worst:
                worst, worst_link = err, link

    ok = worst < 1e-9
    print(f"{'PASS' if ok else 'FAIL'}  FK vs pinocchio: max disagreement "
          f"{worst:.2e} m over {trials} configs (worst link: {worst_link})")
    return ok


def check_signs(rig) -> bool:
    """Confirm motor-space PIP flexion is negative on this particular hand."""

    config = rig.hand.config
    signs = config.joint_signs_array
    print("\n--- sign convention ---")
    print(f"  calibration port : {config.port}")
    print(f"  joint_signs      : {[int(s) for s in signs]}")

    ok = True
    for finger, motors in pose_lib.FINGER_MOTORS.items():
        pip = motors[0]
        idx = list(config.motor_ids).index(pip)
        if signs[idx] < 0:
            print(f"  WARNING {finger} PIP (motor {pip}) has joint_sign = -1.")
            print("          The coupled-DIP mapping assumes flexion is negative in")
            print("          motor space. Verify empirically before trusting FK.")
            ok = False

    # Empirical check: command flexion and see which way the encoder goes.
    target = pose_lib.open_pose()
    move_and_settle(rig, target, timeout_s=6.0, dwell_s=0.3)
    start = rig.hand.read_pos()
    target = pose_lib.repeatability_pose("index")
    move_and_settle(rig, target, timeout_s=6.0, dwell_s=0.3)
    flexed = rig.hand.read_pos()
    pip_idx = list(config.motor_ids).index(pose_lib.FINGER_MOTORS["index"][0])
    delta = float(flexed[pip_idx] - start[pip_idx])
    print(f"  index PIP moved {delta:+.4f} rad when commanded to flex")
    if delta >= 0:
        print("  FAIL  flexion is NOT negative on this hand; the coupled-DIP")
        print("        mapping and every FK millimetre number would be wrong.")
        ok = False
    else:
        dip = float(passive_dip_from_pip_motor(flexed[pip_idx]))
        print(f"  coupled DIP estimate at that pose: {dip:+.4f} rad "
              f"({np.degrees(dip):+.1f} deg)")
        if abs(dip) < 0.05:
            print("  FAIL  DIP collapsed to ~0, which is the clamping bug.")
            ok = False
        else:
            print("  PASS  flexion is negative and the DIP tracks it")
    rig.hand.set_positions(pose_lib.open_pose())
    return ok


def check_sweep(rig, finger: str = "index", steps: int = 10) -> bool:
    """Sweep the PIP and fit a circle to the FK fingertip path."""

    print(f"\n--- {finger} PIP sweep ({steps} steps) ---")
    motors = pose_lib.FINGER_MOTORS[finger]
    pip = motors[0]
    idx = list(rig.hand.motor_ids).index(pip)
    points = []
    for angle in np.linspace(0.0, -1.2, steps):
        target = pose_lib.open_pose()
        target[idx] = angle
        move_and_settle(rig, target, tolerance_rad=0.02, timeout_s=6.0, dwell_s=0.2)
        measured = rig.hand.read_pos()
        points.append(fk.fingertip_positions(measured)[finger])
    P = np.asarray(points)

    # The tip traces a planar arc; fit a circle in the plane of greatest spread.
    centred = P - P.mean(axis=0)
    _, _, vt = np.linalg.svd(centred)
    plane = centred @ vt[:2].T
    A = np.column_stack([2 * plane, np.ones(len(plane))])
    b = (plane**2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = sol[:2]
    radius = float(np.sqrt(sol[2] + centre @ centre))
    residual = float(np.abs(np.linalg.norm(plane - centre, axis=1) - radius).max())

    print(f"  fitted radius   : {radius * 1000:.1f} mm")
    print(f"  max residual    : {residual * 1000:.3f} mm")
    print(f"  out-of-plane    : {np.abs(centred @ vt[2]).max() * 1000:.3f} mm")
    ok = residual < 1e-3
    print(f"  {'PASS' if ok else 'CHECK'}  expect a smooth arc, residual well under 1 mm")
    print("  Note the path is NOT a circle about the PIP axis: the DIP is coupled")
    print("  through the four-bar, so the tip follows a two-joint curve. Treat the")
    print("  radius as descriptive, and the residual plus the near-zero")
    print("  out-of-plane term as the actual self-consistency evidence. A large")
    print("  out-of-plane component would mean the joint axes are wrong.")
    return ok


def check_poses(rig, finger: str = "index") -> bool:
    """Print FK predictions at a few poses for physical comparison."""

    print(f"\n--- FK predictions for physical measurement ({finger}) ---")
    print("  Measure the fingertip against a fixed reference on the palm mount")
    print("  and compare. Agreement to 1-2 mm validates the motor-to-joint")
    print("  mapping and the fingertip offsets; a large constant offset usually")
    print("  means the fingertip offset, a large pose-dependent one the mapping.\n")
    cases = [("open", pose_lib.open_pose()),
             ("grasp", pose_lib.grasp_pose()),
             ("impact hold", pose_lib.impact_hold_pose(finger))]
    for label, target in cases:
        move_and_settle(rig, target, tolerance_rad=0.03, timeout_s=6.0, dwell_s=0.3)
        measured = rig.hand.read_pos()
        tips = fk.fingertip_positions(measured)
        print(f"  {label:12s} (palm frame, mm)")
        for name, p in tips.items():
            print(f"      {name:7s} x={p[0]*1000:+8.1f}  y={p[1]*1000:+8.1f}  z={p[2]*1000:+8.1f}")
    rig.hand.set_positions(pose_lib.open_pose())
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--against-pinocchio", action="store_true")
    parser.add_argument("--check-signs", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--poses", action="store_true")
    parser.add_argument("--finger", default="index", choices=["index", "middle", "ring"])
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not any([args.against_pinocchio, args.check_signs, args.sweep, args.poses]):
        parser.error("pick at least one check")

    results = []
    if args.against_pinocchio:
        results.append(check_against_pinocchio())

    if args.check_signs or args.sweep or args.poses:
        rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
        try:
            bring_up(rig, enable_torque=True, profile_velocity_rad_s=1.5,
                     profile_acceleration_rad_s2=20.0, recalibrate_tactile=False)
            if args.check_signs:
                results.append(check_signs(rig))
            if args.sweep:
                results.append(check_sweep(rig, args.finger))
            if args.poses:
                results.append(check_poses(rig, args.finger))
        finally:
            rig.close()

    ok = all(results)
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED -- do not trust FK numbers yet'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

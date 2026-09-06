"""Measure sigma_r: the settle-to-settle noise floor, with nothing hitting the hand.

Every "no degradation" claim in the paper is a claim about a number being small.
Small compared to *what* is the question this script answers, and until it is
answered the impact null result is unquantified: you cannot say "cumulative
drift stayed below X" if you never measured what X the protocol can resolve.

The procedure is the sham block ``SOP_impact.md`` section 7 asks for -- ten
settle-to-settle repeats with no strike -- and it is deliberately the *same*
motion the real runs make, minus the disturbance. Move away, come back, wait for
the velocity gate and the dwell, then average a burst of reads. Whatever spread
survives that is the sum of everything the experiment cannot separate from real
damage: encoder quantisation, deadband inside the position loop, linkage
backlash on the approach side, and thermal drift over the block.

Three numbers come out, and the second and third are the ones the paper needs.

* **sigma_r per motor**, in rad, deg and mm at the fingertip.
* **A degeneracy flag.** One encoder count is 2*pi/4096 = 1.534 mrad. If the
  measured spread is at or below about 1.5 counts the sample is quantised into
  two or three distinct values, and a Gaussian F-test on it -- which is what
  ``variance_ratio_bound`` assumes, and what a before/after sigma comparison
  runs on -- is not valid. Report the bound as a resolution limit rather than a
  statistical test, and say so.
* **The detectable cumulative drift over N strikes.** For a linear fit of
  residual against strike index, ``SE(slope) = sigma_r / (sd(x) * sqrt(n-1))``,
  which for n = 30 is ``sigma_r / 47.4``, and the drift resolvable over the
  whole run is about ``2 * SE(slope) * n = 1.27 * sigma_r``. That is the number
  that turns "no accumulation was observed" into "accumulation above 0.07 mm
  would have been observed, and was not".

Only the motors the staging pose actually retreats are measured
settle-to-settle; the rest of the hand holds still through the whole block and
what they report is *hold* noise, which is the smaller quantity. Both are
useful -- the impact protocol does not re-approach between strikes either -- but
they are not the same number, so the table marks which is which and the
manifest records ``staged_motor_ids``.

Run this **before** the impact block and again after, on the same pose: a noise
floor measured on a hand that has already taken thirty strikes is not the floor
the earlier strikes were judged against.

Usage::

    python -m experiments.bench.measure_noise_floor --dry-run --repeats 10
    python -m experiments.bench.measure_noise_floor --pose impact_hold --repeats 10
    python -m experiments.bench.measure_noise_floor --pose repeat_thumb --strikes 30
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from midas_hand_api import fk

from experiments.common import poses
from experiments.common.hardware import build_rig, bring_up, move_and_settle
from experiments.common.metrics import repeatability_stats, variance_ratio_bound
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.telemetry import CsvTableWriter

#: One encoder count on the XM/XC series: 2*pi/4096 rad = 1.534 mrad.
ENCODER_QUANTUM_RAD = 2.0 * np.pi / 4096.0

#: At or below this many counts of spread the sample is near-degenerate: it
#: holds only two or three distinct encoder values, so its "standard deviation"
#: describes a rounding pattern rather than a distribution.
DEGENERATE_COUNTS = 1.5

POSE_CHOICES = ("impact_hold", "grasp", "open", "repeat_index", "repeat_thumb")

COLUMNS = [
    "repeat", "motor_index", "motor_id", "joint", "finger",
    "commanded_rad", "settled_rad", "residual_rad",
    "within_repeat_std_rad", "samples", "staged", "settled", "settle_s",
    "temp_c",
]


def motor_finger(motor_id: int) -> str:
    """Which fingertip a motor moves. Used to pick the FK sensitivity."""

    if motor_id in poses.THUMB_MOTORS:
        return "thumb"
    for finger, motors in poses.FINGER_MOTORS.items():
        if motor_id in motors:
            return finger
    return ""


def build_pose(name: str, digit: str, grasp_depth: float = 1.0) -> Tuple[np.ndarray, str]:
    """Return ``(target, digit_of_interest)`` for a ``--pose`` choice.

    ``grasp_depth`` has to match the depth the endurance run actually uses: a
    floor measured at a different closure is a floor for a different pose, and
    the fingertip sensitivity below changes with it.
    """

    if name == "impact_hold":
        return poses.impact_hold_pose(digit), digit
    if name == "grasp":
        return poses.grasp_pose(grasp_depth), digit
    if name == "open":
        return poses.open_pose(), digit
    if name.startswith("repeat_"):
        target_digit = name.split("_", 1)[1]
        return poses.repeatability_pose(target_digit), target_digit
    raise KeyError(f"Unknown pose {name!r}; expected one of {POSE_CHOICES}")


def staging_pose(target_rad: np.ndarray, digit: str, stage_rad: float) -> np.ndarray:
    """Back off from the target so every repeat approaches it identically.

    Retreat is toward zero, which for a flexed joint is toward extension, so the
    approach is always in the flexion direction and backlash sits on one side of
    the mean instead of straddling it. Approaching from alternating sides would
    fold the backlash width into sigma_r and inflate the floor by more than the
    thing being measured.
    """

    staging = np.asarray(target_rad, dtype=float).copy()
    active = np.flatnonzero(np.abs(staging) > 1e-6)
    if active.size:
        staging[active] -= np.sign(staging[active]) * stage_rad
    else:
        # The open pose is all zeros, so there is nothing to retreat toward.
        # Retreat into flexion on the driven joint instead: several joints have
        # a URDF upper limit of exactly 0, so backing off the other way would
        # stage the approach against a hard stop.
        driven = poses.THUMB_MOTORS[0] if digit == "thumb" else poses.FINGER_MOTORS[digit][0]
        staging[driven] = -abs(stage_rad)
    return staging


def fingertip_sensitivity_mm_per_rad(
    target_rad: np.ndarray, motor_ids: List[int], *, step_rad: float = 1e-4
) -> np.ndarray:
    """Per-motor ``d|fingertip| / dq`` at the measured pose, in mm/rad.

    A central difference on the FK rather than :func:`fk.fingertip_error_mm`,
    for two reasons. ``fingertip_error_mm`` returns one Euclidean distance for a
    whole-hand deviation, so it cannot attribute millimetres to an individual
    motor's sigma; and being a distance it is unsigned and non-linear, so it
    cannot be scaled by a per-motor standard deviation at all. The local
    sensitivity is exactly the linear factor a small sigma needs.

    Expect roughly 72 mm/rad on an index PIP at the impact hold pose rather than
    the 53 mm moment arm quoted in the SOP: the PIP drives the coupled DIP
    through the four-bar, so one radian at the motor moves the tip through two
    joints. Using the bare moment arm would understate the millimetre figures by
    about a third.

    Each probe is clipped to the joint's URDF range and the interval actually
    used is what the difference is divided by, so a joint sitting exactly on a
    limit -- every PIP does at the open pose, whose URDF upper limit is 0 --
    degrades to a one-sided difference on the free side instead of stepping past
    the stop and out of the coupled-DIP lookup range.
    """

    base = np.asarray(target_rad, dtype=float)
    model = fk.hand_model()
    sensitivity = np.zeros(len(motor_ids))
    for i, motor_id in enumerate(motor_ids):
        finger = motor_finger(int(motor_id))
        if not finger:
            continue
        low_q, high_q = float(base[i]) - step_rad, float(base[i]) + step_rad
        joint_name = fk.MOTOR_TO_URDF_JOINT.get(int(motor_id))
        if joint_name is not None:
            joint = model.joints[joint_name]
            if joint.lower is not None:
                low_q = max(low_q, joint.lower)
                high_q = max(high_q, joint.lower)
            if joint.upper is not None:
                low_q = min(low_q, joint.upper)
                high_q = min(high_q, joint.upper)
        interval = high_q - low_q
        if interval <= 0.0:
            continue  # a fixed joint has no fingertip sensitivity
        low, high = base.copy(), base.copy()
        low[i], high[i] = low_q, high_q
        p_low = fk.fingertip_positions(low, motor_ids, fingers=(finger,))[finger]
        p_high = fk.fingertip_positions(high, motor_ids, fingers=(finger,))[finger]
        sensitivity[i] = float(np.linalg.norm(p_high - p_low)) / interval * 1000.0
    return sensitivity


def detectable_drift(sigma_rad: float, n_strikes: int) -> Dict[str, float]:
    """Cumulative drift a linear fit over ``n_strikes`` points could resolve.

    ``SE(slope) = sigma_r / (sd(x) * sqrt(n-1))`` for evenly spaced x, and the
    total drift over the run is the slope times n, taken at two standard errors
    for an approximate 95 % criterion. The divisor is 47.4 at n = 30, which is
    the constant the impact SOP quotes.

    Two approximations are baked into that constant, both small and both in the
    conservative direction, and both belong in the caption. The strike indices
    span ``n-1`` intervals rather than ``n``, so multiplying by ``n`` overstates
    the resolvable drift by 3 % at n = 30; and the two-sided 95 % multiplier for
    a slope on ``n-2`` degrees of freedom is t = 2.05 at n = 30, not 2.
    """

    n = int(n_strikes)
    if n < 3:
        raise ValueError("A slope needs at least three points")
    x = np.arange(n, dtype=float)
    divisor = float(np.std(x, ddof=1) * np.sqrt(n - 1))
    se_slope = float(sigma_rad) / divisor
    return {
        "n": n,
        "divisor": divisor,
        "se_slope_rad_per_strike": se_slope,
        "drift_rad": 2.0 * se_slope * n,
    }


def clamped_dip_fingers(
    mean_pose: np.ndarray, motor_ids: List[int]
) -> List[str]:
    """Fingers whose measured PIP sits above the coupled-DIP lookup range.

    Flexion is negative, the lookup table ends at exactly 0, and a motor
    commanded to 0 reads a count or two either side of it. Whenever a read lands
    positive the library clamps the derived DIP and logs a warning, which costs
    that finger a little travel and makes its FK millimetre figure a slight
    underestimate. Derived from the data rather than from the command, because
    it is the *measured* value that trips the clamp.
    """

    index_of = {motor_id: i for i, motor_id in enumerate(motor_ids)}
    out = []
    for dip_joint, pip_motor in fk.PASSIVE_DIP_DRIVEN_BY.items():
        i = index_of.get(pip_motor)
        if i is not None and float(mean_pose[i]) > 0.0:
            out.append(dip_joint.split("_", 1)[0])
    return out


def summarise(
    settled_means: List[np.ndarray],
    within_stds: List[np.ndarray],
    *,
    motor_ids: List[int],
    target: np.ndarray,
    staged: np.ndarray,
    sensitivity: np.ndarray,
    digit: str,
    strikes: int,
    settle_samples: int,
) -> Dict[str, object]:
    """Reduce the block to the reported statistics, printing as it goes.

    Separate from :func:`main` so that a run cut short by a bus failure still
    gets its numbers: the caller invokes this from a ``finally``, on whatever
    repeats completed.
    """

    completed = len(settled_means)
    means = np.asarray(settled_means)
    within = np.asarray(within_stds)
    per_motor = []
    for i, motor_id in enumerate(motor_ids):
        stats = repeatability_stats(means[:, i])
        sigma = float(stats["std"])
        per_motor.append({
            "motor_id": motor_id,
            "joint": fk.MOTOR_TO_URDF_JOINT.get(motor_id, ""),
            "finger": motor_finger(motor_id),
            "staged": bool(staged[i]),
            "commanded_rad": round(float(target[i]), 6),
            "mean_rad": round(float(stats["mean"]), 8),
            "sigma_rad": sigma,
            "sigma_deg": float(np.degrees(sigma)),
            "sigma_mm": sigma * float(sensitivity[i]),
            "sigma_counts": sigma / ENCODER_QUANTUM_RAD,
            "range_rad": float(stats["range"]),
            "within_repeat_sigma_rad": float(np.mean(within[:, i])),
            "sensitivity_mm_per_rad": float(sensitivity[i]),
            "near_degenerate": bool(sigma / ENCODER_QUANTUM_RAD <= DEGENERATE_COUNTS),
        })
        for key in ("std_ci95_low", "std_ci95_high"):
            if key in stats:
                per_motor[-1][key + "_rad"] = float(stats[key])

    # Fingertip spread taken through the FK as well as through the per-motor
    # sensitivity. This one is the honest Cartesian figure: it carries the
    # cross-coupling between the three motors of a finger and the coupled
    # DIP, which the per-motor product cannot. RMS of the distance from the
    # mean pose is the 3-D analogue of a standard deviation.
    mean_pose = means.mean(axis=0)
    per_finger = {}
    for finger in ("thumb", "index", "middle", "ring"):
        distances = [
            fk.fingertip_error_mm(mean_pose, row, motor_ids, fingers=(finger,))[finger]
            for row in means
        ]
        per_finger[finger] = float(np.sqrt(np.mean(np.square(distances))))

    sigmas = np.array([m["sigma_rad"] for m in per_motor])
    worst = int(np.argmax(sigmas))
    sigma_worst = float(sigmas[worst])
    digit_motors = (
        list(poses.THUMB_MOTORS) if digit == "thumb" else list(poses.FINGER_MOTORS[digit])
    )

    drift = {}
    for i, motor_id in enumerate(motor_ids):
        if motor_id not in digit_motors and i != worst:
            continue
        d = detectable_drift(per_motor[i]["sigma_rad"], strikes)
        d["motor_id"] = motor_id
        d["staged"] = bool(staged[i])
        d["drift_deg"] = float(np.degrees(d["drift_rad"]))
        d["drift_mm"] = d["drift_rad"] * float(sensitivity[i])
        drift[str(motor_id)] = d

    results: Dict[str, object] = {
        "repeats": completed,
        "encoder_quantum_rad": ENCODER_QUANTUM_RAD,
        "settle_samples": int(settle_samples),
        "staged_motor_ids": [
            motor_ids[i] for i in range(len(motor_ids)) if bool(staged[i])
        ],
        "per_motor": per_motor,
        "fingertip_sigma_mm": per_finger,
        "worst_motor_id": motor_ids[worst],
        "worst_sigma_rad": sigma_worst,
        "worst_motor_staged": bool(staged[worst]),
        "detectable_drift": drift,
        "variance_ratio_bound": variance_ratio_bound(completed, completed),
        "near_degenerate_motors": [
            m["motor_id"] for m in per_motor if m["near_degenerate"]
        ],
    }

    # -- per-motor table ----------------------------------------------------
    header = (f"{'motor':>5} {'joint':>22} {'':>4} {'sigma rad':>11} {'mrad':>8} "
              f"{'counts':>7} {'deg':>9} {'mm':>8} {'read mrad':>10}")
    print(f"\n--- settle-to-settle spread over {completed} repeats ---")
    print(header)
    print("-" * len(header))
    for m in per_motor:
        flag = "  <-- at the quantisation floor" if m["near_degenerate"] else ""
        read = (f"{m['within_repeat_sigma_rad'] * 1000:>10.4f}"
                if settle_samples > 1 else f"{'n/a':>10}")
        print(f"{m['motor_id']:>5} {m['joint'][:22]:>22} "
              f"{'move' if m['staged'] else 'HELD':>4} "
              f"{m['sigma_rad']:>11.3e} {m['sigma_rad'] * 1000:>8.4f} "
              f"{m['sigma_counts']:>7.2f} {m['sigma_deg']:>9.5f} "
              f"{m['sigma_mm']:>8.4f} {read}{flag}")
    print("\n  'move' = the staging pose retreated this motor, so its spread is")
    print("  settle-to-settle. 'HELD' = the motor never moved during the block,")
    print("  so its spread is hold noise only and is the smaller quantity. Quote")
    print("  a HELD row as a floor only for a measurement that also holds still.")
    if settle_samples == 1:
        print("  read mrad is n/a: a single read per pose has no within-pose spread.")
    print(f"\n  encoder quantum        = {ENCODER_QUANTUM_RAD:.3e} rad "
          f"({ENCODER_QUANTUM_RAD * 1000:.3f} mrad, 1 count of 4096)")
    print(f"  worst motor            = {motor_ids[worst]} "
          f"({fk.MOTOR_TO_URDF_JOINT.get(motor_ids[worst], '?')}, "
          f"{'staged' if staged[worst] else 'held'}), "
          f"sigma = {sigma_worst * 1000:.4f} mrad")
    print("  fingertip sigma (FK, RMS distance from the mean pose):")
    for finger, value in per_finger.items():
        print(f"      {finger:7s} {value:8.4f} mm")
    clamped = clamped_dip_fingers(mean_pose, motor_ids)
    if clamped:
        print(f"  ({', '.join(clamped)} read a PIP above the coupled-DIP lookup")
        print("   range, so the clamp warning above is expected and those mm")
        print("   figures are a slight underestimate. The per-motor mm column,")
        print("   whose probes are clipped to the URDF range, is unaffected.)")

    # -- degeneracy ---------------------------------------------------------
    degenerate = results["near_degenerate_motors"]
    if degenerate:
        print(f"\n  NEAR-DEGENERATE: motors {degenerate} have a spread at or below "
              f"{DEGENERATE_COUNTS} encoder counts.")
        print("  At that spread the sample resolves into only a handful of distinct")
        print("  encoder values, so the chi-square and F distributions a before/after")
        print("  sigma comparison relies on -- which assume a continuous Gaussian --")
        print("  do not describe it. Quote the floor as a resolution limit rather")
        print("  than as a measured standard deviation:")
        print(f"  'below {DEGENERATE_COUNTS * ENCODER_QUANTUM_RAD * 1000:.2f} mrad, "
              "the encoder resolution limit of this measurement'.")
    if sigma_worst / ENCODER_QUANTUM_RAD < 0.01:
        print("\n  Every repeat returned effectively identical positions on every motor.")
        print("  On the simulator that is expected. On hardware it is not: it")
        print("  means the reads are stale (a cached reply, or torque disabled")
        print("  and the arm not actually moving). Check comm_stats before")
        print("  believing a zero.")
    else:
        bound = results["variance_ratio_bound"]
        if np.isnan(bound):
            print("\n  scipy is not installed, so no F-test bound was computed. Install")
            print("  it, or quote the floor without a sigma-comparison claim.")
        else:
            print(f"\n  With n = {completed} per condition an F-test could resolve a "
                  f"change in sigma of {100 * (bound - 1):.0f}% or more,")
            print(f"  and only if the sample is not degenerate. n = {completed} is a")
            print("  floor measurement, not a comparison; use the repeatability run")
            print("  for that.")

    # -- drift bound --------------------------------------------------------
    divisor = detectable_drift(0.0, strikes)["divisor"]
    print(f"\n--- detectable cumulative drift over {strikes} strikes ---")
    print(f"  SE(slope) = sigma_r / {divisor:.1f}, detectable total drift = "
          f"2 * SE(slope) * n = {2.0 * strikes / divisor:.2f} * sigma_r")
    sub = (f"{'motor':>5} {'':>4} {'sigma mrad':>11} {'drift rad':>11} "
           f"{'drift deg':>10} {'drift mm':>9}")
    print(sub)
    print("-" * len(sub))
    for motor_id, d in drift.items():
        i = motor_ids.index(int(motor_id))
        print(f"{motor_id:>5} {'move' if d['staged'] else 'HELD':>4} "
              f"{per_motor[i]['sigma_rad'] * 1000:>11.4f} "
              f"{d['drift_rad']:>11.3e} {d['drift_deg']:>10.5f} {d['drift_mm']:>9.4f}")
    print("\n  Fill the SOP section 7 table with these rather than the assumed")
    print("  values, then phrase the impact null as: 'the experiment resolves a")
    print("  cumulative drift of <drift mm>; the measured drift was below it'.")
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pose", default="impact_hold", choices=POSE_CHOICES)
    parser.add_argument("--digit", default="index",
                        choices=["thumb", "index", "middle", "ring"],
                        help="Digit for the impact_hold pose, and the digit whose "
                             "drift bound is reported. Ignored by repeat_*.")
    parser.add_argument("--grasp-depth", type=float, default=1.0,
                        help="Closure scale for --pose grasp. Match the depth the "
                             "endurance run uses, or the floor is for another pose.")
    parser.add_argument("--repeats", type=int, default=10,
                        help="Sham settle-to-settle repeats. SOP section 7 asks for 10.")
    parser.add_argument("--settle-samples", type=int, default=20,
                        help="Reads averaged at each settled pose. Averaging M reads "
                             "divides the per-read noise by sqrt(M) so the block "
                             "measures settling, not the read.")
    parser.add_argument("--sample-interval-s", type=float, default=0.02)
    parser.add_argument("--strikes", type=int, default=30,
                        help="Run length the drift bound is computed for.")
    parser.add_argument("--stage-rad", type=float, default=0.15,
                        help="How far to retreat between repeats, toward extension.")
    parser.add_argument("--tolerance-rad", type=float, default=0.01)
    parser.add_argument("--velocity-threshold", type=float, default=0.05)
    parser.add_argument("--dwell-s", type=float, default=0.60)
    parser.add_argument("--timeout-s", type=float, default=6.0)
    parser.add_argument("--phase", default="pre_impact",
                        help="Free-text label, e.g. pre_impact or post_impact.")
    parser.add_argument("--operator", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.repeats < 2:
        parser.error("--repeats must be at least 2; a spread needs two samples")
    if args.settle_samples < 1:
        parser.error("--settle-samples must be at least 1")
    if args.strikes < 3:
        parser.error("--strikes must be at least 3; a slope needs three points")
    # A non-positive retreat is not a smaller experiment, it is a different one:
    # zero never leaves the target so nothing is measured, and negative stages
    # the approach from the flexion side, which is the direction the whole
    # unidirectional argument exists to avoid.
    if args.stage_rad <= 0.0:
        parser.error("--stage-rad must be positive; 0 never leaves the target and "
                     "a negative value reverses the approach direction")
    if args.sample_interval_s < 0.0:
        parser.error("--sample-interval-s must not be negative")
    if args.tolerance_rad <= 0.0:
        parser.error("--tolerance-rad must be positive")
    if args.velocity_threshold <= 0.0:
        parser.error("--velocity-threshold must be positive")
    if args.dwell_s < 0.0:
        parser.error("--dwell-s must not be negative")
    if args.timeout_s <= 0.0:
        parser.error("--timeout-s must be positive")

    target, digit = build_pose(args.pose, args.digit, args.grasp_depth)
    staging = staging_pose(target, digit, args.stage_rad)
    poses.assert_within_mechanical_limits(target, f"{args.pose} target")
    poses.assert_within_mechanical_limits(
        staging, f"{args.pose} staging (lower --stage-rad)"
    )
    # Which motors this block actually exercises. Everything else holds still,
    # and a held motor's spread is not a settle-to-settle spread.
    staged = np.abs(staging - target) > 1e-9

    rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
    ctx: Optional[RunContext] = None
    writer: Optional[CsvTableWriter] = None
    health: Dict[str, object] = {}
    motor_ids: List[int] = []
    sensitivity = np.zeros(len(target))
    settled_means: List[np.ndarray] = []
    within_stds: List[np.ndarray] = []
    completed = 0
    temp_failures = 0
    status = "completed"
    try:
        hand = rig.hand
        motor_ids = [int(m) for m in hand.motor_ids]
        # poses.py indexes its arrays by motor id, and so does everything below
        # that writes target[i] against motor_ids[i]. On a hand configured with
        # a subset -- or the same ids in another order -- that pairing silently
        # attributes one joint's spread to another, which is worse than a crash.
        if motor_ids != list(range(len(target))):
            raise ValueError(
                f"This runner assumes motor ids 0..{len(target) - 1} in order, "
                f"matching the pose arrays in experiments/common/poses.py; the "
                f"configured hand reports {motor_ids}"
            )
        # The run directory comes first so that a bring-up that fails on the
        # bench still leaves a manifest saying what failed and when.
        ctx = RunContext("noise_floor", tag=f"{args.phase}_{args.pose}",
                         **({"root": Path(args.out_dir)} if args.out_dir else {}))
        health = bring_up(rig, enable_torque=True, profile_velocity_rad_s=1.5,
                          profile_acceleration_rad_s2=20.0, recalibrate_tactile=False)
        sensitivity = fingertip_sensitivity_mm_per_rad(target, motor_ids)
        writer = CsvTableWriter(ctx.run_dir / "noise_floor.csv", COLUMNS).open()
        ctx.install_signal_handlers()

        print(f"\n=== Noise floor: {args.pose} ({digit}), phase {args.phase} ===")
        print(f"  {args.repeats} sham repeats, mean of {args.settle_samples} reads "
              "at each settled pose")
        print(f"  staged motors: {[motor_ids[i] for i in np.flatnonzero(staged)]} "
              "-- the rest hold still and report hold noise only")
        print("  Nothing may touch the hand while this runs: a hand resting against")
        print("  the bench, a cable pulling on the palm, or the operator steadying")
        print("  the mount all show up here as sigma_r and then get subtracted from")
        print("  the impact result as if they were instrument noise.")
        if args.pose == "open":
            print("  NOTE the open pose sits several joints on their URDF upper limit of")
            print("  0 rad, so this floor includes the hard stop rather than free travel.")
        if rig.simulated:
            print("  DRY RUN: the simulator has neither encoder quantisation nor read")
            print("  noise, so sigma is ~0 by construction. This rehearses the motion")
            print("  and the arithmetic, not the hardware.")
        print()

        for repeat in range(1, args.repeats + 1):
            move_and_settle(rig, staging, tolerance_rad=args.tolerance_rad,
                            velocity_threshold_rad_s=args.velocity_threshold,
                            timeout_s=args.timeout_s, dwell_s=args.dwell_s)
            settled, seconds = move_and_settle(
                rig, target, tolerance_rad=args.tolerance_rad,
                velocity_threshold_rad_s=args.velocity_threshold,
                timeout_s=args.timeout_s, dwell_s=args.dwell_s,
            )
            burst = []
            for _ in range(args.settle_samples):
                burst.append(hand.read_pos())
                rig.clock.sleep(args.sample_interval_s)
            block = np.asarray(burst, dtype=float)
            mean = block.mean(axis=0)
            # ddof=1 needs two samples; a single read has no spread, which is 0
            # information rather than an undefined quantity.
            within = (
                block.std(axis=0, ddof=1) if block.shape[0] > 1 else np.zeros_like(mean)
            )
            try:
                # A slow 1 Hz register is a diagnostic, not the measurement:
                # losing it must not cost the block.
                temps = np.atleast_1d(
                    np.asarray(hand.read_temperature(), dtype=float)
                )
            except Exception as exc:
                if temp_failures == 0:
                    print(f"  (temperature read failed, logging NaN: {exc})")
                temp_failures += 1
                temps = np.full(len(motor_ids), float("nan"))

            for i, motor_id in enumerate(motor_ids):
                writer.write({
                    "repeat": repeat,
                    "motor_index": i,
                    "motor_id": motor_id,
                    "joint": fk.MOTOR_TO_URDF_JOINT.get(motor_id, ""),
                    "finger": motor_finger(motor_id),
                    "commanded_rad": round(float(target[i]), 6),
                    "settled_rad": round(float(mean[i]), 8),
                    "residual_rad": round(float(mean[i] - target[i]), 8),
                    "within_repeat_std_rad": round(float(within[i]), 8),
                    "samples": int(block.shape[0]),
                    "staged": int(staged[i]),
                    "settled": int(settled),
                    "settle_s": round(float(seconds), 3),
                    "temp_c": float(temps[i]) if i < temps.size else float("nan"),
                })
            settled_means.append(mean)
            within_stds.append(within)
            completed += 1
            print(f"  repeat {repeat:3d}/{args.repeats}  settled={int(settled)}  "
                  f"{seconds:5.2f} s  max|residual| = "
                  f"{np.max(np.abs(mean - target)) * 1000:7.3f} mrad")
            if ctx.stop_requested:
                print("  stop requested; ending the block early")
                status = "stopped_by_signal"
                break
    except KeyboardInterrupt:
        status = "interrupted"
        print("\ninterrupted")
    except Exception as exc:
        # Report loudly and keep going into teardown. The alternative -- letting
        # it propagate -- leaves torque enabled on a real hand and throws away
        # the manifest for the repeats that did complete.
        status = f"failed: {type(exc).__name__}: {exc}"
        print(f"\nRUN FAILED: {status}", file=sys.stderr)
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.close()
        results: Dict[str, object] = {}
        if completed >= 2:
            try:
                results = summarise(
                    settled_means, within_stds, motor_ids=motor_ids,
                    target=target, staged=staged, sensitivity=sensitivity,
                    digit=digit, strikes=args.strikes,
                    settle_samples=args.settle_samples,
                )
            except Exception as exc:
                if status == "completed":
                    status = f"failed: summary raised {type(exc).__name__}: {exc}"
                print("\nSUMMARY FAILED; the CSV is still on disk", file=sys.stderr)
                traceback.print_exc()
        else:
            print(f"\nOnly {completed} repeat(s) completed; no spread to report.")

        try:
            if ctx is not None:
                comm = rig.hand.comm_stats()
                ctx.write_manifest({
                    "status": status,
                    "temperature_read_failures": temp_failures,
                    "phase": args.phase, "pose": args.pose, "digit": digit,
                    "operator": args.operator, "simulated": rig.simulated,
                    "settings": vars(args),
                    "target_rad": [round(float(v), 6) for v in target],
                    "staging_rad": [round(float(v), 6) for v in staging],
                    "staged": [bool(v) for v in staged],
                    "sensitivity_mm_per_rad": [round(float(v), 3) for v in sensitivity],
                    "config": config_snapshot(rig.hand.config),
                    "health": health,
                    "comm": {
                        "reads": int(comm.reads), "read_failures": int(comm.read_failures),
                        "stale_returns": int(comm.stale_returns), "writes": int(comm.writes),
                    },
                    "results": results,
                })
                ctx.close()
                print(f"\nWrote {ctx.run_dir / 'run.yaml'}")
                if writer is not None:
                    print(f"      {ctx.run_dir / 'noise_floor.csv'}")
        finally:
            rig.close()

    print(f"\nstatus: {status}")
    return 0 if status in ("completed", "stopped_by_signal", "interrupted") else 1


if __name__ == "__main__":
    sys.exit(main())

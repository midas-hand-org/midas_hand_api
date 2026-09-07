"""Dial-indicator repeatability and backlash, one digit at a time.

Operator-guided: the script drives the pose and prompts for each dial reading,
recording the encoder state alongside so the mechanical and encoder views can be
compared afterwards.

Three things about the protocol matter more than the code:

* **Approach from one side.** Every unidirectional trial stages through an
  overshoot pose on the flexion side, so backlash is not folded into the spread.
  The bidirectional block then measures that backlash deliberately, as the
  difference of two means within one session -- which cancels the fixture zero
  exactly and is roughly three times more sensitive than the SD comparison.
* **Report the spread, not the mean.** The indicator is re-fixtured between time
  points, so the absolute mean shifts arbitrarily. Only the standard deviation
  (and differences taken within a session) are comparable across time points.
* **Calibrate the scale in situ.** The mm-per-radian sensitivity depends on
  where the indicator sits. The scale block regresses dial reading against
  encoder angle so every session's spread can be normalised before comparison.

Usage::

    python -m experiments.repeatability --phase baseline --digit index
    python -m experiments.repeatability --phase post_endurance --digit thumb --trials 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from midas_hand_api.actuators import control_table as ct

from experiments.common import poses
from experiments.common.hardware import build_rig, bring_up, move_and_settle
from experiments.common.metrics import repeatability_stats, variance_ratio_bound
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.telemetry import CsvTableWriter, wide_columns, wide_row

PHASES = ("baseline", "post_endurance", "post_impact")


def columns(n_motors: int) -> List[str]:
    cols = [
        "phase", "digit", "block", "trial", "approach",
        "dial_mm", "commanded_rad", "measured_rad", "settled", "temp_max_c",
    ]
    return cols + wide_columns("pos_rad", n_motors)


def prompt_float(message: str, *, auto: Optional[float] = None) -> Optional[float]:
    """Read a dial value, or return ``auto`` in unattended/dry-run mode."""

    if auto is not None:
        return auto
    while True:
        raw = input(message).strip().lower()
        if raw in ("q", "quit", "abort"):
            return None
        if raw in ("s", "skip"):
            return float("nan")
        try:
            return float(raw)
        except ValueError:
            print("  Enter a number, 's' to skip this trial, or 'q' to stop.")


def run_block(
    rig, ctx, writer, args, *, block: str, approach: str, trials: int, sim_rng
) -> List[float]:
    """Run one block of approach-and-read trials, returning the dial values."""

    digit = args.digit
    target = poses.repeatability_pose(digit)
    overshoot = -args.overshoot_rad if approach == "flexion" else args.overshoot_rad
    staging = poses.approach_pose(digit, overshoot)
    driven = (
        poses.THUMB_MOTORS[0] if digit == "thumb" else poses.FINGER_MOTORS[digit][0]
    )
    idx = rig.hand.motor_ids.index(driven)

    values: List[float] = []
    for trial in range(trials):
        move_and_settle(rig, poses.open_pose(), timeout_s=args.timeout_s)
        move_and_settle(rig, staging, timeout_s=args.timeout_s)
        settled, _ = move_and_settle(
            rig, target, tolerance_rad=args.tolerance_rad,
            velocity_threshold_rad_s=args.velocity_threshold,
            timeout_s=args.timeout_s, dwell_s=args.dwell_s,
        )
        pos = rig.hand.read_pos()
        temps = rig.hand.read_temperature()

        auto = None
        if args.dry_run:
            # A plausible instrument: true motion plus reading noise.
            auto = float(
                args.sim_scale_mm_per_rad * (pos[idx] - target[idx])
                + args.sim_offset_mm
                + sim_rng.normal(0.0, args.sim_noise_mm)
                + (args.sim_backlash_mm if approach == "extension" else 0.0)
            )
        dial = prompt_float(
            f"  [{block} {approach:9s}] trial {trial + 1:3d}/{trials}  dial (mm) > ",
            auto=auto,
        )
        if dial is None:
            ctx.event("OPERATOR_ABORT", block=block, trial=trial)
            break
        row = {
            "phase": args.phase, "digit": digit, "block": block, "trial": trial,
            "approach": approach, "dial_mm": dial,
            "commanded_rad": round(float(target[idx]), 6),
            "measured_rad": round(float(pos[idx]), 6),
            "settled": int(settled), "temp_max_c": float(np.max(temps)),
        }
        row.update(wide_row("pos_rad", np.round(pos, 6)))
        writer.write(row)
        if not np.isnan(dial):
            values.append(dial)
    return values


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--digit", default="index",
                        choices=["thumb", "index", "middle", "ring"])
    parser.add_argument("--trials", type=int, default=100,
                        help="Unidirectional trials. n=100 resolves a change in sigma "
                             "of about 22%%; pooled across the three identical fingers "
                             "that becomes about 12%%.")
    parser.add_argument("--backlash-trials", type=int, default=0,
                        help="Trials per direction for the backlash block. Off by "
                             "default: it measures linkage play, which is a different "
                             "claim from repeatability, and the trials are better spent "
                             "on more unidirectional ones.")
    parser.add_argument("--scale-points", type=int, default=3,
                        help="Points in the in-situ scale sweep. 0 disables. Keep it: "
                             "the R2 is what catches a sticking indicator, which would "
                             "otherwise report an artificially small spread as excellent "
                             "repeatability.")
    parser.add_argument("--scale-span-rad", type=float, default=0.15)
    parser.add_argument("--overshoot-rad", type=float, default=0.10)
    parser.add_argument("--tolerance-rad", type=float, default=0.01)
    parser.add_argument("--velocity-threshold", type=float, default=0.05)
    parser.add_argument("--dwell-s", type=float, default=0.60)
    parser.add_argument("--timeout-s", type=float, default=6.0)
    parser.add_argument("--operating-mode", type=int,
                        default=ct.OPERATING_MODE_POSITION,
                        help="Dynamixel operating mode. Defaults to 3 (pure position) "
                             "rather than the hand's usual 5 (current-based position): "
                             "this is a free-space metrology measurement, and mode 5's "
                             "current cap can leave the servo short of target by a "
                             "variable amount that would land in the reported spread.")
    parser.add_argument("--operator", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sim-scale-mm-per-rad", type=float, default=53.0)
    parser.add_argument("--sim-offset-mm", type=float, default=0.207)
    parser.add_argument("--sim-noise-mm", type=float, default=0.016)
    parser.add_argument("--sim-backlash-mm", type=float, default=0.04)
    parser.add_argument("--sim-seed", type=int, default=0)
    args = parser.parse_args(argv)

    results: dict = {}
    writer = None
    status = "failed"
    rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port,
                    config_path=args.config, operating_mode=args.operating_mode)
    # bring_up() enables torque, so every path out of here must disable it.
    try:
        ctx = RunContext("repeatability", tag=f"{args.phase}_{args.digit}",
                         **({"root": Path(args.out_dir)} if args.out_dir else {}))
        bring_up(rig, enable_torque=True, profile_velocity_rad_s=1.5,
                 profile_acceleration_rad_s2=20.0, recalibrate_tactile=False)
        sim_rng = np.random.default_rng(args.sim_seed)
        writer = CsvTableWriter(ctx.run_dir / "trials.csv", columns(rig.n_motors)).open()

        # Written before any trial. Across 100 manual readings an operator will
        # sooner or later Ctrl-C, and without an identity manifest campaign.py
        # cannot tell what phase or digit the surviving trials.csv belongs to.
        ctx.write_manifest({
            "phase": args.phase, "digit": args.digit, "operator": args.operator,
            "simulated": rig.simulated, "settings": vars(args),
            "config": config_snapshot(rig.hand.config),
            "status": "started",
        })

        mode_names = {0: "current", 1: "velocity", 3: "position",
                      4: "extended position", 5: "current-based position",
                      16: "PWM"}
        pure_position = args.operating_mode == ct.OPERATING_MODE_POSITION
        print(f"\n=== Repeatability: {args.digit}, {args.phase} ===")
        print(
            f"control mode: {args.operating_mode} "
            f"({mode_names.get(args.operating_mode, 'unknown')})"
            + ("  <- full torque, no current cap" if pure_position
               else "  <- WARNING: a current cap adds spread that is not the mechanism")
        )
        print("Mount the indicator on the rigid tab, not on the tactile pad: the")
        print("elastomer creeps under load and the creep reads as degradation.")
        print("In position mode a constant measuring force is a constant offset and")
        print("cancels in a spread, so a plunger indicator is acceptable here.\n")

        driven = (
            poses.THUMB_MOTORS[0] if args.digit == "thumb" else poses.FINGER_MOTORS[args.digit][0]
        )
        idx = rig.hand.motor_ids.index(driven)

        # --- scale calibration ------------------------------------------------
        if args.scale_points >= 3:
            print(f"[scale] {args.scale_points}-point sweep for mm/rad sensitivity")
            base = poses.repeatability_pose(args.digit)
            angles, readings = [], []
            for offset in np.linspace(-args.scale_span_rad, args.scale_span_rad, args.scale_points):
                target = base.copy()
                target[idx] = base[idx] + offset
                move_and_settle(rig, target, tolerance_rad=args.tolerance_rad,
                                velocity_threshold_rad_s=args.velocity_threshold,
                                timeout_s=args.timeout_s, dwell_s=args.dwell_s)
                pos = rig.hand.read_pos()
                auto = (
                    float(args.sim_scale_mm_per_rad * (pos[idx] - base[idx])
                          + args.sim_offset_mm + sim_rng.normal(0.0, args.sim_noise_mm))
                    if args.dry_run else None
                )
                dial = prompt_float(f"  [scale] offset {offset:+.3f} rad  dial (mm) > ", auto=auto)
                if dial is None:
                    break
                angles.append(float(pos[idx]))
                readings.append(dial)
            if len(angles) >= 3:
                slope, intercept = np.polyfit(angles, readings, 1)
                residuals = np.asarray(readings) - (slope * np.asarray(angles) + intercept)
                ss_res = float(np.sum(residuals**2))
                ss_tot = float(np.sum((np.asarray(readings) - np.mean(readings)) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                results["scale_mm_per_rad"] = float(slope)
                results["scale_r2"] = r2
                print(f"  scale = {slope:.2f} mm/rad, R^2 = {r2:.5f}"
                      + ("" if r2 > 0.999 else "   <-- LOW: check the fixture"))

        # --- unidirectional repeatability -------------------------------------
        print(f"\n[repeat] {args.trials} trials, always approached from flexion")
        values = run_block(rig, ctx, writer, args, block="repeat",
                           approach="flexion", trials=args.trials, sim_rng=sim_rng)
        if len(values) >= 2:
            stats = repeatability_stats(values)
            results["repeatability"] = stats
            scale = results.get("scale_mm_per_rad")
            print(f"\n  n = {stats['n']}")
            print(f"  mean         = {stats['mean']:.4f} mm   (fixture-dependent; do NOT compare across time points)")
            print(f"  s            = {stats['std']:.4f} mm", end="")
            if "std_ci95_low" in stats:
                print(f"   [95% CI {stats['std_ci95_low']:.4f}-{stats['std_ci95_high']:.4f}]")
            else:
                print()
            print(f"  R = 3s       = {stats['R_3sigma']:.4f} mm   <-- the headline number")
            print(f"  RP (ISO 1-D) = {stats['RP_1d_iso']:.4f} mm")
            if scale:
                print(f"  s in joint space = {stats['std'] / scale * 1000:.4f} mrad")
            bound = variance_ratio_bound(stats["n"], stats["n"])
            if not np.isnan(bound):
                print(f"\n  With n = {stats['n']} per condition this protocol resolves a change")
                print(f"  in s of {100 * (bound - 1):.0f}% or more. Report that bound alongside any")
                print("  'no degradation' claim rather than an unqualified null.")

        # --- backlash ---------------------------------------------------------
        if args.backlash_trials > 0:
            print(f"\n[backlash] {args.backlash_trials} trials per direction")
            from_flex = run_block(rig, ctx, writer, args, block="backlash",
                                  approach="flexion", trials=args.backlash_trials, sim_rng=sim_rng)
            from_ext = run_block(rig, ctx, writer, args, block="backlash",
                                 approach="extension", trials=args.backlash_trials, sim_rng=sim_rng)
            if len(from_flex) >= 2 and len(from_ext) >= 2:
                a, b = np.asarray(from_flex), np.asarray(from_ext)
                backlash = float(a.mean() - b.mean())
                se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
                results["backlash"] = {
                    "backlash_mm": backlash, "se_mm": se,
                    "ci95_mm": 1.96 * se, "n_per_direction": int(a.size),
                }
                print(f"\n  backlash = {backlash:+.4f} mm  +/- {1.96 * se:.4f} (95% CI)")
                print(f"  A change between time points is resolvable to +/-{1.96 * se * np.sqrt(2):.4f} mm,")
                print("  which is the most sensitive wear metric in this battery.")

        status = "completed"
        return 0
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n  interrupted -- the trials taken so far are kept")
        return 1
    finally:
        if writer is not None:
            writer.close()
        ctx.write_manifest(
            {
                "phase": args.phase, "digit": args.digit, "operator": args.operator,
                "simulated": rig.simulated, "settings": vars(args),
                "config": config_snapshot(rig.hand.config),
                "results": results, "status": status,
            },
            name="run_end.yaml",
        )
        ctx.close()
        rig.close()  # torque off, port closed, whatever happened above
        print(f"\nWrote {ctx.run_dir}  [{status}]")


if __name__ == "__main__":
    sys.exit(main())

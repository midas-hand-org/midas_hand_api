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
        "t_read_wall",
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


def jog_to_target(rig, ctx, args, base_target, driven_idx):
    """Let the operator nudge the measured joint until the dial reads mid-range.

    A lever test indicator has roughly 0.8 mm of usable travel. A pose chosen in
    code has no idea where the holder ended up, so without this the stylus can
    easily sit off-scale or bottomed out, and the session is wasted. Whatever
    pose is frozen here becomes the target for all trials and is recorded in the
    manifest.
    """

    target = np.asarray(base_target, dtype=float).copy()
    step = args.jog_step_rad
    print("\n  Jog until the needle JUST engages -- that is the reference.")
    print("  The commanded target is set past it by --preload-rad.")
    print("    f / e  flex / extend by the current step")
    print("    +  -   double / halve the step")
    print("    <number>  set this joint directly, in radians")
    print("    Enter  accept this pose as the target\n")
    while True:
        move_and_settle(
            rig, target, tolerance_rad=args.tolerance_rad,
            velocity_threshold_rad_s=args.velocity_threshold,
            timeout_s=args.timeout_s, dwell_s=0.2,
        )
        measured = rig.hand.read_pos()[driven_idx]
        if ctx.stop_requested:
            raise KeyboardInterrupt("stop requested during jog")
        try:
            reply = input(
                f"  joint {target[driven_idx]:+.4f} rad (measured {measured:+.4f}), "
                f"step {step:.3f} > "
            ).strip().lower()
        except EOFError:
            raise KeyboardInterrupt("stdin closed during jog")
        if reply == "":
            print(f"  target fixed at {target[driven_idx]:+.4f} rad")
            return target
        if reply == "f":
            target[driven_idx] -= step
        elif reply == "e":
            target[driven_idx] += step
        elif reply == "+":
            step *= 2.0
        elif reply == "-":
            step /= 2.0
        else:
            try:
                target[driven_idx] = float(reply)
            except ValueError:
                print("    f, e, +, -, a number, or Enter to accept.")
                continue
        violations = poses.check_within_mechanical_limits(target, "jog")
        if violations:
            print(f"    refused: {violations[0]}")
            target[driven_idx] = (
                target[driven_idx] + step if reply == "f" else target[driven_idx] - step
            )


def run_block(
    rig, ctx, writer, args, *, block: str, approach: str, trials: int, sim_rng,
    target=None,
) -> List[float]:
    """Run one block of approach-and-read trials, returning the dial values.

    Each trial retreats ``--overshoot-rad`` from the target and returns, so every
    approach is the same short move in the same direction. There is deliberately
    no trip out to the open pose: the retreat already fixes the approach
    direction, so the round trip would only cost time.
    """

    digit = args.digit
    if target is None:
        target = poses.repeatability_pose(digit)
    target = np.asarray(target, dtype=float)
    driven = (
        poses.THUMB_MOTORS[0] if digit == "thumb" else poses.FINGER_MOTORS[digit][0]
    )
    idx = rig.hand.motor_ids.index(driven)
    # Backlash blocks (off by default) still need a two-sided approach; the
    # normal block always comes onto the target from the same side.
    retract = poses.open_pose()
    if approach == "extension":
        retract = target.copy()
        retract[idx] = target[idx] - args.preload_rad

    digit_motors = (
        poses.THUMB_MOTORS if digit == "thumb" else poses.FINGER_MOTORS[digit]
    )
    sel = [rig.hand.motor_ids.index(m) for m in digit_motors]

    values: List[float] = []
    for trial in range(trials):
        trial_start = rig.clock.monotonic()
        # Fully retract first. This releases the indicator completely, so every
        # trial is a fresh approach onto the stylus rather than a small wiggle
        # that might not disengage it.
        # Loose gate on the way out: this move only has to release the
        # indicator, and holding it to the measurement tolerance across all 13
        # motors burns the full timeout for no benefit.
        move_and_settle(rig, retract, tolerance_rad=args.retract_tolerance_rad,
                        velocity_threshold_rad_s=args.retract_velocity_rad_s,
                        timeout_s=args.retract_timeout_s, motor_indices=sel,
                        should_stop=lambda: ctx.stop_requested)
        # Velocity-only gate. Where the joint actually lands IS the measurement,
        # so demanding it reach a position tolerance first is both slow (it can
        # burn the whole timeout) and beside the point. Stillness is what the
        # camera needs.
        settled, _ = move_and_settle(
            rig, target, tolerance_rad=None,
            velocity_threshold_rad_s=args.velocity_threshold,
            timeout_s=args.timeout_s, dwell_s=args.dwell_s, motor_indices=sel,
            should_stop=lambda: ctx.stop_requested,
        )
        read_wall = rig.clock.wall()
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

        if args.prompt:
            dial = prompt_float(
                f"  [{block} {approach:9s}] trial {trial + 1:3d}/{trials}  dial (mm) > ",
                auto=auto,
            )
            if dial is None:
                ctx.event("OPERATOR_ABORT", block=block, trial=trial)
                break
        else:
            # Camera mode: the needle is filmed and read back afterwards, so
            # dial_mm is left empty for now. The marker below is what the video
            # is synced against, so it must be on screen and in shot.
            dial = auto if args.dry_run else float("nan")
            print(f"  >>> TRIAL {trial + 1:3d} / {trials}   [{block}]   "
                  f"hold {args.dwell_s:.1f}s", flush=True)
        row = {
            "phase": args.phase, "digit": digit, "block": block, "trial": trial,
            "approach": approach, "dial_mm": dial,
            "commanded_rad": round(float(target[idx]), 6),
            "measured_rad": round(float(pos[idx]), 6),
            "settled": int(settled), "temp_max_c": float(np.max(temps)),
            "t_read_wall": round(read_wall, 3),
        }
        row.update(wide_row("pos_rad", np.round(pos, 6)))
        writer.write(row)
        if dial is not None and not np.isnan(dial):
            values.append(dial)

        if not args.prompt:
            if ctx.stop_requested:
                ctx.event("STOPPED", block=block, trial=trial)
                break
            remaining = args.trial_period_s - (rig.clock.monotonic() - trial_start)
            while remaining > 0 and not ctx.stop_requested:
                step = min(0.1, remaining)
                rig.clock.sleep(step)
                remaining -= step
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
    parser.add_argument("--scale-points", type=int, default=0,
                        help="Points in the in-situ scale sweep, converting dial mm to "
                             "joint rad. Off by default. Enable it only if the indicator "
                             "is re-mounted at a materially different radius between "
                             "time points, which a dowel-located holder is not.")
    parser.add_argument("--scale-span-rad", type=float, default=0.15)
    parser.add_argument("--preload-rad", type=float, default=-0.02,
                        help="How far past the jogged contact point the target sits, so "
                             "the needle is driven into its range rather than resting at "
                             "first touch. Signed: negative is further flexion, which is "
                             "the usual direction. Flip the sign if your indicator is "
                             "mounted so that extension drives it.")
    parser.add_argument("--jog", action="store_true",
                        help="Jog the measured joint to a target before starting, so "
                             "the indicator sits mid-scale. A lever indicator has only "
                             "~0.8 mm of travel and a coded pose cannot know where the "
                             "holder ended up.")
    parser.add_argument("--jog-step-rad", type=float, default=0.02)
    parser.add_argument("--target-rad", type=float, default=None,
                        help="Set the measured joint directly, skipping --jog. Use the "
                             "value a previous session recorded to reproduce its pose.")
    parser.add_argument("--tolerance-rad", type=float, default=0.01)
    parser.add_argument("--velocity-threshold", type=float, default=0.10,
                        help="Stillness gate, rad/s, on the moving digit only. "
                        "A stationary joint still shows 1-2 encoder counts "
                        "(0.024-0.048 rad/s), so this must clear that.")
    parser.add_argument("--position-p-gain", type=int, default=None,
                        help="Position P gain. Defaults to the hand config (800).")
    parser.add_argument("--position-d-gain", type=int, default=200,
                        help="Position D gain. Deliberately BELOW the hand default of "
                             "500: at 500 a held joint self-oscillates -- measured 90 "
                             "mrad peak-to-peak on the middle PIP, about 4.8 mm at the "
                             "fingertip, with 60 mA of current chatter. At 200 it is "
                             "flat. Keep this identical across all three time points.")
    parser.add_argument("--profile-velocity-rad-s", type=float, default=3.5)
    parser.add_argument("--profile-accel-rad-s2", type=float, default=60.0)
    parser.add_argument("--dwell-s", type=float, default=0.5,
                        help="Hold at the target after the settle gate closes. In camera "
                             "mode this is the window the needle must be stationary for, "
                             "0.5 s is 15 frames at 30 fps, enough to read a stationary needle.")
    parser.add_argument("--trial-period-s", type=float, default=3.0,
                        help="Floor on the wall-clock time per trial, to even out the "
                             "cadence on video. 0 runs as fast as the hand allows.")
    parser.add_argument("--prompt", action="store_true",
                        help="Type each dial reading at the terminal instead of filming "
                             "it. Much slower (~8 s/trial) but gives live statistics.")
    parser.add_argument("--timeout-s", type=float, default=2.5)
    parser.add_argument("--retract-tolerance-rad", type=float, default=0.08,
                        help="Settle gate for the retract move only. Loose on purpose.")
    parser.add_argument("--retract-velocity-rad-s", type=float, default=0.40)
    parser.add_argument("--retract-timeout-s", type=float, default=1.0)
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
        # Without this a SIGTERM (timeout, kill, a closed terminal) skips
        # the finally and leaves all 13 motors energised.
        ctx.install_signal_handlers()
        bring_up(rig, enable_torque=True,
                 profile_velocity_rad_s=args.profile_velocity_rad_s,
                 profile_acceleration_rad_s2=args.profile_accel_rad_s2,
                 recalibrate_tactile=False)
        # Gains are the experimental condition, so they are set explicitly here
        # and read back, rather than inherited and assumed.
        p_gain = (args.position_p_gain if args.position_p_gain is not None
                  else rig.hand.config.position_p_gain)
        rig.hand.set_gains(p=int(p_gain), d=int(args.position_d_gain))
        gains_readback = {}
        if not rig.simulated:
            lo = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 84)
            hi = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 85)
            dlo = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 80)
            dhi = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 81)
            gains_readback = {
                int(m): {"p": lo.get(m, 0) + 256 * hi.get(m, 0),
                         "d": dlo.get(m, 0) + 256 * dhi.get(m, 0)}
                for m in rig.hand.motor_ids
            }
            wrong = [m for m, g in gains_readback.items()
                     if g["p"] != int(p_gain) or g["d"] != int(args.position_d_gain)]
            if wrong:
                raise RuntimeError(f"gain readback mismatch on motors {wrong}: {gains_readback}")
        results["gains"] = {"p": int(p_gain), "d": int(args.position_d_gain),
                            "readback": gains_readback}
        print(f"  gains: P={int(p_gain)} D={int(args.position_d_gain)}"
              f"{' (verified on all 13)' if gains_readback else ''}"
              f"   [hand default D is {rig.hand.config.position_d_gain}, which oscillates]")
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

        # One target for the whole session: jogged, given, or the coded default.
        # --jog finds the reference (where the needle just engages); the
        # commanded target sits --preload-rad beyond it so the needle is driven
        # into its range instead of resting at first touch.
        target_pose = poses.repeatability_pose(args.digit)
        reference_rad = float(target_pose[idx])
        if args.target_rad is not None:
            reference_rad = float(args.target_rad)
            target_pose[idx] = reference_rad
        elif args.jog and not args.dry_run:
            target_pose = jog_to_target(rig, ctx, args, target_pose, idx)
            reference_rad = float(target_pose[idx])
            target_pose[idx] = reference_rad + args.preload_rad
        poses.assert_within_mechanical_limits(target_pose, "target")
        results["reference_rad"] = reference_rad
        results["preload_rad"] = float(args.preload_rad)
        results["target_rad"] = float(target_pose[idx])
        results["target_pose_rad"] = [float(v) for v in target_pose]
        if args.jog and not args.dry_run:
            print(f"  contact reference m{driven} = {reference_rad:+.4f} rad")
        print(f"  commanded target  m{driven} = {target_pose[idx]:+.4f} rad "
              f"({np.degrees(target_pose[idx]):+.1f} deg)")
        print(f"  each trial: all joints to zero, then this digit to the target")

        # --- scale calibration ------------------------------------------------
        if args.scale_points >= 3:
            print(f"[scale] {args.scale_points}-point sweep for mm/rad sensitivity")
            base = target_pose.copy()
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
                           approach="flexion", trials=args.trials, sim_rng=sim_rng,
                           target=target_pose)
        if not args.prompt and not args.dry_run:
            n_rows = sum(1 for _ in open(ctx.run_dir / "trials.csv")) - 1
            print(f"\n  {n_rows} trials filmed. dial_mm is empty on purpose.")
            print("  Read the needle back from the video and fill the dial_mm column in:")
            print(f"    {ctx.run_dir / 'trials.csv'}")
            print("  Each row carries t_read_wall (epoch seconds at the moment the")
            print("  needle was stationary) and the on-screen TRIAL marker, so the")
            print("  video and the rows line up. Statistics come from campaign.py")
            print("  once the column is populated.")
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
                                  approach="flexion", trials=args.backlash_trials, sim_rng=sim_rng,
                                  target=target_pose)
            from_ext = run_block(rig, ctx, writer, args, block="backlash",
                                 approach="extension", trials=args.backlash_trials, sim_rng=sim_rng,
                                 target=target_pose)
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

        # A stop request means the battery is partial, however tidily it ended.
        status = "stopped" if ctx.stop_requested else "completed"
        return 1 if ctx.stop_requested else 0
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

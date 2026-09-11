"""Pendulum impact robustness (paper section IV-A).

Substantiates the claim that arXiv v1 asserts without data: that backdrivable
joints yield under sudden loads rather than resisting them. Two things have to
come out of it.

* **Yield.** During the strike the joint deflects and returns, with the actuator
  current at or near the goal-current limit. That is the joint being
  torque-limited rather than rigidly resisting, and it is what ties the result
  back to the 0.02 N.m breakaway torque in Table III. A force normal to the
  fingertip pad acts on a ~36 mm arm about the MCP and PIP in the default hold
  pose, so that torque is only 0.55 N at the pad, while a 0.2 J strike peaks at
  1-2 N.m -- roughly two orders of magnitude more -- so the joint cannot do
  anything but give way. Whether the current actually reaches the clip is a
  result to report, not a precondition: with P = 800 the position loop only
  demands 600 mA at about 8 deg of error.
* **No damage.** The residual offset (settled pose after minus settled pose
  before) must not accumulate over the run, and the dial battery at
  ``post_impact`` must show no degradation beyond the bound it can resolve.

The hand is held in position control with torque enabled, mid-range, well away
from the extension hard stop: at the stop the joint cannot yield and the test
would characterise the stop instead of the compliance. The hold pose is the
operator's choice: ``--teach`` releases torque on the struck finger so it can be
posed by hand, ``--hold-rad`` sets it numerically, and the coded default is
30/30 deg. Whichever is used, the runner prints the free travel to the stop, the
lever arms and where the pad faces, and stores them in the manifest for
``campaign.py``.

Tactile is **off by default**: the evidence is the encoder deflection and the
actuator current, and nothing from the Paxini board is read or stored. Pass
``--tactile`` to additionally record raw frames (median window 1) through every
capture window; at 83-90 Hz a 10 ms transient is aliased, so those frames only
confirm contact and show the pad baseline is unchanged after each strike (the
``tac_*`` columns of ``strikes.csv``).

Usage::

    python -m experiments.impact_test --dry-run --strikes 5
    python -m experiments.impact_test --teach --strikes 3 --angle-deg 20 --capture-hz <measured>
    python -m experiments.impact_test --hold-rad -0.45 -0.60 0.0 --strikes 30 --angle-deg 45
    python -m experiments.impact_test --strikes 30 --pivot-offset-m 0.015 --tip-mass-kg 0.012
    python -m experiments.impact_test --striker bob --mass-kg 0.1 --length-m 0.30 --angle-deg 45

The default striker is the 285 g, 533 mm rigid stick swung about the hole at one
end and striking with the other, modelled as a uniform rod (``--striker rod``).
A uniform rod struck at its tip behaves like a point mass of one third of its
mass moving at the tip speed, so the manifest's ``effective_mass_kg`` (95 g) is
the mass the finger actually collides with. At 45 deg that is 218 mJ at 2.14 m/s.
"""

from __future__ import annotations

import argparse
import select
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from experiments.common import poses
from experiments.common.capture import (
    CaptureConfig,
    RingCapture,
    TactileTrace,
    TriggerConfig,
    pendulum_energy,
    rod_pendulum_energy,
    tactile_window_summary,
    write_event,
)
from experiments.common.hardware import Rig, build_rig, bring_up, move_and_settle
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.telemetry import CsvTableWriter

TACTILE_COLUMNS = [
    "tac_frames", "tac_frame_hz", "tac_pre_fz_n", "tac_peak_fz_n", "tac_post_fz_n",
    "tac_shift_fz_n", "tac_peak_taxels", "tac_wrapped", "tac_contact",
]

INDEX_COLUMNS = [
    "strike", "angle_deg", "energy_j", "impact_speed_m_s",
    "trigger_reason", "sample_hz_mean", "sample_p99_gap_ms", "samples",
    "peak_deflection_rad", "peak_deflection_deg", "peak_current_ma",
    "peak_velocity_rad_s", "residual_max_rad", "residual_max_deg",
    "residual_signed_rad", "residual_signed_deg", "residual_motor", "recovery_s",
    "hw_err_max", *TACTILE_COLUMNS, "note",
]

#: Below this much travel toward the extension stop the strike may bottom out.
MIN_FREE_TRAVEL_DEG = 20.0


def teach_hold_pose(rig: Rig, ctx: RunContext, digit: str) -> np.ndarray:
    """Torque off on the struck finger only; the operator poses it; Enter captures.

    The rest of the hand keeps holding, so only the finger under test is limp.
    Mirrors ``endurance_run.teach_grasp`` for a single digit.
    """

    hand = rig.hand
    motors = list(poses.FINGER_MOTORS[digit])
    idx = [hand.motor_ids.index(m) for m in motors]
    hand.disable_torque(motors)
    print(f"\n  TORQUE IS OFF on the {digit} finger only -- the rest of the hand holds.")
    print("  Pose the finger where the striker will meet it: mid-range flexion, pad")
    print(f"  facing the swing, at least {MIN_FREE_TRAVEL_DEG:.0f} deg short of the extension stop.")
    print("  Press ENTER to capture the pose.\n")
    while True:
        if ctx.stop_requested:
            raise KeyboardInterrupt("stop requested while teaching")
        pos = hand.read_pos()
        vals = "  ".join(f"{pos[i]:+.3f}" for i in idx)
        print(f"    {digit} (PIP, MCP, abduct) rad: {vals}   ...posing. ENTER to capture.", flush=True)
        ready, _, _ = select.select([sys.stdin], [], [], 1.0)
        if ready:
            sys.stdin.readline()
            break
    pos = hand.read_pos().copy()
    taught = poses.impact_hold_pose(digit)
    for motor, i in zip(motors, idx):
        taught[motor] = pos[i]
    # A limp joint often rests a few thousandths of a radian outside its nominal
    # limit. Clamp rather than refuse a pose the operator physically set.
    taught, clamped = poses.clamp_to_mechanical_limits(taught)
    if clamped:
        note = ", ".join(f"m{m} by {d:+.3f} rad" for m, d in clamped.items())
        print(f"\n  clamped to the mechanical range: {note}")
    hand.enable_torque(motors)
    return taught


def describe_hold_pose(hold: np.ndarray, digit: str, source: str) -> Dict[str, float]:
    """Print the strike geometry of the chosen pose and return it for the manifest."""

    motors = poses.FINGER_MOTORS[digit]
    geometry = poses.strike_geometry(hold, digit)
    pip, mcp, abd = (float(hold[m]) for m in motors)
    print(f"\n  hold pose ({source}): PIP {np.degrees(pip):+.1f} deg, MCP {np.degrees(mcp):+.1f} deg, "
          f"abduct {np.degrees(abd):+.1f} deg")
    print(f"  free travel to the extension stop: PIP {geometry['free_travel_pip_deg']:.1f} deg, "
          f"MCP {geometry['free_travel_mcp_deg']:.1f} deg")
    print(f"  pad normal {geometry['pad_normal_deg_from_palm']:.0f} deg from the palm normal, toward the "
          f"{geometry['pad_normal_toward']}")
    if geometry["tilt_palm_up_deg"] >= 0:
        print(f"  mount palm-up, fingers toward the striker, nose-down {geometry['tilt_palm_up_deg']:.0f} deg "
              "so the pad faces the swing")
    else:
        print(f"  mount palm-up, striker from the wrist side, nose-up {-geometry['tilt_palm_up_deg']:.0f} deg "
              "so the pad faces the swing")
    print(f"  torque arm of a pad-normal force: MCP {geometry['torque_arm_mcp_mm']:.1f} mm, "
          f"PIP {geometry['torque_arm_pip_mm']:.1f} mm  "
          f"(0.02 N.m breakaway = {0.02 / (geometry['torque_arm_mm'] / 1000.0):.2f} N at the pad)")
    print(f"  fingertip displacement: MCP {geometry['fingertip_mm_per_rad_mcp']:.1f} mm/rad, "
          f"PIP {geometry['fingertip_mm_per_rad_pip']:.1f} mm/rad")
    print(f"  repeat this exact pose later with:  --hold-rad {pip:+.4f} {mcp:+.4f} {abd:+.4f}")
    short = min(geometry["free_travel_pip_deg"], geometry["free_travel_mcp_deg"])
    if short < MIN_FREE_TRAVEL_DEG:
        print(f"\n  ! only {short:.1f} deg of free travel toward the extension stop; a 45 deg strike is "
              f"predicted to deflect 8-13 deg. Re-pose deeper into flexion.")
    return geometry


def tactile_ready(rig: Rig, ctx: RunContext) -> bool:
    """Reconnect a stalled tactile stream between strikes; never abort for it."""

    sensor = rig.tactile
    if sensor is None:
        return False
    try:
        if sensor.is_streaming(max_age_s=2.0):
            return True
    except Exception:
        pass
    try:
        sensor.reconnect()
        ctx.event("TACTILE_RECONNECT", count=getattr(sensor, "reconnect_count", -1))
        return True
    except Exception as exc:
        ctx.event("TACTILE_RECONNECT_FAILED", error=str(exc))
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--strikes", type=int, default=30)
    parser.add_argument("--digit", default="ring", choices=["index", "middle", "ring"],
                        help="The struck finger. Ring for this campaign; the three modules are identical.")
    parser.add_argument("--teach", action="store_true",
                        help="Release torque on the struck finger, pose it by hand, ENTER captures. "
                             "Hardware only; a dry run falls back to --hold-rad or the default.")
    parser.add_argument("--hold-rad", type=float, nargs=3, default=None, metavar=("PIP", "MCP", "ABD"),
                        help="Hold pose of the struck finger in motor radians (flexion negative). "
                             "Default is the coded 30/30 deg pose.")
    parser.add_argument("--striker", choices=["rod", "bob"], default="rod",
                        help="rod: uniform stick pivoted near one end, striking with the other "
                             "(default 0.285 kg, 0.5334 m). bob: point mass on a line "
                             "(default 0.100 kg, 0.300 m).")
    parser.add_argument("--mass-kg", type=float, default=None,
                        help="Rod mass without the tip cap, or bob mass.")
    parser.add_argument("--length-m", type=float, default=None,
                        help="Rod overall length, or pivot-to-bob-centre length.")
    parser.add_argument("--pivot-offset-m", type=float, default=0.0,
                        help="Rod only: hole centre to the near end. Each 10 mm removes ~4%% of E.")
    parser.add_argument("--tip-mass-kg", type=float, default=0.0,
                        help="Rod only: hemispherical striker cap at the far end.")
    parser.add_argument("--angle-deg", type=float, default=45.0)
    parser.add_argument("--capture-hz", type=float, default=500.0,
                        help="Set from measure_read_rate's p99 period, not its mean.")
    parser.add_argument("--pre-s", type=float, default=2.0)
    parser.add_argument("--post-s", type=float, default=2.0)
    parser.add_argument("--trigger-velocity", type=float, default=1.0)
    parser.add_argument("--trigger-current-delta-ma", type=float, default=150.0)
    parser.add_argument("--arm-timeout-s", type=float, default=120.0)
    parser.add_argument("--current-limit-ma", type=int, default=None,
                        help="Raise toward 910 to avoid saturating present-current "
                             "during the strike; otherwise report the saturation.")
    parser.add_argument("--tactile", action="store_true",
                        help="Also record raw Paxini frames in every capture window. Off by default: "
                             "the encoder deflection and actuator current are the evidence.")
    parser.add_argument("--no-tactile", action="store_true", help=argparse.SUPPRESS)  # legacy no-op
    parser.add_argument("--tactile-port", default=None)
    parser.add_argument("--tactile-publish-hz", type=float, default=500.0,
                        help="Paxini publish rate; above the board's ~90 Hz so no raw frame lags.")
    parser.add_argument("--fz-wrap-threshold-n", type=float, default=None,
                        help="Fold unsigned-Fz wrap-around back to negative below this value. Off by "
                             "default: taxels under the striker approach the 25 N full scale, and a "
                             "wrapped 25.5 N is zeroed and counted by the tac_wrapped column instead.")
    parser.add_argument("--operator", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sim-deflection-rad", type=float, default=0.25)
    args = parser.parse_args(argv)

    # Resolve the defaults onto args so the manifest records what was actually used.
    if args.striker == "rod":
        args.mass_kg = 0.285 if args.mass_kg is None else args.mass_kg
        args.length_m = 0.5334 if args.length_m is None else args.length_m
        energy = rod_pendulum_energy(
            args.mass_kg, args.length_m, args.angle_deg,
            pivot_offset_m=args.pivot_offset_m, tip_mass_kg=args.tip_mass_kg,
        )
    else:
        args.mass_kg = 0.100 if args.mass_kg is None else args.mass_kg
        args.length_m = 0.300 if args.length_m is None else args.length_m
        energy = pendulum_energy(args.mass_kg, args.length_m, args.angle_deg)

    rig_kwargs = dict(
        dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config,
        tactile_port=args.tactile_port, fz_wrap_threshold_n=args.fz_wrap_threshold_n,
        tactile_median_window=1, tactile_publish_rate_hz=args.tactile_publish_hz,
    )
    tactile_error: Optional[str] = None
    want_tactile = bool(args.tactile) and not args.no_tactile
    try:
        rig = build_rig(need_tactile=want_tactile, **rig_kwargs)
    except Exception as exc:
        # MidasHand connects the tactile sensor as part of its own connect, so a
        # missing Paxini board surfaces here, before anything has moved. Ask
        # rather than silently dropping a channel the run was meant to record.
        if not want_tactile or "paxini" not in str(exc).lower():
            raise
        tactile_error = str(exc)
        print(f"\n  ! tactile sensor unavailable: {exc}")
        print("    Plug in the Paxini board and restart to record tactile, or continue without it.")
        try:
            reply = input("    continue WITHOUT tactile? [y/N] > ").strip().lower()
        except EOFError:
            reply = ""
        if reply not in ("y", "yes"):
            return 1
        rig = build_rig(need_tactile=False, **rig_kwargs)
    ctx = RunContext("impact", **({"root": Path(args.out_dir)} if args.out_dir else {}))
    if tactile_error:
        ctx.event("TACTILE_UNAVAILABLE", error=tactile_error)
    hand = rig.hand
    health = bring_up(rig, enable_torque=True, recalibrate_tactile=False)
    if rig.tactile is not None and not getattr(rig.tactile, "is_connected", True):
        try:
            rig.tactile.connect()
        except Exception as exc:
            print(f"  ! tactile sensor did not connect ({exc}); continuing without tactile")
            ctx.event("TACTILE_UNAVAILABLE", error=str(exc))
            rig.tactile = None

    # A stiff hold: profile shaping would colour the recovery transient.
    hand.set_motion_profile(profile_velocity_rad_s=None, profile_acceleration_rad_s2=None)
    if args.current_limit_ma:
        hand.set_current_limit(args.current_limit_ma)

    motor_ids = list(poses.FINGER_MOTORS[args.digit])
    idx = [hand.motor_ids.index(m) for m in motor_ids]

    # The hold pose: taught by hand, given numerically, or the coded default.
    ctx.install_signal_handlers()
    if args.teach and not rig.simulated:
        hold = teach_hold_pose(rig, ctx, args.digit)
        source = "taught"
    elif args.hold_rad is not None:
        if args.teach:
            print("  (dry run: --teach needs a hand; using --hold-rad)")
        hold = poses.impact_hold_pose(args.digit)
        for motor, value in zip(motor_ids, args.hold_rad):
            hold[motor] = float(value)
        source = "given"
    else:
        if args.teach:
            print("  (dry run: --teach needs a hand; using the default pose)")
        hold = poses.impact_hold_pose(args.digit)
        source = "default"
    poses.assert_within_mechanical_limits(hold, "impact hold")
    geometry = describe_hold_pose(hold, args.digit, source)

    print(f"\n=== Pendulum impact: {args.digit} ===")
    if args.striker == "rod":
        print(f"  rod: m = {args.mass_kg:.3f} kg, L = {args.length_m:.4f} m, pivot "
              f"{args.pivot_offset_m * 1000:.0f} mm from the end, tip cap {args.tip_mass_kg * 1000:.0f} g, "
              f"theta = {args.angle_deg:.1f} deg")
        print(f"  E = {energy['energy_j'] * 1000:.1f} mJ, v_tip = {energy['impact_speed_m_s']:.2f} m/s, "
              f"m_eff = {energy['effective_mass_kg'] * 1000:.0f} g, p_eff = {energy['momentum_ns']:.3f} N.s")
        print(f"  predicted free-swing period {energy['period_s']:.3f} s -- time 20 small swings and "
              f"compare before the first strike (SOP_impact section 1)")
    else:
        print(f"  bob: m = {args.mass_kg:.3f} kg, L = {args.length_m:.3f} m, theta = {args.angle_deg:.1f} deg")
        print(f"  E = {energy['energy_j'] * 1000:.1f} mJ, v = {energy['impact_speed_m_s']:.2f} m/s, "
              f"p = {energy['momentum_ns']:.3f} N.s")
    print(f"  strikes = {args.strikes}, capture = {args.capture_hz:.0f} Hz "
          f"({args.pre_s:.1f} s pre / {args.post_s:.1f} s post)")
    print(f"  tactile: {'recording raw frames for the ' + args.digit if rig.tactile is not None else 'off'}")
    print("\n  Catch the striker on the return swing: a second contact makes the")
    print("  energy for that strike unknown. Verify single contact on video and")
    print("  log every rejected strike.\n")

    config = CaptureConfig(
        pre_s=args.pre_s, post_s=args.post_s, expected_hz=args.capture_hz,
        trigger=TriggerConfig(
            velocity_rad_s=args.trigger_velocity,
            current_delta_ma=args.trigger_current_delta_ma,
        ),
    )
    trace = TactileTrace(config.capacity) if rig.tactile is not None else None
    sim_contact_until = {"t": None}  # dry run only: when the fake pad lets go

    def read_motors():
        """One capture sample: the struck finger's motors, plus a tactile frame if new."""
        pos, vel, cur = hand.read_pos_vel_cur()
        if rig.simulated and sim_contact_until["t"] is not None and rig.clock.monotonic() >= sim_contact_until["t"]:
            sim_contact_until["t"] = None
            if rig.tactile is not None and hasattr(rig.tactile, "set_grasping"):
                rig.tactile.set_grasping(False)
        if trace is not None:
            try:
                seq = rig.tactile.frame_seq
                if seq != trace.last_seq:
                    fz = rig.tactile.read_tactile_fz()[args.digit]
                    trace.sample(rig.clock.monotonic(), seq, fz)
            except Exception:
                trace.read_failures += 1
        return pos[idx], vel[idx], cur[idx]

    capture = RingCapture(
        read_fn=read_motors,
        clock=rig.clock,
        config=config,
        motor_ids=motor_ids,
        read_ok_fn=lambda: hand.last_read_ok,
    )

    writer = CsvTableWriter(ctx.run_dir / "strikes.csv", INDEX_COLUMNS).open()
    ctx.write_manifest({
        "operator": args.operator, "simulated": rig.simulated, "settings": vars(args),
        "pendulum": energy, "config": config_snapshot(hand.config), "health": health,
        "hold_pose_rad": [float(v) for v in hold],
        "hold_pose_source": source,
        "strike_geometry": geometry,
        "captured_motor_ids": motor_ids,
        "tactile": {
            "recorded": rig.tactile is not None,
            "median_window": 1,
            "publish_rate_hz": args.tactile_publish_hz,
            "fz_wrap_threshold_n": args.fz_wrap_threshold_n,
            "error": tactile_error,
        },
    })

    completed = 0
    try:
        for strike in range(1, args.strikes + 1):
            move_and_settle(rig, hold, tolerance_rad=0.02,
                            velocity_threshold_rad_s=0.05, timeout_s=6.0, dwell_s=0.5)
            if trace is not None:
                tactile_ready(rig, ctx)
                trace.reset()
            capture.arm(hold[idx])
            print(f"[strike {strike:3d}/{args.strikes}] armed -- release the pendulum")

            deadline = rig.clock.monotonic() + args.arm_timeout_s
            triggered, reason = False, ""
            sim_at = rig.clock.monotonic() + 0.5
            period = 1.0 / args.capture_hz
            next_poll = rig.clock.monotonic()
            while rig.clock.monotonic() < deadline and not triggered:
                if rig.simulated and rig.clock.monotonic() >= sim_at:
                    hand.dxl_client.inject_impact(idx[0], args.sim_deflection_rad)
                    if rig.tactile is not None and hasattr(rig.tactile, "set_grasping"):
                        rig.tactile.set_grasping(True)
                        sim_contact_until["t"] = rig.clock.monotonic() + 0.05
                    sim_at = float("inf")
                triggered, reason = capture.poll_once()
                if ctx.stop_requested:
                    break
                # Pace on a schedule so the ~2 ms bus read is not added to every period.
                next_poll += period
                delay = next_poll - rig.clock.monotonic()
                if delay > 0:
                    rig.clock.sleep(delay)
                else:
                    next_poll = rig.clock.monotonic()
            if ctx.stop_requested:
                break
            if not triggered:
                print("  no trigger within the timeout; skipping")
                ctx.event("NO_TRIGGER", strike=strike)
                continue

            event = capture.capture(reason, poll_interval_s=1.0 / args.capture_hz)
            summary = event.summary()
            hw = hand.read_hardware_error_status()
            tactile_summary: Dict[str, float] = {}
            tactile_arrays = None
            if trace is not None:
                tactile_arrays = trace.window(event.trigger_t, args.pre_s, args.post_s)
                tactile_summary = tactile_window_summary(tactile_arrays, event.trigger_t)
            note = "" if rig.simulated else input("  note (blank = clean single contact) > ").strip()
            write_event(
                event, ctx.run_dir / "impact_events",
                {"pendulum": energy, "angle_deg": args.angle_deg, "note": note,
                 "tactile": {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in tactile_summary.items()}},
                extra_arrays=tactile_arrays,
            )
            row = {
                "strike": strike, "angle_deg": args.angle_deg,
                "energy_j": round(energy["energy_j"], 5),
                "impact_speed_m_s": round(energy["impact_speed_m_s"], 3),
                "trigger_reason": reason,
                "sample_hz_mean": round(event.sample_hz_mean, 1),
                "sample_p99_gap_ms": round(event.sample_hz_p99_gap_s * 1000, 3),
                "samples": summary["samples"],
                "peak_deflection_rad": round(summary["peak_deflection_rad"], 6),
                "peak_deflection_deg": round(np.degrees(summary["peak_deflection_rad"]), 3),
                "peak_current_ma": round(summary["peak_current_ma"], 1),
                "peak_velocity_rad_s": round(summary["peak_velocity_rad_s"], 4),
                "residual_max_rad": round(summary["residual_max_rad"], 6),
                "residual_max_deg": round(np.degrees(summary["residual_max_rad"]), 4),
                # Trend the signed value: the magnitude accumulates by construction.
                "residual_signed_rad": round(summary["residual_signed_rad"], 6),
                "residual_signed_deg": round(np.degrees(summary["residual_signed_rad"]), 4),
                "residual_motor": summary["residual_motor"],
                "recovery_s": round(summary.get("recovery_s", float("nan")), 4),
                "hw_err_max": max(hw.values()) if hw else 0,
                **{k: "" for k in TACTILE_COLUMNS},
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in tactile_summary.items()},
                "note": note,
            }
            writer.write(row)
            completed += 1
            tactile_note = ""
            if tactile_summary:
                tactile_note = (f", Fz pre {tactile_summary['tac_pre_fz_n']:.2f} -> peak "
                                f"{tactile_summary['tac_peak_fz_n']:.2f} -> post "
                                f"{tactile_summary['tac_post_fz_n']:.2f} N "
                                f"({tactile_summary['tac_frames']} frames)")
            print(f"  peak {row['peak_deflection_deg']:.2f} deg, "
                  f"current {row['peak_current_ma']:.0f} mA, "
                  f"residual {row['residual_signed_deg']:+.3f} deg, "
                  f"{row['sample_hz_mean']:.0f} Hz{tactile_note}")
            if row["hw_err_max"]:
                print(f"  HARDWARE ERROR 0x{row['hw_err_max']:02x} -- stop and inspect")
                ctx.event("HARDWARE_ERROR", strike=strike, bits=row["hw_err_max"])
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        writer.close()
        ctx.write_manifest({
            "strikes_completed": completed,
            "tactile_read_failures": trace.read_failures if trace is not None else None,
        }, name="run_end.yaml")
        ctx.close()
        rig.close()
        print(f"\n{completed} strikes -> {ctx.run_dir}")
        if completed:
            print("Now run the post-impact dial battery:")
            print("  sha256sum ~/.midas_hand/config.yaml   # must match baseline")
            control = "middle" if args.digit != "middle" else "index"
            print(f"  python -m experiments.repeatability --phase post_impact --digit {args.digit} "
                  "--target-rad <post_endurance target>")
            print(f"  python -m experiments.repeatability --phase post_impact --digit {control} "
                  "--target-rad <post_endurance target>   # unstruck control")
    return 0


if __name__ == "__main__":
    sys.exit(main())

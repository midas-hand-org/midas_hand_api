"""Pendulum impact robustness (paper section IV-A).

Substantiates the claim that arXiv v1 asserts without data: that backdrivable
joints yield under sudden loads rather than resisting them. Two things have to
come out of it.

* **Yield.** During the strike the joint deflects while actuator current sits at
  the goal-current limit. That is the joint being torque-limited rather than
  rigidly resisting, and it is what ties the result back to the 0.02 N.m
  breakaway torque in Table III. At a 53 mm fingertip moment arm that torque is
  only 0.38 N, while a 0.086 J strike delivers of order 1 N.m -- roughly seventy
  times more -- so the joint cannot do anything but give way.
* **No damage.** The residual offset (settled pose after minus settled pose
  before) must not accumulate over the run, and the health-check battery at
  ``post_impact`` must show no degradation beyond the bound it can resolve.

The hand is held in position control with torque enabled, mid-range, well away
from the extension hard stop: at the stop the joint cannot yield and the test
would characterise the stop instead of the compliance.

Usage::

    python -m experiments.impact_test --dry-run --strikes 5
    python -m experiments.impact_test --strikes 30 --mass-kg 0.1 --length-m 0.30 --angle-deg 45
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from experiments.common import poses
from experiments.common.capture import (
    CaptureConfig,
    RingCapture,
    TriggerConfig,
    pendulum_energy,
    write_event,
)
from experiments.common.hardware import build_rig, bring_up, move_and_settle
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.telemetry import CsvTableWriter

INDEX_COLUMNS = [
    "strike", "angle_deg", "energy_j", "impact_speed_m_s",
    "trigger_reason", "sample_hz_mean", "sample_p99_gap_ms", "samples",
    "peak_deflection_rad", "peak_deflection_deg", "peak_current_ma",
    "peak_velocity_rad_s", "residual_max_rad", "residual_max_deg",
    "residual_signed_rad", "residual_signed_deg", "residual_motor", "recovery_s",
    "hw_err_max", "note",
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--strikes", type=int, default=30)
    parser.add_argument("--digit", default="index", choices=["index", "middle", "ring"])
    parser.add_argument("--mass-kg", type=float, default=0.100)
    parser.add_argument("--length-m", type=float, default=0.300)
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
    parser.add_argument("--operator", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sim-deflection-rad", type=float, default=0.25)
    args = parser.parse_args(argv)

    energy = pendulum_energy(args.mass_kg, args.length_m, args.angle_deg)
    rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
    ctx = RunContext("impact", **({"root": Path(args.out_dir)} if args.out_dir else {}))
    hand = rig.hand
    health = bring_up(rig, enable_torque=True, recalibrate_tactile=False)

    # A stiff hold: profile shaping would colour the recovery transient.
    hand.set_motion_profile(profile_velocity_rad_s=None, profile_acceleration_rad_s2=None)
    if args.current_limit_ma:
        hand.set_current_limit(args.current_limit_ma)

    hold = poses.impact_hold_pose(args.digit)
    poses.assert_within_mechanical_limits(hold, "impact hold")
    motor_ids = list(poses.FINGER_MOTORS[args.digit])
    idx = [hand.motor_ids.index(m) for m in motor_ids]

    print(f"\n=== Pendulum impact: {args.digit} ===")
    print(f"  m = {args.mass_kg:.3f} kg, L = {args.length_m:.3f} m, theta = {args.angle_deg:.1f} deg")
    print(f"  E = {energy['energy_j'] * 1000:.1f} mJ, v = {energy['impact_speed_m_s']:.2f} m/s, "
          f"p = {energy['momentum_ns']:.3f} N.s")
    print(f"  strikes = {args.strikes}, capture = {args.capture_hz:.0f} Hz "
          f"({args.pre_s:.1f} s pre / {args.post_s:.1f} s post)")
    print("\n  Catch the bob on the return swing: a second contact makes the")
    print("  energy for that strike unknown. Verify single contact on video and")
    print("  log every rejected strike.\n")

    capture = RingCapture(
        read_fn=lambda: tuple(a[idx] for a in hand.read_pos_vel_cur()),
        clock=rig.clock,
        config=CaptureConfig(
            pre_s=args.pre_s, post_s=args.post_s, expected_hz=args.capture_hz,
            trigger=TriggerConfig(
                velocity_rad_s=args.trigger_velocity,
                current_delta_ma=args.trigger_current_delta_ma,
            ),
        ),
        motor_ids=motor_ids,
        read_ok_fn=lambda: hand.last_read_ok,
    )

    writer = CsvTableWriter(ctx.run_dir / "strikes.csv", INDEX_COLUMNS).open()
    ctx.write_manifest({
        "operator": args.operator, "simulated": rig.simulated, "settings": vars(args),
        "pendulum": energy, "config": config_snapshot(hand.config), "health": health,
        "hold_pose_rad": [float(v) for v in hold],
        "captured_motor_ids": motor_ids,
    })
    ctx.install_signal_handlers()

    completed = 0
    try:
        for strike in range(1, args.strikes + 1):
            move_and_settle(rig, hold, tolerance_rad=0.02,
                            velocity_threshold_rad_s=0.05, timeout_s=6.0, dwell_s=0.5)
            capture.arm(hold[idx])
            print(f"[strike {strike:3d}/{args.strikes}] armed -- release the pendulum")

            deadline = rig.clock.monotonic() + args.arm_timeout_s
            triggered, reason = False, ""
            sim_at = rig.clock.monotonic() + 0.5
            while rig.clock.monotonic() < deadline and not triggered:
                if rig.simulated and rig.clock.monotonic() >= sim_at:
                    hand.dxl_client.inject_impact(idx[0], args.sim_deflection_rad)
                    sim_at = float("inf")
                triggered, reason = capture.poll_once()
                if ctx.stop_requested:
                    break
                rig.clock.sleep(1.0 / args.capture_hz)
            if ctx.stop_requested:
                break
            if not triggered:
                print("  no trigger within the timeout; skipping")
                ctx.event("NO_TRIGGER", strike=strike)
                continue

            event = capture.capture(reason, poll_interval_s=1.0 / args.capture_hz)
            summary = event.summary()
            hw = hand.read_hardware_error_status()
            note = "" if rig.simulated else input("  note (blank = clean single contact) > ").strip()
            write_event(
                event, ctx.run_dir / "impact_events",
                {"pendulum": energy, "angle_deg": args.angle_deg, "note": note},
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
                "note": note,
            }
            writer.write(row)
            completed += 1
            print(f"  peak {row['peak_deflection_deg']:.2f} deg, "
                  f"current {row['peak_current_ma']:.0f} mA, "
                  f"residual {row['residual_signed_deg']:+.3f} deg, "
                  f"{row['sample_hz_mean']:.0f} Hz")
            if row["hw_err_max"]:
                print(f"  HARDWARE ERROR 0x{row['hw_err_max']:02x} -- stop and inspect")
                ctx.event("HARDWARE_ERROR", strike=strike, bits=row["hw_err_max"])
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        writer.close()
        ctx.write_manifest({"strikes_completed": completed}, name="run_end.yaml")
        ctx.close()
        rig.close()
        print(f"\n{completed} strikes -> {ctx.run_dir}")
        if completed:
            print("Now run the post-impact dial battery:")
            print("  sha256sum ~/.midas_hand/config.yaml   # must match baseline")
            print("  python -m experiments.repeatability --phase post_impact --digit index")
            print("  python -m experiments.repeatability --phase post_impact --digit thumb")
    return 0


if __name__ == "__main__":
    sys.exit(main())

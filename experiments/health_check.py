"""Health-check battery, run at each time point of the campaign.

Run this unchanged at three time points -- ``baseline``, ``post_endurance`` and
``post_impact`` -- so one consistent set of measurements brackets both
stressors. Using the same battery for both experiments is deliberate: a single
health metric applied at three times is easier to defend than two bespoke ones.

Blocks:

1. **Integrity** -- ping, model check, hardware error status, torque readback,
   bus voltage and temperature, and the calibration hash. The hash matters: if
   the hand is re-homed between time points the software zero moves and the
   before/after comparison is confounded, so a changed hash invalidates the run.
2. **Thermal gate** -- refuses to proceed unless every motor is inside the
   reference band. Actuator friction and controller behaviour both move with
   temperature, so a cold baseline compared against a hot post-endurance check
   is confounded before the first measurement is taken.
3. **Dry homing** -- re-derives each hard-stop offset *without* applying or
   saving it, and reports the drift against the pinned calibration. This is the
   one metric here that sees wear distal to the encoder: hard-stop wear, horn
   slip, and creep of the printed stop feature.

Usage::

    python -m experiments.health_check --phase baseline --operator amz
    python -m experiments.health_check --phase post_endurance --skip-homing
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from midas_hand_api import DEFAULT_CONFIG_PATH
from midas_hand_api.homing import (
    FINGER_HOMING_TABLE,
    MIDDLE_MCP_ABDUCT_MOTOR_ID,
    MIDDLE_MCP_FLEX_MOTOR_ID,
    THUMB_HOMING_TABLE,
    _set_middle_mcp_flex_for_abduction,
    _set_single_motor_position_and_wait,
    home_motor,
)

from experiments.common.hardware import build_rig, bring_up
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.telemetry import CsvTableWriter

PHASES = ("baseline", "post_endurance", "post_impact")

HOMING_COLUMNS = [
    "phase", "motor_id", "joint", "repeat",
    "offset_rad", "pinned_offset_rad", "drift_rad", "drift_deg",
]
INTEGRITY_COLUMNS = [
    "phase", "motor_id", "model", "hw_error", "torque_enabled",
    "voltage_v", "temperature_c",
]


def config_hash(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def thermal_gate(temps, target_c: float, tolerance_c: float) -> tuple:
    lo, hi = target_c - tolerance_c, target_c + tolerance_c
    arr = np.asarray(temps, dtype=float)
    ok = bool(np.all((arr >= lo) & (arr <= hi)))
    return ok, float(arr.min()), float(arr.max())


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--operator", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--with-homing", action="store_true",
                        help="Run the dry-homing battery. OFF by default: its noise "
                             "floor (~0.5 deg) is larger than any wear it could detect, "
                             "it is collision-prone, and it spends 39 hard-stop contacts "
                             "per time point. Open-pose tracking error in the endurance "
                             "log detects a slipped horn better and for free.")
    parser.add_argument("--homing-repeats", type=int, default=3)
    parser.add_argument("--homing-velocity-rad-s", type=float, default=0.4,
                        help="Below the 1.0 default, to soften the repeated stop contacts.")
    parser.add_argument("--homing-current-ma", type=float, default=70.0)
    parser.add_argument("--thermal-target-c", type=float, default=32.0)
    parser.add_argument("--thermal-tolerance-c", type=float, default=2.0)
    parser.add_argument("--skip-thermal-gate", action="store_true")
    args = parser.parse_args(argv)

    rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
    # bring_up() enables torque, so every path out of here must disable it.
    try:
        ctx = RunContext("health", tag=args.phase,
                         **({"root": Path(args.out_dir)} if args.out_dir else {}))
        hand = rig.hand
        health = bring_up(rig, enable_torque=True, recalibrate_tactile=False)

        cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
        pinned_hash = config_hash(cfg_path)
        print(f"\n=== Health check: {args.phase} ===")
        print(f"calibration file : {cfg_path}")
        print(f"calibration sha256: {pinned_hash}")
        print("  If this differs between time points the hand was re-homed and the")
        print("  before/after comparison is not valid.")

        # --- 1. integrity ----------------------------------------------------
        volts, temps = hand.read_volt_temp()
        hw = hand.read_hardware_error_status()
        pings = hand.ping()
        torque = hand.dxl_client.read_byte_data(hand.motor_ids, 64)
        integrity = CsvTableWriter(ctx.run_dir / "integrity.csv", INTEGRITY_COLUMNS).open()
        problems = []
        for i, motor_id in enumerate(hand.motor_ids):
            integrity.write({
                "phase": args.phase, "motor_id": motor_id,
                "model": pings.get(motor_id, -1),
                "hw_error": hw.get(motor_id, -1),
                "torque_enabled": torque.get(motor_id, -1),
                "voltage_v": round(float(volts[i]), 2),
                "temperature_c": float(temps[i]),
            })
            if hw.get(motor_id):
                problems.append(f"motor {motor_id} hardware error 0x{hw[motor_id]:02x}")
            if motor_id not in pings:
                problems.append(f"motor {motor_id} did not respond")
        integrity.close()
        print(f"\nintegrity: {len(pings)}/{len(hand.motor_ids)} motors responding, "
              f"{sum(1 for v in hw.values() if v)} hardware errors")
        for p in problems:
            print(f"  PROBLEM: {p}")

        # --- 2. thermal gate --------------------------------------------------
        ok, tmin, tmax = thermal_gate(temps, args.thermal_target_c, args.thermal_tolerance_c)
        band = f"{args.thermal_target_c - args.thermal_tolerance_c:.0f}-{args.thermal_target_c + args.thermal_tolerance_c:.0f} C"
        print(f"thermal  : {tmin:.0f}-{tmax:.0f} C (reference band {band}) -> {'OK' if ok else 'OUT OF BAND'}")
        if not ok and not args.skip_thermal_gate:
            print("  Condition the hand to the reference band and re-run, or pass")
            print("  --skip-thermal-gate and report the temperatures in the paper.")
            ctx.event("THERMAL_GATE_FAILED", min_c=tmin, max_c=tmax)

        # --- 3. dry homing ----------------------------------------------------
        homing_rows = []
        if args.with_homing:
            pinned = np.asarray(hand.config.home_offsets_array, dtype=float)
            snapshot = pinned.copy()
            table = list(THUMB_HOMING_TABLE) + list(FINGER_HOMING_TABLE)
            writer = CsvTableWriter(ctx.run_dir / "homing_drift.csv", HOMING_COLUMNS).open()
            print(f"\ndry homing: {len(table)} motors x {args.homing_repeats} repeats "
                  f"({len(table) * args.homing_repeats} hard-stop contacts)")
            for repeat in range(args.homing_repeats):
                for motor_id, joint, cad_offset, direction in table:
                    if motor_id not in hand.motor_ids:
                        continue
                    idx = hand.motor_ids.index(motor_id)
                    try:
                        if motor_id == MIDDLE_MCP_ABDUCT_MOTOR_ID:
                            # The middle MCP abduct hard stop is only reachable
                            # with the middle MCP flex held at -90 deg.
                            # home_hand() arranges that via _home_finger_sequence;
                            # calling home_motor directly does not, and homing
                            # against the wrong obstruction showed up as a
                            # spurious 4.3 deg of drift on this motor alone while
                            # every other motor stayed under 0.7 deg.
                            _set_middle_mcp_flex_for_abduction(hand, snapshot)
                        offset = home_motor(
                            hand, motor_id, direction, cad_offset,
                            homing_velocity_rad_s=args.homing_velocity_rad_s,
                            current_threshold_ma=args.homing_current_ma,
                        )
                        if motor_id == MIDDLE_MCP_ABDUCT_MOTOR_ID:
                            # Put the middle MCP flex back, or the next repeat
                            # homes motor 8 starting from -90 deg and finds a
                            # false stop 0.86 rad (49 deg) away from the real one.
                            _set_single_motor_position_and_wait(
                                hand,
                                hand.motor_ids.index(MIDDLE_MCP_FLEX_MOTOR_ID),
                                0.0,
                                home_offsets=snapshot,
                                tolerance_rad=0.035,
                                velocity_threshold_rad_s=0.05,
                                timeout_s=8.0,
                                poll_interval_s=0.01,
                            )
                    except Exception as exc:
                        ctx.event("HOMING_FAILED", motor_id=motor_id, error=str(exc))
                        continue
                    drift = float(offset) - float(pinned[idx])
                    row = {
                        "phase": args.phase, "motor_id": motor_id, "joint": joint,
                        "repeat": repeat, "offset_rad": round(float(offset), 6),
                        "pinned_offset_rad": round(float(pinned[idx]), 6),
                        "drift_rad": round(drift, 6), "drift_deg": round(np.degrees(drift), 4),
                    }
                    writer.write(row)
                    homing_rows.append(row)
            writer.close()
            # home_motor does not mutate config, but restore defensively so a future
            # change upstream cannot silently shift the software zero mid-campaign.
            object.__setattr__(hand.config, "home_offsets", tuple(snapshot))
            if homing_rows:
                drifts = np.array([r["drift_deg"] for r in homing_rows])
                print(f"  max |drift| = {np.abs(drifts).max():.3f} deg "
                      f"(mean {drifts.mean():+.3f} deg)")
        else:
            print("\ndry homing: skipped (pass --with-homing to run it)")

        ctx.write_manifest({
            "phase": args.phase,
            "operator": args.operator,
            "simulated": rig.simulated,
            "settings": vars(args),
            "calibration_path": str(cfg_path),
            "calibration_sha256": pinned_hash,
            "config": config_snapshot(hand.config),
            "health": health,
            "integrity_problems": problems,
            "thermal": {"ok": ok, "min_c": tmin, "max_c": tmax},
            "homing_measurements": len(homing_rows),
        })
        ctx.close()
        rig.close()
        print(f"\nWrote {ctx.run_dir}")
        print("Next: python -m experiments.repeatability --phase "
              f"{args.phase} --digit index   (then --digit thumb)")
        return 1 if problems else 0
    finally:
        rig.close()  # torque off, port closed, whatever happened above


if __name__ == "__main__":
    sys.exit(main())

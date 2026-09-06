"""Measure the achievable sync-read rate. Run this first on bench day.

The impact capture cannot be sized until this number is known: a pendulum
strike transient lasts roughly 10-50 ms, so a 200 Hz loop resolves it with a
handful of samples while a 1 kHz loop resolves it properly.

Two levers are worth measuring, and the second is counter-intuitive:

* **Return Delay Time (address 9)** defaults to 250 counts = 500 us of dead time
  per reply. Writing 0 is usually the single biggest win. It lives in EEPROM, so
  torque must be off.
* **Motor count.** A smaller read is not always faster. The FTDI adapter's
  latency timer (1 ms unless the udev rule from ``setup_dynamixel_latency.sh``
  is installed) only short-circuits once a reply fills its buffer, so a 3-motor
  reply can sit out the full timer while a 13-motor reply does not. If the
  numbers show that, read all 13 during the impact test and get four times the
  data for free.

Usage::

    python -m experiments.bench.measure_read_rate --samples 2000
    python -m experiments.bench.measure_read_rate --set-return-delay-us 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from midas_hand_api.actuators import control_table as ct
from midas_hand_api.actuators.dynamixel_client import DynamixelReader

from experiments.common.hardware import build_rig
from experiments.common.runctx import RunContext
from experiments.common.telemetry import CsvTableWriter

COLUMNS = [
    "label", "n_motors", "fields", "samples",
    "mean_hz", "median_hz", "p50_ms", "p99_ms", "max_ms",
    "read_failures", "stale_returns",
]

POS_VEL_CUR_FIELDS = (
    (ct.ADDR_PRESENT_CURRENT, ct.LEN_PRESENT_CURRENT, 2),
    (ct.ADDR_PRESENT_VELOCITY, ct.LEN_PRESENT_VELOCITY, 4),
    (ct.ADDR_PRESENT_POSITION, ct.LEN_PRESENT_POSITION, 4),
)


def time_reads(call: Callable[[], object], samples: int) -> dict:
    call()  # prime, so the first period is not a cold start
    periods: List[float] = []
    last = time.perf_counter()
    for _ in range(samples):
        call()
        now = time.perf_counter()
        periods.append(now - last)
        last = now
    arr = np.asarray(periods)
    return {
        "samples": int(arr.size),
        "mean_hz": round(float(1.0 / arr.mean()), 1),
        "median_hz": round(float(1.0 / np.median(arr)), 1),
        "p50_ms": round(float(np.median(arr) * 1000), 4),
        "p99_ms": round(float(np.percentile(arr, 99) * 1000), 4),
        "max_ms": round(float(arr.max() * 1000), 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--set-return-delay-us", type=float, default=None,
        help="Write Return Delay Time in microseconds before measuring "
             "(EEPROM; torque is disabled first).",
    )
    parser.add_argument(
        "--subset", default="4,5,6",
        help="Comma-separated motor IDs for the subset comparison (the impact "
             "test reads only the struck finger).",
    )
    args = parser.parse_args(argv)

    rig = build_rig(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
    # bring_up() enables torque, so every path out of here must disable it.
    try:
        ctx = RunContext("read_rate", **({"root": Path(args.out_dir)} if args.out_dir else {}))
        hand = rig.hand
        hand.configure(enable_torque=False)

        if args.set_return_delay_us is not None:
            hand.disable_torque()
            hand.set_return_delay_time_us(args.set_return_delay_us)
            print(f"Return Delay Time set to {args.set_return_delay_us} us")

        writer = CsvTableWriter(ctx.run_dir / "read_rate.csv", COLUMNS).open()
        stats = hand.comm_stats()

        cases: List[tuple] = [
            ("full_hand_pos_vel_cur", len(hand.motor_ids), "pos_vel_cur", hand.read_pos_vel_cur),
            ("full_hand_pos", len(hand.motor_ids), "pos", hand.read_pos),
            ("full_hand_volt_temp", len(hand.motor_ids), "volt_temp", hand.read_volt_temp),
        ]

        subset_ids = [int(v) for v in args.subset.split(",") if v.strip()]
        if not rig.simulated and subset_ids:
            # A subset needs its own sync reader; the client's built-ins cover all 13.
            subset_reader = DynamixelReader(
                hand.dxl_client, subset_ids, ct.ADDR_PRESENT_CURRENT, ct.LEN_PRESENT_POS_VEL_CUR
            )
            cases.append(
                (
                    f"subset_{len(subset_ids)}_pos_vel_cur",
                    len(subset_ids),
                    "pos_vel_cur",
                    lambda: subset_reader.read_fields(POS_VEL_CUR_FIELDS, retries=0),
                )
            )
        elif rig.simulated:
            print("(dry run: skipping the subset comparison, which needs real bus timing)")

        header = f"{'case':>26} {'motors':>6} {'mean Hz':>9} {'p50 ms':>8} {'p99 ms':>8} {'fails':>6}"
        print(header)
        print("-" * len(header))
        for label, n_motors, fields, call in cases:
            stats.reset()
            result = time_reads(call, args.samples)
            row = {
                "label": label, "n_motors": n_motors, "fields": fields,
                "read_failures": stats.read_failures, "stale_returns": stats.stale_returns,
                **result,
            }
            writer.write(row)
            print(f"{label:>26} {n_motors:>6} {row['mean_hz']:>9.1f} "
                  f"{row['p50_ms']:>8.3f} {row['p99_ms']:>8.3f} {row['read_failures']:>6}")

        writer.close()
        ctx.write_manifest({"settings": vars(args), "simulated": rig.simulated})
        ctx.close()
        rig.close()
        print(f"\nWrote {ctx.run_dir / 'read_rate.csv'}")
        print("Size the impact ring buffer from the p99 period, not the mean:")
        print("  --capture-hz should be about 1/p99, so no sample is missed at the worst case.")
        return 0
    finally:
        rig.close()  # torque off, port closed, whatever happened above


if __name__ == "__main__":
    sys.exit(main())

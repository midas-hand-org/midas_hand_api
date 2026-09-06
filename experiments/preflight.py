"""Automated gate for the pre-run checklist in ``experiments/docs/SOP_endurance.md`` section 4.

The checklist is 14 items long and every one of them exists because something
once went wrong. Left as prose it is read at 8 a.m. on bench day by somebody who
has already read it twenty times, and the item that gets skipped is never the
cheap one: a 16 ms USB latency timer silently caps the control loop near
62.5 Hz, an unnoticed re-home moves the software zero and voids every
before/after comparison in the paper, and a wrapped tactile baseline turns an
untouched pad into a full-scale 25.5 N reading. Each of those costs twelve hours
and cannot be recovered in analysis.

So this module runs the nine checklist items a machine can check -- twelve rows,
because item 7 splits into enumeration and baseline, and two guards the
checklist leaves implicit ride along -- and prints the rest as a short list,
loudly, at the end. A checklist that quietly omits its manual items is worse
than no checklist: it converts "I have not verified this" into "the tool said
PASS". For the same reason a SKIP is named next to the verdict and never
silently counted as a pass.

Every row carries the SOP item it gates, from :data:`CHECK_IDS`, so "item 7
FAIL" sends the operator to the right line of the checklist.

What it deliberately does *not* do:

* **It does not recalibrate the tactile sensors.** The runner does that once at
  bring-up (SOP section 8). Re-zeroing here would mask the wrapped baseline the
  open-hand check exists to find.
* **It does not enable the unsigned-Fz wrap guard.** With the guard on, a
  wrapped taxel folds to a plausible -0.1 N and the fault becomes invisible;
  with it off, wrap shows up as the +25.5 N it really is.
* **It does not move the hand.** The mechanical-range check is arithmetic
  against the URDF limits, not a trial excursion.

Exit status is 0 when nothing failed, 1 when a check failed (or, under
``--strict``, when anything warned, or when the operator interrupted the run),
and 2 when the tool could not even open a run directory to report into.

Usage::

    python -m experiments.preflight --dry-run
    python -m experiments.preflight --operator amz --tactile-baseline-s 60
    python -m experiments.preflight --strict --min-free-gb 40
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from midas_hand_api import DEFAULT_CONFIG_PATH
from midas_hand_api.actuators import control_table as ct

from experiments.common import poses
from experiments.common.hardware import Rig, build_rig, bring_up, measure_loop_rate
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.safety import HW_ERROR_NAMES
from experiments.common.telemetry import CsvTableWriter

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

#: Where the FTDI driver exposes the per-tty latency timer.
SYSFS_USB_SERIAL = "/sys/bus/usb-serial/devices"

CHECK_COLUMNS = ["sop_item", "key", "name", "status", "detail"]

#: ``key -> (SOP item, table name)`` for every row this tool can produce, in the
#: order the table prints them.
#:
#: One table rather than a literal in each check because the SOP item number is
#: the whole point of the output: an operator reads "item 7 FAIL" and turns to
#: item 7 of the checklist. When each check carried its own copy, and
#: :func:`guard` carried a second copy for the crash path, the two could drift
#: and nothing would say so. ``"-"`` marks a row the checklist does not number.
CHECK_IDS: Dict[str, Tuple[str, str]] = {
    "bring_up": ("-", "Bring-up"),
    "calibration": ("1", "Calibration hash"),
    "roll_call": ("2", "Motor roll call"),
    "hw_errors": ("3", "Hardware error status"),
    "registers": ("4", "Torque + gains readback"),
    "latency": ("5", "USB latency timer"),
    "voltage": ("6", "Bus voltage"),
    "tactile_stream": ("7", "Tactile enumeration"),
    "tactile_baseline": ("7", "Tactile open-hand baseline"),
    "thermal": ("10", "Thermal band"),
    "disk": ("12", "Disk space"),
    # Not numbered by the checklist: the mechanical range is a guard the SOP
    # leaves implicit, and the read rate is the observable consequence of item 5.
    "poses": ("-", "Mechanical range"),
    "read_rate": ("-", "Read-rate sanity"),
    "interrupted": ("-", "Interrupted"),
}

#: Items only a human can sign off. Printed after the table, every run.
MANUAL_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("7", "tactile recalibrate() run exactly once, nothing touching the pads. "
          "The runner does this at bring-up; do not repeat it during or after the run."),
    ("8", "baseline health_check and repeatability runs complete and archived."),
    ("9", "object compliance measured before the run: 3 scribed sites, 5 repeats, "
          "100 g preload then 500 g on a 10 mm hemispherical indenter, read at 5 s and 30 s."),
    ("9", "object and fingertips IPA-cleaned, macro-photographed, object mass recorded to 0.1 g."),
    ("11", "camera position taped and marked; focus, exposure and white balance on MANUAL; "
           "both ArUco fiducials in frame; >= 12 h of storage and mains power."),
    ("12", "logger verified for 60 s: a dry run of the runner produced non-empty "
           "cycles.csv and stream_*.csv, not just an empty run directory."),
    ("13", "host suspend, screen blanking and automatic updates disabled (systemd-inhibit)."),
    ("14", "300-cycle rehearsal completed, cycle counter reset, real run started "
           "without touching anything afterwards."),
)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class Check:
    """One checklist line: what it maps to in the SOP, and how it went."""

    sop: str
    key: str
    name: str
    status: str
    detail: str
    data: Dict[str, Any] = field(default_factory=dict)

    def row(self) -> Dict[str, Any]:
        return {
            "sop_item": self.sop,
            "key": self.key,
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
        }


def result(key: str, status: str, detail: str, data: Optional[Dict[str, Any]] = None) -> Check:
    """Build one row, taking its SOP item and display name from :data:`CHECK_IDS`."""

    sop, name = CHECK_IDS[key]
    return Check(sop, key, name, status, detail, data if data is not None else {})


def guard(key: str, fn: Callable[[], Check]) -> Check:
    """Run one check, converting an unexpected exception into a FAIL row.

    A raised check is still information about the rig, so it must not take the
    other eleven down with it.
    """

    try:
        return fn()
    except Exception as exc:  # catching everything is the point
        return result(key, FAIL, f"check raised {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# 1. Calibration hash
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_calibration(config_path: Path, baseline_path: Path, *, simulated: bool) -> Check:
    """Compare the live calibration against the hash pinned at campaign start.

    Re-homing mid-campaign moves the software zero, so a baseline health check
    and a post-endurance one stop being measurements of the same quantity. The
    hash is the cheapest possible witness that nobody did.
    """

    key = "calibration"
    data: Dict[str, Any] = {"config_path": str(config_path), "baseline_path": str(baseline_path)}
    if not config_path.exists():
        reason = (
            f"no calibration file at {config_path}; code defaults would be used, so "
            "there is no pinned zero to compare against"
        )
        # A dry run legitimately has no hand and may have no saved calibration.
        return result(key, SKIP if simulated else FAIL, reason, data)

    digest = sha256_file(config_path)
    data["sha256"] = digest
    if not baseline_path.exists():
        return result(
            key, WARN,
            f"{digest[:16]}... is not pinned: {baseline_path} does not exist. Pin it now with "
            f"'sha256sum {config_path} > {baseline_path}' so a later re-home is detectable.",
            data,
        )

    tokens = baseline_path.read_text(encoding="utf-8").split()
    if not tokens:
        return result(key, FAIL, f"{baseline_path} is empty; the baseline hash is lost", data)
    pinned = tokens[0].strip().lower()
    data["baseline_sha256"] = pinned
    if pinned != digest:
        return result(
            key, FAIL,
            f"calibration changed since it was pinned (now {digest[:16]}..., pinned {pinned[:16]}...). "
            "The hand has been re-homed or reconfigured; before/after comparisons against the "
            "existing baseline are not valid.",
            data,
        )
    return result(key, PASS, f"matches pinned baseline {digest[:16]}...", data)


# ---------------------------------------------------------------------------
# 2-4. Bus integrity
# ---------------------------------------------------------------------------


def check_roll_call(hand) -> Check:
    """Every configured motor answers, and answers as the model we think it is."""

    key = "roll_call"
    expected = [int(m) for m in hand.motor_ids]
    pings = {int(k): int(v) for k, v in hand.ping().items()}
    mismatches = {int(k): int(v) for k, v in hand.verify_models().items()}
    missing = [m for m in expected if m not in pings]
    data = {"expected": expected, "responded": sorted(pings), "model_mismatches": mismatches}
    if missing:
        return result(key, FAIL,
                      f"{len(pings)}/{len(expected)} responded; missing {missing}", data)
    if mismatches:
        listed = ", ".join(f"id {m} reports model {v}" for m, v in sorted(mismatches.items()))
        return result(key, FAIL, f"all {len(expected)} responded but {listed}", data)
    return result(key, PASS, f"all {len(expected)} motors responded, models match", data)


#: Every bit :data:`HW_ERROR_NAMES` knows how to name. The bits are disjoint
#: powers of two, so summing the keys is the same as OR-ing them.
KNOWN_HW_ERROR_BITS = sum(HW_ERROR_NAMES)


def describe_hw_error(bits: int) -> str:
    """Name the flagged bits, and say so when some bit has no name.

    Reporting only the bits we recognise would quietly drop the rest, and an
    unrecognised bit on a latched motor is exactly the case worth seeing.
    """

    flagged = [n for bit, n in HW_ERROR_NAMES.items() if bits & bit]
    unnamed = bits & ~KNOWN_HW_ERROR_BITS
    if unnamed:
        flagged.append(f"unknown bits 0x{unnamed:02x}")
    return "+".join(flagged) if flagged else "no bits set"


def check_hardware_errors(hand) -> Check:
    """Hardware Error Status(70) must be zero on every motor before we start.

    A latched bit from a previous session is a motor that has already been in
    trouble, and it survives a power cycle of the host but not of the bus.
    """

    key = "hw_errors"
    status = {int(k): int(v) for k, v in hand.read_hardware_error_status().items()}
    bad = {m: v for m, v in status.items() if v}
    data = {"status": status}
    if bad:
        listed = ", ".join(f"id {m} 0x{v:02x} ({describe_hw_error(v)})" for m, v in sorted(bad.items()))
        return result(key, FAIL, f"{len(bad)} motor(s) latched: {listed}", data)
    return result(key, PASS, f"all {len(status)} zero", data)


def read_register(hand, address: int, size: int) -> Dict[int, Optional[int]]:
    """Read a 1- or 2-byte register from every motor, little-endian.

    ``read_byte_data`` is the only register accessor both the real client and
    the simulator implement, so a 2-byte register is assembled from two
    single-byte reads. Preflight runs once, so the extra round trips are free.
    A motor that did not answer maps to ``None`` rather than to a stale value.
    """

    parts = [hand.dxl_client.read_byte_data(hand.motor_ids, address + offset) for offset in range(size)]
    values: Dict[int, Optional[int]] = {}
    for motor_id in hand.motor_ids:
        motor_id = int(motor_id)
        if any(motor_id not in part for part in parts):
            values[motor_id] = None
            continue
        values[motor_id] = sum(int(part[motor_id]) << (8 * i) for i, part in enumerate(parts))
    return values


def check_registers(hand, *, simulated: bool) -> Check:
    """Read back torque enable, goal current and the position gains.

    These are not incidental settings, they *are* the experimental condition the
    manifest will claim. ``configure()`` writes them with a sync write, which is
    unacknowledged: if one motor missed the packet it runs the run at factory
    gains and nothing says so. Reading them back is the only proof they landed.
    """

    key = "registers"
    config = hand.config
    # (address, length, label, expected, modelled by the simulator)
    registers = (
        (ct.ADDR_TORQUE_ENABLE, ct.LEN_TORQUE_ENABLE, "torque", 1, True),
        (ct.ADDR_GOAL_CURRENT, ct.LEN_GOAL_CURRENT, "goal current", int(config.goal_current_limit), False),
        (ct.ADDR_POSITION_D_GAIN, ct.LEN_GAIN, "D", int(config.position_d_gain), False),
        (ct.ADDR_POSITION_I_GAIN, ct.LEN_GAIN, "I", int(config.position_i_gain), False),
        (ct.ADDR_POSITION_P_GAIN, ct.LEN_GAIN, "P", int(config.position_p_gain), False),
    )

    data: Dict[str, Any] = {"expected": {}, "readback": {}}
    problems: List[str] = []
    skipped: List[str] = []
    for address, size, label, expected, sim_modelled in registers:
        values = read_register(hand, address, size)
        data["expected"][label] = expected
        data["readback"][label] = dict(values)
        if simulated and not sim_modelled:
            # SimDynamixelClient.read_byte_data answers 0 for everything except
            # torque enable and hardware error, so comparing here would report a
            # fault in the double rather than in the hand.
            skipped.append(label)
            continue
        wrong = {m: v for m, v in values.items() if v != expected}
        if wrong:
            # One bad sync write usually misses every motor, so show a few and
            # keep the table readable; the manifest carries the full readback.
            listed = sorted(wrong.items())[:4]
            shown = ", ".join(f"id {m}={'no reply' if v is None else v}" for m, v in listed)
            if len(wrong) > len(listed):
                shown += f", +{len(wrong) - len(listed)} more"
            problems.append(f"{label} (addr {address}) expected {expected} but read {shown}")

    summary = ", ".join(f"{label}={expected}" for _a, _s, label, expected, _m in registers)
    if problems:
        return result(key, FAIL, "; ".join(problems), data)
    if skipped:
        return result(key, SKIP,
                      f"torque enable = 1 on all {len(hand.motor_ids)}; "
                      f"{', '.join(skipped)} not modelled by the simulator (needs the real bus)", data)
    return result(key, PASS, f"all {len(hand.motor_ids)} motors report {summary}", data)


# ---------------------------------------------------------------------------
# 5. USB latency timer
# ---------------------------------------------------------------------------


def check_latency_timer(port: Optional[str], *, max_ms: int, sysfs_root: Path, simulated: bool) -> Check:
    """The FTDI latency timer must be 1 ms.

    At the 16 ms default the adapter holds a short reply until its timer expires,
    so the control loop caps near 62.5 Hz with no error anywhere. Every rate in
    the paper would then be a property of a USB driver setting.
    """

    key = "latency"
    if simulated:
        return result(key, SKIP, "dry run: the simulated bus has no serial port")
    if not port:
        return result(key, SKIP, "hand port unknown; cannot resolve a tty")

    tty = Path(port).resolve().name  # /dev/serial/by-id/... is a symlink to the tty
    path = Path(sysfs_root) / tty / "latency_timer"
    data = {"port": str(port), "tty": tty, "path": str(path)}
    if not path.exists():
        return result(key, SKIP,
                      f"{path} does not exist; {tty} is not an FTDI usb-serial device "
                      "(a CDC-ACM adapter has no latency timer to set)", data)
    try:
        value_ms = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        return result(key, WARN, f"could not read {path}: {exc}", data)

    data["latency_timer_ms"] = value_ms
    if value_ms > max_ms:
        return result(key, FAIL,
                      f"{value_ms} ms > {max_ms} ms, which caps the loop near "
                      f"{1000.0 / max(value_ms, 1):.1f} Hz. Fix with ./setup_dynamixel_latency.sh "
                      f"(or: echo {max_ms} | sudo tee {path}) and re-run.", data)
    return result(key, PASS, f"{value_ms} ms on {tty}", data)


# ---------------------------------------------------------------------------
# 6-7. Electrical and thermal condition
# ---------------------------------------------------------------------------


def check_voltage(hand, *, fail_min: float, fail_max: float, warn_min: float, warn_max: float) -> Check:
    """Bus voltage at the hand. Droop under load is a supply the run will outlast.

    SOP item 6 asks for +-0.2 V of nominal *under load*; preflight reads an idle
    bus, where a marginal supply still looks fine, so the default band here is
    the wider +-0.5 V of the abort criteria. Tighten it with ``--volt-warn-*``
    if you are reading during a rehearsal rather than at rest.
    """

    key = "voltage"
    volts = np.asarray(hand.read_voltage(), dtype=float)
    lo, hi = float(volts.min()), float(volts.max())
    data = {"min_v": round(lo, 2), "max_v": round(hi, 2),
            "per_motor_v": [round(float(v), 2) for v in volts]}
    span = f"{lo:.1f}-{hi:.1f} V"
    if lo < fail_min or hi > fail_max:
        return result(key, FAIL,
                      f"{span} outside {fail_min:.1f}-{fail_max:.1f} V; check the supply and the "
                      "connector at the hand, not at the PSU", data)
    if lo < warn_min or hi > warn_max:
        return result(key, WARN,
                      f"{span} outside the nominal {warn_min:.1f}-{warn_max:.1f} V band", data)
    return result(key, PASS, f"{span} at rest (SOP item 6 wants this under load too)", data)


def check_thermal(hand, *, target_c: float, tolerance_c: float) -> Check:
    """Start from the same thermal state every time.

    Actuator friction and controller behaviour both move with temperature, so a
    cold start compared against a warm one is confounded before the first cycle.
    This warns rather than fails because conditioning the hand is a wait, not a
    repair; ``--strict`` promotes it for the real run.
    """

    key = "thermal"
    temps = np.asarray(hand.read_temperature(), dtype=float)
    lo, hi = float(temps.min()), float(temps.max())
    band_lo, band_hi = target_c - tolerance_c, target_c + tolerance_c
    data = {"min_c": lo, "max_c": hi, "band_c": [band_lo, band_hi],
            "per_motor_c": [float(t) for t in temps]}
    span = f"{lo:.0f}-{hi:.0f} C"
    if lo < band_lo or hi > band_hi:
        return result(key, WARN,
                      f"{span} outside the {band_lo:.0f}-{band_hi:.0f} C reference band; "
                      "let the hand settle, or report the start temperature in the paper", data)
    return result(key, PASS, f"{span} inside {band_lo:.0f}-{band_hi:.0f} C", data)


# ---------------------------------------------------------------------------
# 8-9. Tactile
# ---------------------------------------------------------------------------


def check_tactile_stream(rig: Rig, *, expected: Sequence[str], seconds: float,
                         interval_s: float, max_age_s: float, error: Optional[str],
                         first_frame_attempts: int = 20,
                         should_stop: Optional[Callable[[], bool]] = None) -> Check:
    """All four pads enumerate and the frame sequence actually advances.

    ``is_connected`` is not enough: the publisher keeps re-serving the last
    frame after the reader thread dies, so a stalled stream still reads as live
    and would quietly freeze the tactile channel for twelve hours.
    """

    key = "tactile_stream"
    if error:
        return result(key, FAIL, f"sensor did not come up: {error}")
    sensor = rig.tactile
    if sensor is None:
        return result(key, SKIP, "tactile checks disabled (--skip-tactile)")

    # connect() starts the reader thread and returns; read_tactile_fz() raises
    # until the first frame is decoded. Failing on that would report a healthy
    # board as dead purely because we asked a few milliseconds too early.
    for attempt in range(first_frame_attempts):
        try:
            fz = sensor.read_tactile_fz()
            break
        except Exception as exc:
            if attempt == first_frame_attempts - 1:
                return result(key, FAIL,
                              f"no frame after {first_frame_attempts} attempts over "
                              f"{first_frame_attempts * interval_s:.1f} s: "
                              f"{type(exc).__name__}: {exc}")
            rig.clock.sleep(interval_s)
    present = sorted(fz)
    missing = [f for f in expected if f not in fz]
    taxels = {f: int(np.asarray(v).size) for f, v in fz.items()}
    data = {"fingers": present, "taxels": taxels}
    if missing:
        return result(key, FAIL,
                      f"only {present} enumerated; missing {missing}. Check the ribbon seating "
                      "before anything else.", data)

    seq0 = int(sensor.frame_seq)
    start = rig.clock.monotonic()
    stalls = 0
    polls = 0
    while rig.clock.monotonic() - start < seconds and not (should_stop and should_stop()):
        rig.clock.sleep(interval_s)
        sensor.read_tactile_fz()
        polls += 1
        if not sensor.is_streaming(max_age_s=max_age_s):
            stalls += 1
    elapsed = max(rig.clock.monotonic() - start, 1e-9)
    frames = int(sensor.frame_seq) - seq0
    data.update({"frames": frames, "seconds": round(elapsed, 3), "stalls": stalls,
                 "frame_rate_hz": round(frames / elapsed, 1)})

    counts = ", ".join(f"{f}:{taxels[f]}" for f in expected)
    if should_stop and should_stop():
        return result(key, FAIL, f"{counts}; interrupted after {elapsed:.1f} s", data)
    if frames <= 0:
        return result(key, FAIL,
                      f"all {len(expected)} pads enumerate ({counts}) but frame_seq did not move "
                      f"in {elapsed:.1f} s: the reader thread is stopped "
                      f"({sensor.last_error or 'no error reported'})", data)
    if stalls:
        return result(key, WARN,
                      f"{counts}; +{frames} frames in {elapsed:.1f} s but is_streaming() was false "
                      f"on {stalls}/{polls} polls", data)
    # The fake sensor advances frame_seq on read, so in a dry run this number is
    # the poll rate and says nothing about a board.
    rate = "" if rig.simulated else f" ({frames / elapsed:.0f} Hz)"
    return result(key, PASS,
                  f"{counts} taxels; +{frames} frames in {elapsed:.1f} s{rate}"
                  f"{'  (simulated: frame_seq follows the poll rate)' if rig.simulated else ''}",
                  data)


def check_tactile_baseline(rig: Rig, *, seconds: float, interval_s: float,
                           fz_min_n: float, fz_max_n: float, wrap_threshold_n: float,
                           error: Optional[str],
                           should_stop: Optional[Callable[[], bool]] = None) -> Check:
    """Open-hand baseline: nothing touching the pads, so nothing should read force.

    The wrap count is the one that matters. With ``signed_z=False`` a taxel whose
    baseline drifts one LSB negative transmits 0xFF, which decodes to +25.5 N --
    a full-scale spike from an untouched pad. The sensor is opened here with the
    wrap guard *off* precisely so that fault is visible rather than folded back
    to a plausible -0.1 N.
    """

    key = "tactile_baseline"
    if error:
        return result(key, FAIL, f"sensor did not come up: {error}")
    sensor = rig.tactile
    if sensor is None:
        return result(key, SKIP, "tactile checks disabled (--skip-tactile)")

    lows: Dict[str, float] = {}
    highs: Dict[str, float] = {}
    wrapped: Dict[str, int] = {}
    unusable: Dict[str, int] = {}
    frames = 0
    start = rig.clock.monotonic()
    while rig.clock.monotonic() - start < seconds and not (should_stop and should_stop()):
        for finger, values in sensor.read_tactile_fz().items():
            arr = np.asarray(values, dtype=float)
            # NaN and inf have to be dropped before min/max, because min(inf, nan)
            # is inf: a pad that decoded to nothing would otherwise contribute no
            # extreme at all and the check would PASS on a dead channel.
            finite = arr[np.isfinite(arr)]
            unusable[finger] = unusable.get(finger, 0) + int(arr.size - finite.size)
            if finite.size:
                lows[finger] = min(lows.get(finger, float("inf")), float(finite.min()))
                highs[finger] = max(highs.get(finger, float("-inf")), float(finite.max()))
            wrapped[finger] = wrapped.get(finger, 0) + int(
                np.count_nonzero(finite > wrap_threshold_n))
        frames += 1
        rig.clock.sleep(interval_s)

    elapsed = rig.clock.monotonic() - start
    if should_stop and should_stop():
        return result(key, FAIL, f"interrupted after {frames} frames ({elapsed:.1f} s)")
    if not frames:
        return result(key, FAIL, f"no frames read in {seconds:.1f} s")
    if not lows:
        return result(key, FAIL,
                      f"{frames} frames read but not one finite Fz value "
                      f"(pads seen: {sorted(unusable) or 'none at all'}); the board is "
                      "streaming frames that do not decode")

    lo, hi = min(lows.values()), max(highs.values())
    total_wrapped = sum(wrapped.values())
    total_unusable = sum(unusable.values())
    data = {"frames": frames, "seconds": round(elapsed, 3),
            "min_n": round(lo, 3), "max_n": round(hi, 3),
            "per_finger_min_n": {f: round(v, 3) for f, v in lows.items()},
            "per_finger_max_n": {f: round(v, 3) for f, v in highs.items()},
            "wrapped": {f: int(v) for f, v in wrapped.items()},
            "non_finite": {f: int(v) for f, v in unusable.items()},
            "wrap_threshold_n": wrap_threshold_n}
    span = f"Fz in [{lo:+.2f}, {hi:+.2f}] N over {frames} frames"

    if total_unusable:
        offenders = ", ".join(f"{f}:{c}" for f, c in sorted(unusable.items()) if c)
        return result(key, FAIL,
                      f"{span}, but only after dropping {total_unusable} non-finite reading(s) "
                      f"({offenders}). A pad that decodes to NaN is a dead channel, not a quiet "
                      "one, and min/max would otherwise skip straight past it.", data)
    if total_wrapped:
        offenders = ", ".join(f"{f}:{n}" for f, n in sorted(wrapped.items()) if n)
        return result(key, FAIL,
                      f"{total_wrapped} reading(s) above {wrap_threshold_n:.0f} N on an untouched "
                      f"pad ({offenders}). That is the unsigned-Fz wrap: recalibrate with nothing "
                      "touching the pads and re-run this check.", data)
    if lo < fz_min_n or hi > fz_max_n:
        worst = min(lows, key=lambda f: lows[f]) if lo < fz_min_n else max(highs, key=lambda f: highs[f])
        return result(key, FAIL,
                      f"{span}, outside [{fz_min_n:+.2f}, {fz_max_n:+.2f}] N (worst pad: {worst}). "
                      "Something is touching a pad, or the zero is stale.", data)
    note = "" if seconds >= 60.0 else "  (SOP item 7 asks for 60 s: --tactile-baseline-s 60)"
    return result(key, PASS, f"{span}, 0 wrapped{note}", data)


# ---------------------------------------------------------------------------
# 10-12. Poses, disk, loop rate
# ---------------------------------------------------------------------------


def check_mechanical_range(grasp_depth: float) -> Check:
    """The commanded poses stay inside the URDF mechanical range.

    A saved calibration usually carries joint limits of +-pi, i.e. wide open, so
    ``set_positions(clip=True)`` will happily drive a joint into its hard stop
    and call it clipping. The URDF limits are the real range.
    """

    key = "poses"
    grasp = poses.grasp_pose(grasp_depth)
    violations = poses.check_within_mechanical_limits(grasp, f"grasp(depth={grasp_depth:g})")
    violations += poses.check_within_mechanical_limits(poses.open_pose(), "open")
    data = {"grasp_depth": grasp_depth, "violations": violations}
    if violations:
        return result(key, FAIL, "; ".join(violations), data)
    return result(key, PASS,
                  f"grasp(depth={grasp_depth:g}) and open poses inside the URDF limits", data)


def check_disk_space(ctx: RunContext, *, min_gb: float, duration_h: float, gb_per_hour: float) -> Check:
    """Free space where the logs go, not where the code lives."""

    key = "disk"
    free_gb = ctx.free_gb()
    needed = max(min_gb, duration_h * gb_per_hour)
    data = {"free_gb": round(free_gb, 1), "required_gb": round(needed, 1), "run_dir": str(ctx.run_dir)}
    if free_gb < needed:
        return result(key, FAIL,
                      f"{free_gb:.1f} GB free at {ctx.run_dir.parent}, need {needed:.1f} GB for "
                      f"{duration_h:g} h; the run aborts itself at 2 GB", data)
    return result(key, PASS, f"{free_gb:.1f} GB free at {ctx.run_dir.parent}", data)


def check_read_rate(rig: Rig, *, samples: int, floor_hz: float) -> Check:
    """Achieved sync-read rate, which sets what the logs can resolve."""

    # Not one of the SOP's numbered items: it is the observable consequence of
    # item 5, and the number the impact capture rate has to be sized from.
    key = "read_rate"
    stats = measure_loop_rate(rig, samples=samples)
    data = {k: (round(float(v), 2) if isinstance(v, float) else v) for k, v in stats.items()}
    mean_hz = float(stats["mean_hz"])
    span = (f"{mean_hz:.0f} Hz mean, {float(stats['median_hz']):.0f} Hz median, "
            f"p99 period {float(stats['p99_period_ms']):.1f} ms over {samples} reads")
    if rig.simulated:
        return result(key, SKIP,
                      f"dry run: {span}, but with no serial link this times Python, not the bus", data)
    if mean_hz < floor_hz:
        return result(key, WARN,
                      f"{span}, below the {floor_hz:.0f} Hz floor. Check the latency timer and "
                      "Return Delay Time; see experiments/bench/measure_read_rate.py", data)
    return result(key, PASS, span, data)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_preflight_rig(args) -> Tuple[Rig, Optional[str]]:
    """Build the rig, degrading to no-tactile if only the pads fail to come up.

    A dead Paxini board must not stop the other eleven checks from reporting:
    the point of preflight is to hand back the whole list of what is wrong, not
    the first thing that raised.
    """

    kwargs = dict(dry_run=args.dry_run, hand_port=args.hand_port, config_path=args.config)
    if args.skip_tactile:
        return build_rig(need_tactile=False, **kwargs), None
    try:
        # fz_wrap_threshold_n is deliberately left unset: see check_tactile_baseline.
        return build_rig(need_tactile=True, tactile_port=args.tactile_port, **kwargs), None
    except Exception as exc:  # report the pads as dead, then carry on without them
        return build_rig(need_tactile=False, **kwargs), f"{type(exc).__name__}: {exc}"


def open_run_context(args, *, attempts: int = 20) -> RunContext:
    """Open the run directory, retrying a name collision.

    ``RunContext`` names the directory by the second, and preflight is the one
    tool an operator runs twice in a row -- fix the latency timer, run it again.
    Two runs inside the same second would otherwise abort with a bare
    ``FileExistsError`` traceback, which reads as "the checklist is broken".
    """

    kwargs: Dict[str, Any] = {"tag": args.tag}
    if args.out_dir:
        kwargs["root"] = Path(args.out_dir)
    for attempt in range(attempts):
        try:
            return RunContext("preflight", **kwargs)
        except FileExistsError:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            kwargs["started_at"] = f"{stamp}-{attempt + 1}"
    raise FileExistsError(
        f"could not find a free run-directory name under {kwargs.get('root', 'the default root')} "
        f"after {attempts} attempts"
    )


def run_checks(rig: Optional[Rig], ctx: RunContext, args, *,
               tactile_error: Optional[str], build_error: Optional[str],
               bring_up_error: Optional[str]) -> List[Check]:
    """Run every check in SOP order and return the rows, in table order.

    The plan is built before anything runs so the loop can abandon it: an
    operator who hits Ctrl-C in the middle of a 60 s tactile baseline must get a
    NO-GO, not a table of the checks that happened to finish first.
    """

    cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    baseline_path = (Path(args.baseline_hash) if args.baseline_hash
                     else cfg_path.parent / "config.baseline.sha256")
    simulated = bool(rig.simulated) if rig is not None else bool(args.dry_run)

    def stopped() -> bool:
        return ctx.stop_requested

    checks: List[Check] = []
    if bring_up_error:
        # Not a checklist item, but everything below it was measured on a hand
        # that is not in the state the run will use, so it leads the table.
        checks.append(result("bring_up", FAIL,
                             f"configure/torque-on did not complete: {bring_up_error}. "
                             "The readings below are of a part-configured hand."))

    plan: List[Tuple[str, Callable[[], Check]]] = [
        ("calibration", lambda: check_calibration(cfg_path, baseline_path, simulated=simulated)),
    ]
    if rig is None:
        plan.append(("roll_call",
                     lambda: result("roll_call", FAIL, f"could not open the hand: {build_error}")))
    else:
        hand = rig.hand
        plan += [
            ("roll_call", lambda: check_roll_call(hand)),
            ("hw_errors", lambda: check_hardware_errors(hand)),
            ("registers", lambda: check_registers(hand, simulated=simulated)),
            ("latency", lambda: check_latency_timer(getattr(hand, "port", None),
                                                    max_ms=args.max_latency_timer_ms,
                                                    sysfs_root=Path(args.latency_sysfs_root),
                                                    simulated=simulated)),
            ("voltage", lambda: check_voltage(hand, fail_min=args.volt_min_v,
                                              fail_max=args.volt_max_v,
                                              warn_min=args.volt_warn_min_v,
                                              warn_max=args.volt_warn_max_v)),
            ("tactile_stream", lambda: check_tactile_stream(
                rig, expected=args.tactile_fingers, seconds=args.tactile_stream_s,
                interval_s=args.tactile_interval_s, max_age_s=args.tactile_max_frame_age_s,
                error=tactile_error, should_stop=stopped)),
            ("tactile_baseline", lambda: check_tactile_baseline(
                rig, seconds=args.tactile_baseline_s, interval_s=args.tactile_interval_s,
                fz_min_n=args.tactile_fz_min_n, fz_max_n=args.tactile_fz_max_n,
                wrap_threshold_n=args.fz_wrap_threshold_n, error=tactile_error,
                should_stop=stopped)),
            ("thermal", lambda: check_thermal(hand, target_c=args.thermal_target_c,
                                              tolerance_c=args.thermal_tolerance_c)),
        ]
    plan.append(("disk", lambda: check_disk_space(ctx, min_gb=args.min_free_gb,
                                                  duration_h=args.duration_h,
                                                  gb_per_hour=args.gb_per_hour)))
    plan.append(("poses", lambda: check_mechanical_range(args.grasp_depth)))
    if rig is not None:
        plan.append(("read_rate", lambda: check_read_rate(rig, samples=args.read_rate_samples,
                                                          floor_hz=args.min_read_rate_hz)))

    for i, (key, fn) in enumerate(plan):
        if stopped():
            remaining = ", ".join(CHECK_IDS[k][1] for k, _ in plan[i:])
            checks.append(result("interrupted", FAIL,
                                 f"stopped on operator signal; not run: {remaining}"))
            return checks
        checks.append(guard(key, fn))
    if stopped():
        checks.append(result("interrupted", FAIL,
                             "stopped on operator signal during the last check"))
    return checks


def print_table(checks: Sequence[Check], *, width: int = 76) -> None:
    name_w = max(len(c.name) for c in checks)
    header = f"{'SOP':>3}  {'CHECK':<{name_w}}  {'STATUS':<6}  DETAIL"
    indent = " " * (3 + 2 + name_w + 2 + 6 + 2)
    print(header)
    print("-" * (len(indent) + width))
    for check in checks:
        lines = textwrap.wrap(check.detail, width=width) or [""]
        print(f"{check.sop:>3}  {check.name:<{name_w}}  {check.status:<6}  {lines[0]}")
        for line in lines[1:]:
            print(indent + line)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulated bus and pads. Checks that need real hardware report SKIP.")
    parser.add_argument("--strict", action="store_true",
                        help="Treat WARN as failure. Use this for the real run.")
    parser.add_argument("--operator", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--tactile-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)

    parser.add_argument("--baseline-hash", default=None,
                        help="File holding the pinned calibration sha256. "
                             "Default: config.baseline.sha256 beside the config.")
    parser.add_argument("--max-latency-timer-ms", type=int, default=1,
                        help="FAIL above this. 16 (the FTDI default) caps the loop near 62.5 Hz.")
    parser.add_argument("--latency-sysfs-root", default=SYSFS_USB_SERIAL)
    parser.add_argument("--volt-min-v", type=float, default=11.0)
    parser.add_argument("--volt-max-v", type=float, default=13.0)
    parser.add_argument("--volt-warn-min-v", type=float, default=11.5)
    parser.add_argument("--volt-warn-max-v", type=float, default=12.5)
    parser.add_argument("--thermal-target-c", type=float, default=32.0)
    parser.add_argument("--thermal-tolerance-c", type=float, default=2.0)

    parser.add_argument("--skip-tactile", action="store_true",
                        help="Run without the Paxini board attached. The tactile section of the "
                             "endurance log will be empty.")
    parser.add_argument("--tactile-fingers", nargs="+",
                        default=["thumb", "index", "middle", "ring"],
                        help="Pads that must enumerate. The board is always opened with all four "
                             "(its driver refuses to connect if a configured pad is absent), so "
                             "this only narrows what preflight insists on.")
    parser.add_argument("--tactile-stream-s", type=float, default=3.0)
    parser.add_argument("--tactile-baseline-s", type=float, default=5.0,
                        help="SOP item 7 asks for 60 s; pass 60 on bench day.")
    parser.add_argument("--tactile-interval-s", type=float, default=0.1)
    parser.add_argument("--tactile-max-frame-age-s", type=float, default=1.0)
    parser.add_argument("--tactile-fz-min-n", type=float, default=-0.1,
                        help="SOP band is [0, 0.2] N. One LSB (0.1 N) of slack below zero is "
                             "normal noise on a re-zeroed pad; anything lower means a stale zero.")
    parser.add_argument("--tactile-fz-max-n", type=float, default=0.2)
    parser.add_argument("--fz-wrap-threshold-n", type=float, default=20.0,
                        help="Fz above this on an untouched pad is the unsigned wrap. Here it only "
                             "classifies: the sensor is opened with the guard off so wrap is visible.")

    parser.add_argument("--grasp-depth", type=float, default=1.0,
                        help="Must match the --grasp-depth the endurance run will use.")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--duration-h", type=float, default=12.0,
                        help="Planned run length, used only to size the disk requirement.")
    parser.add_argument("--gb-per-hour", type=float, default=1.0)
    parser.add_argument("--read-rate-samples", type=int, default=200)
    parser.add_argument("--min-read-rate-hz", type=float, default=50.0)
    args = parser.parse_args(argv)

    try:
        ctx = open_run_context(args)
    except OSError as exc:
        # Nowhere to write the report is not a NO-GO, it is a broken invocation;
        # a distinct status keeps the two apart in a shell script.
        print(f"cannot open a run directory: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    # Only safe because run_checks honours ctx.stop_requested: installing these
    # without acting on the flag would swallow the operator's Ctrl-C.
    ctx.install_signal_handlers()

    rig: Optional[Rig] = None
    tactile_error: Optional[str] = None
    build_error: Optional[str] = None
    try:
        rig, tactile_error = build_preflight_rig(args)
    except Exception as exc:  # a dead bus is a checklist result, not a crash
        build_error = f"{type(exc).__name__}: {exc}"

    # From here on the hand may be torqued on, so every exit runs the teardown.
    # A traceback that left 13 motors energised before an unattended run would be
    # a worse outcome than any check result.
    try:
        print(f"\n=== Preflight: experiments/docs/SOP_endurance.md section 4 "
              f"({'DRY RUN' if args.dry_run else 'hardware'}"
              f"{', strict' if args.strict else ''}) ===\n")

        bring_up_report: Dict[str, Any] = {}
        bring_up_error: Optional[str] = None
        if rig is not None:
            try:
                # Torque on and gains applied, because that is the condition the run
                # will be in; recalibrate_tactile is off so the tactile baseline sees
                # the zero the hand has actually been carrying.
                bring_up_report = bring_up(rig, enable_torque=True, recalibrate_tactile=False)
            except Exception as exc:
                bring_up_error = f"{type(exc).__name__}: {exc}"
                bring_up_report = {"error": bring_up_error}

        checks = run_checks(rig, ctx, args, tactile_error=tactile_error,
                            build_error=build_error, bring_up_error=bring_up_error)

        writer = CsvTableWriter(ctx.run_dir / "checks.csv", CHECK_COLUMNS).open()
        for check in checks:
            writer.write(check.row())
            if check.status in (FAIL, WARN):
                ctx.event("CHECK_" + check.status, key=check.key, sop_item=check.sop, detail=check.detail)
        writer.close()

        print_table(checks)

        counts = {status: sum(1 for c in checks if c.status == status)
                  for status in (PASS, WARN, FAIL, SKIP)}
        blocking = [c for c in checks
                    if c.status == FAIL or (args.strict and c.status == WARN)]
        print(f"\n{len(checks)} checks: {counts[PASS]} pass, {counts[WARN]} warn, "
              f"{counts[FAIL]} fail, {counts[SKIP]} skip")

        print("\nStill to confirm by hand -- the tool cannot see any of these:")
        for item, text in MANUAL_ITEMS:
            for i, line in enumerate(textwrap.wrap(text, width=84)):
                print(f"  [ ] {item:>2}. {line}" if i == 0 else f"{'':10}{line}")

        verdict = "NO-GO" if blocking else ("GO" if not counts[WARN] else "GO (with warnings)")
        print(f"\nVERDICT: {verdict}")
        if blocking:
            print("  Blocking: " + ", ".join(f"{c.name} [{c.status}]" for c in blocking))
        elif counts[WARN] and not args.strict:
            print("  Re-run with --strict to treat the warnings above as blocking.")
        skipped = [c.name for c in checks if c.status == SKIP]
        if skipped:
            # A GO that quietly rests on unrun checks is the failure this tool
            # exists to prevent, so name them next to the verdict, not only in the
            # table above.
            print(f"  Not verified ({len(skipped)}): " + ", ".join(skipped))

        ctx.write_manifest({
            "operator": args.operator,
            "simulated": bool(rig.simulated) if rig is not None else None,
            "settings": vars(args),
            "calibration_path": str(Path(args.config) if args.config else DEFAULT_CONFIG_PATH),
            "config": config_snapshot(rig.hand.config) if rig is not None else None,
            "bring_up": bring_up_report,
            "build_error": build_error,
            "tactile_error": tactile_error,
            "summary": {"total": len(checks), **{k.lower(): v for k, v in counts.items()}},
            "verdict": verdict,
            "checks": [{**c.row(), "data": c.data} for c in checks],
            "manual_items": [{"sop_item": item, "text": text} for item, text in MANUAL_ITEMS],
        }, name="preflight.yaml")

        print(f"\nWrote {ctx.run_dir}")
        if not blocking:
            print("Next: python -m experiments.endurance_run --dry-run --duration-h "
                  f"{args.duration_h:g}   (then the real run)")
        return 1 if blocking else 0
    finally:
        if rig is not None:
            rig.close()
        ctx.close()


if __name__ == "__main__":
    sys.exit(main())

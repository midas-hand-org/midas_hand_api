"""Long-duration grasp cycling for the reliability section (paper section IV-C).

Cycles the hand open/closed on a fixtured semi-compliant object, logging
temperature, tracking error, current, tactile grasp force and bus integrity.

Two things it deliberately does differently from the arXiv v1 run:

* Samples are taken only at **settled** poses, gated on velocity. Sampling
  mid-trajectory measures the commanded velocity profile, not the mechanism,
  and is what produced v1's scatter clouds.
* The **open** (free) and **closed** (contact-loaded) poses are logged as
  separate metrics rather than pooled. Free-pose error reflects friction and
  the controller alone and is the clean degradation indicator; closed-pose
  error is dominated by current-limit saturation against the object, so it moves
  if the *object* softens.

Usage::

    # validate the whole 12 h state machine in seconds, no hardware
    python -m experiments.endurance_run --dry-run --duration-h 12

    # the real thing
    python -m experiments.endurance_run --duration-h 12 --operator amz \
        --object "silicone 45A sleeve over 36 mm alu core"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from experiments.common import poses
from experiments.common.clock import RealClock, SimClock
from experiments.common.hardware import Rig, bring_up, build_rig, move_and_settle
from experiments.common.metrics import tactile_channels, tracking_error
from experiments.common.runctx import RunContext, config_snapshot
from experiments.common.safety import Action, SafetyLimits, SafetyMonitor, SafetySample
from experiments.common.telemetry import (
    CsvTableWriter,
    RotatingCsvWriter,
    read_csv_rows,
    wide_columns,
    wide_row,
)

FINGERS = ("thumb", "index", "middle", "ring")



def _grasp_status(rig, target=None) -> str:
    """One line per digit: joint angle, hold current, tactile force."""

    hand = rig.hand
    pos, _vel, cur = hand.read_pos_vel_cur()
    limit = float(hand.config.goal_current_limit)
    try:
        fz = hand.read_tactile_fz() if rig.tactile is not None else {}
    except Exception:
        fz = {}
    lines = [f"    {'digit':<8}{'flex rad':>10}{'|I| mA':>9}{'Fz N':>9}{'taxels':>8}"]
    for name in FINGERS:
        motors = (poses.THUMB_MOTORS if name == "thumb" else poses.FINGER_MOTORS[name])
        idxs = [hand.motor_ids.index(m) for m in motors]
        peak = float(np.max(np.abs(cur[idxs])))
        sat = "*" if peak >= 0.95 * limit else " "
        v = np.asarray(fz.get(name, []), dtype=float)
        contact = v[v > 0.2]
        lines.append(
            f"    {name:<8}{pos[idxs[1]]:>10.3f}{peak:>8.0f}{sat}"
            f"{(contact.sum() if v.size else 0.0):>9.2f}{contact.size:>8}"
        )
    return "\n".join(lines)


def teach_grasp(rig, ctx, args):
    """Torque off, operator poses the hand by hand, Enter captures it.

    The hand backdrives at about 0.02 N.m, so shaping a grasp on an arbitrary
    object is far quicker and more accurate by hand than by nudging joints
    through a keyboard. Torque is released, a live table shows contact force as
    the operator poses it, and Enter freezes the joint positions as the taught
    grasp.
    """

    import select
    import sys as _sys

    hand = rig.hand
    hand.disable_torque()
    print("\n  TORQUE IS OFF -- the hand is limp.")
    print("  Pose the fingers on the object by hand, until each pad just touches.")
    print("  Do NOT press in: --grasp-preload-rad adds the squeeze on every cycle.")
    print("  Press ENTER to capture the pose.\n")

    while True:
        if ctx.stop_requested:
            raise KeyboardInterrupt("stop requested while teaching")
        print(_grasp_status(rig))
        print("    ...posing. ENTER to capture.", flush=True)
        ready, _, _ = select.select([_sys.stdin], [], [], 1.0)
        if ready:
            _sys.stdin.readline()
            break

    taught = hand.read_pos().copy()
    # A limp joint often rests a few thousandths of a radian outside its nominal
    # limit. Clamp rather than refuse a pose the operator physically set, but say
    # so if anything moved by more than slack.
    taught, clamped = poses.clamp_to_mechanical_limits(taught)
    if clamped:
        big = {m: d for m, d in clamped.items() if abs(d) > 0.02}
        note = ", ".join(f"m{m} by {d:+.3f} rad" for m, d in clamped.items())
        print(f"\n  clamped to the mechanical range: {note}")
        if big:
            print("  ! that is more than slack -- check the pose is reachable")
    print("\n  captured:")
    for name in FINGERS:
        motors = (poses.THUMB_MOTORS if name == "thumb" else poses.FINGER_MOTORS[name])
        vals = [taught[hand.motor_ids.index(m)] for m in motors]
        print(f"    {name:<8}" + "  ".join(f"{v:+.3f}" for v in vals))

    hand.enable_torque()
    hand.set_positions(taught)
    rig.clock.sleep(1.0)
    print("\n  torque back on, holding the taught pose:")
    print(_grasp_status(rig))
    print(f"\n  Each cycle will press {args.grasp_preload_rad:+.3f} rad deeper than this.")
    try:
        input("  Press ENTER to start the run, or Ctrl-C to abort. ")
    except EOFError:
        raise KeyboardInterrupt("stdin closed")
    return taught


def cycle_columns(n_motors: int) -> List[str]:
    cols = [
        "cycle",
        "t_wall",
        "t_elapsed_s",
        "period_s",
        "closed_settled",
        "open_settled",
        "hold_s",
        "temp_max_c",
        "volt_min_v",
        "closed_err_max_rad",
        "closed_err_rms_rad",
        "open_err_max_rad",
        "open_err_rms_rad",
        "cur_peak_ma",
        "cur_hold_mean_ma",
        "tactile_ok",
        "tactile_seq_delta",
        "comm_reads",
        "comm_failures",
        "comm_stale",
        "comm_fail_rate",
        "hw_err_max",
        "thermal_paused",
        "action",
        "reasons",
    ]
    cols += wide_columns("temp_c", n_motors)
    cols += wide_columns("closed_pos_rad", n_motors)
    cols += wide_columns("open_pos_rad", n_motors)
    cols += wide_columns("cur_hold_ma", n_motors)
    for finger in FINGERS:
        cols += [
            f"fz_sum_n_{finger}",
            f"fz_open_baseline_n_{finger}",
            f"n_active_{finger}",
            f"centroid_mm_{finger}",
            f"n_wrapped_{finger}",
        ]
    return cols


def stream_columns(n_motors: int) -> List[str]:
    cols = ["cycle", "phase", "t_elapsed_s", "read_ok"]
    cols += wide_columns("pos_rad", n_motors)
    cols += wide_columns("vel_rad_s", n_motors)
    cols += wide_columns("cur_ma", n_motors)
    return cols


def sample_settled(rig: Rig, n: int, interval_s: float):
    """Collect ``n`` telemetry samples from an already-settled pose."""

    rows = []
    for _ in range(n):
        pos, vel, cur = rig.hand.read_pos_vel_cur()
        rows.append((pos.copy(), vel.copy(), cur.copy(), rig.hand.last_read_ok))
        rig.clock.sleep(interval_s)
    return rows


def read_tactile(rig: Rig) -> Optional[Dict[str, np.ndarray]]:
    """Read Fz, returning None rather than taking the run down with it."""

    if rig.tactile is None:
        return None
    try:
        return rig.tactile.read_tactile_fz()
    except Exception:
        return None


def supervise_tactile(rig: Rig, ctx: RunContext) -> None:
    """Reconnect a dead tactile stream. Never aborts the run for this.

    The mechanical result is the primary claim; tactile is one instrumented
    channel, and the reader thread stops permanently on any serial error.
    """

    sensor = rig.tactile
    if sensor is None:
        return
    try:
        if sensor.is_streaming(max_age_s=10.0):
            return
    except Exception:
        pass
    try:
        sensor.reconnect()
        ctx.event("TACTILE_RECONNECT", count=getattr(sensor, "reconnect_count", -1))
    except Exception as exc:
        ctx.event("TACTILE_RECONNECT_FAILED", error=str(exc))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--duration-h", type=float, default=12.0)
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--cycle-period-s", type=float, default=2.5,
                        help="Floor on the cycle period. 0 runs as fast as travel plus hold "
                             "allows; the achieved rate is recorded.")
    parser.add_argument("--teach-grasp", "--jog-grasp", dest="jog_grasp",
                        action="store_true",
                        help="Release torque so you can pose the hand on the object by "
                             "hand, then press Enter to capture that pose as the grasp. "
                             "--grasp-depth only scales a coded pose and cannot know "
                             "what is in the fixture.")
    parser.add_argument("--grasp-preload-rad", type=float, default=-0.10,
                        help="Extra flexion applied to every digit beyond the jogged "
                             "pose, so each cycle presses INTO the object rather than "
                             "stopping where it first touched. Signed; negative is "
                             "further flexion. This is what drives the contact motors "
                             "to the current limit and makes the grasp force-limited.")
    parser.add_argument("--escape-margin-rad", type=float, default=0.15,
                        help="If the settled closed pose comes within this of the "
                             "commanded grasp, nothing is blocking the fingers and the "
                             "object has probably escaped.")
    parser.add_argument("--escape-cycles", type=int, default=0,
                        help="0 disables the object-escape abort.")
    parser.add_argument("--hold-s", type=float, default=0.20,
                        help="How long the hand presses once it has ARRIVED at the "
                             "grasp, before opening again. Travel time is not counted: "
                             "that is --close-timeout-s. Logged per cycle as hold_s.")
    parser.add_argument("--close-timeout-s", type=float, default=1.2,
                        help="Time allowed to travel from open to the grasp. A taught "
                             "pose is over a radian of travel, so this must be generous "
                             "or the fingers never arrive.")
    parser.add_argument("--wait-for-open", action="store_true",
                        help="Block until the open pose settles before sampling it. Off "
                             "by default: the hand sits at open for the rest of the cycle "
                             "period anyway, so waiting here as well roughly doubled the "
                             "cycle time for nothing.")
    parser.add_argument("--open-min-s", type=float, default=0.35,
                        help="Minimum time at the open pose before sampling it, used "
                             "when the cycle period leaves no slack.")
    parser.add_argument("--open-timeout-s", type=float, default=1.2,
                        help="Time allowed to travel back to the open pose.")
    parser.add_argument("--current-limit-ma", type=int, default=None,
                        help="Goal current in mA, which sets how compliant the grasp is "
                             "in operating mode 5. Lower yields sooner. Defaults to the "
                             "hand config (600). Recorded in the manifest.")
    parser.add_argument("--grasp-pose-file", default=None,
                        help="Load a grasp pose from YAML instead of jogging, or save a "
                             "jogged one here. Reuse the same file at every time point "
                             "so the pose is identical across the campaign.")
    parser.add_argument("--position-d-gain", type=int, default=200,
                        help="Position D gain, below the hand default of 500. At 500 a "
                             "free joint self-oscillates -- measured 90 mrad p-p at the "
                             "PIP with 60 mA of chatter. The open-pose tracking error is "
                             "measured with the finger unloaded, which is exactly that "
                             "condition, so 500 would corrupt the primary wear metric "
                             "for all 31k cycles.")
    parser.add_argument("--position-p-gain", type=int, default=None,
                        help="Position P gain. Defaults to the hand config (800).")
    parser.add_argument("--grasp-depth", type=float, default=1.0,
                        help="Scales the closed pose; tune until contact motors saturate.")
    parser.add_argument("--settle-dwell-s", type=float, default=0.12,
                        help="Stillness must hold for this long before a move counts as "
                             "arrived. Without it a single low reading during the "
                             "acceleration ramp ends the move early: observed cycles "
                             "where a finger stopped at -0.075 rad instead of -1.42, "
                             "brushing the object and retreating.")
    parser.add_argument("--profile-velocity-rad-s", type=float, default=5.0,
                        help="Actuator velocity profile. Travel dominates the cycle "
                             "time: about 1.4 rad each way to a taught grasp.")
    parser.add_argument("--profile-accel-rad-s2", type=float, default=60.0)
    parser.add_argument("--settle-samples", type=int, default=5)
    parser.add_argument("--settle-tolerance-rad", type=float, default=0.05,
                        help="Position gate for the free (open) pose only.")
    parser.add_argument("--settle-velocity-rad-s", type=float, default=0.10,
                        help="Stillness gate for both poses, rad/s. Must clear the "
                             "encoder quantisation floor: a stationary joint still "
                             "reports 1-2 counts (0.024-0.048 rad/s), so a 0.05 gate "
                             "across 13 motors essentially never closes and every move "
                             "silently runs to its timeout instead.")
    parser.add_argument("--settle-interval-s", type=float, default=0.02)
    parser.add_argument("--stream-every", type=int, default=100,
                        help="Write full telemetry for one cycle in every N.")
    parser.add_argument("--baseline-cycles", type=int, default=300,
                        help="Cycles averaged to define 100%% grasp force.")
    parser.add_argument("--hand-port", default=None)
    parser.add_argument("--tactile-port", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-tactile", action="store_true")
    parser.add_argument("--fz-wrap-threshold-n", type=float, default=20.0,
                        help="Fold unsigned-Fz wrap-around back to negative. "
                             "Set below the smallest force you would call real.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", default=None, help="Existing run directory to continue.")
    parser.add_argument("--tag", default="")
    parser.add_argument("--operator", default="")
    parser.add_argument("--object", default="", help="Object description, recorded in the manifest.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--time-scale", type=float, default=float("inf"))
    parser.add_argument("--sim-overheat-after-s", type=float, default=None)
    parser.add_argument("--sim-read-fail-prob", type=float, default=0.0)
    parser.add_argument("--sim-tactile-drop-after-s", type=float, default=None)
    args = parser.parse_args(argv)

    fault = None
    if args.dry_run and (args.sim_overheat_after_s or args.sim_read_fail_prob):
        from experiments.sim.fake_client import FaultSpec

        fault = FaultSpec(
            read_fail_prob=args.sim_read_fail_prob,
            overheat_after_s=args.sim_overheat_after_s,
        )

    rig = build_rig(
        dry_run=args.dry_run,
        hand_port=args.hand_port,
        config_path=args.config,
        need_tactile=not args.no_tactile,
        tactile_port=args.tactile_port,
        fz_wrap_threshold_n=args.fz_wrap_threshold_n,
        time_scale=args.time_scale,
        sim_fault=fault,
        tactile_disconnect_after_s=args.sim_tactile_drop_after_s,
    )

    root = Path(args.out_dir) if args.out_dir else None
    ctx_kwargs = {"tag": args.tag}
    if root is not None:
        ctx_kwargs["root"] = root
    if args.resume:
        ctx = RunContext("endurance", run_dir=args.resume, **ctx_kwargs)
    else:
        ctx = RunContext("endurance", **ctx_kwargs)
    ctx.install_signal_handlers()

    n = rig.n_motors
    cycles_path = ctx.run_dir / "cycles.csv"
    # Open first: opening repairs a torn trailing row left by a crash, and the
    # resume point must be counted from the repaired file, not the raw one.
    cycles = CsvTableWriter(cycles_path, cycle_columns(n), fsync_every=1).open(
        resume=bool(args.resume)
    )
    start_cycle = 0
    if args.resume:
        start_cycle = len(read_csv_rows(cycles_path)) if cycles_path.exists() else 0
        ctx.event(
            "RESUME", from_cycle=start_cycle, rows_repaired=cycles.rows_repaired
        )
        print(
            f"Resuming at cycle {start_cycle}"
            + (f" (repaired {cycles.rows_repaired} torn row)" if cycles.rows_repaired else "")
        )
    stream = RotatingCsvWriter(ctx.run_dir / "stream", "stream", stream_columns(n)).open()

    health = bring_up(rig, enable_torque=True,
                      profile_velocity_rad_s=args.profile_velocity_rad_s,
                      profile_acceleration_rad_s2=args.profile_accel_rad_s2)
    # Gains are the experimental condition: set them explicitly and read them
    # back rather than inheriting the config default and assuming.
    p_gain = (args.position_p_gain if args.position_p_gain is not None
              else rig.hand.config.position_p_gain)
    rig.hand.set_gains(p=int(p_gain), d=int(args.position_d_gain))
    if not rig.simulated:
        lo = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 84)
        hi = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 85)
        dlo = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 80)
        dhi = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 81)
        readback = {int(m): {"p": lo.get(m, 0) + 256 * hi.get(m, 0),
                             "d": dlo.get(m, 0) + 256 * dhi.get(m, 0)}
                    for m in rig.hand.motor_ids}
        wrong = [m for m, g in readback.items()
                 if g["p"] != int(p_gain) or g["d"] != int(args.position_d_gain)]
        if wrong:
            raise RuntimeError(f"gain readback mismatch on motors {wrong}: {readback}")
        health["gains_readback"] = readback
    limit_ma = (args.current_limit_ma if args.current_limit_ma is not None
                else rig.hand.config.goal_current_limit)
    rig.hand.set_current_limit(int(limit_ma))
    if not rig.simulated:
        lo = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 102)
        hi = rig.hand.dxl_client.read_byte_data(rig.hand.motor_ids, 103)
        got = {int(m): lo.get(m, 0) + 256 * hi.get(m, 0) for m in rig.hand.motor_ids}
        bad = [m for m, v in got.items() if v != int(limit_ma)]
        if bad:
            raise RuntimeError(f"current-limit readback mismatch on {bad}: {got}")
    health["gains"] = {"p": int(p_gain), "d": int(args.position_d_gain)}
    health["goal_current_ma"] = int(limit_ma)
    print(f"compliance: operating mode {rig.hand.config.operating_mode} "
          f"(current-based position), goal current {int(limit_ma)} mA"
          f"{' (verified)' if not rig.simulated else ''}")
    print(f"gains: P={int(p_gain)} D={int(args.position_d_gain)} "
          f"(hand default D is {rig.hand.config.position_d_gain}, which oscillates)")
    open_target = poses.open_pose()
    grasp_source = f"grasp_pose(depth={args.grasp_depth})"
    grasp = poses.grasp_pose(args.grasp_depth)

    pose_file = Path(args.grasp_pose_file).expanduser() if args.grasp_pose_file else None
    if pose_file is not None and pose_file.exists() and not args.jog_grasp:
        loaded = yaml.safe_load(pose_file.read_text())
        grasp = np.asarray(loaded["grasp_pose_rad"], dtype=float)
        grasp_source = f"loaded from {pose_file}"
    elif args.jog_grasp and not args.dry_run:
        # Start from the open hand, not the coded grasp: that pose is already
        # flexed and can be pressing hard against the object or the palm before
        # you have touched anything, which makes the live current meaningless.
        grasp = teach_grasp(rig, ctx, args)
        grasp_source = "taught by hand on the object"
        if pose_file is not None:
            pose_file.parent.mkdir(parents=True, exist_ok=True)
            pose_file.write_text(yaml.safe_dump({
                "grasp_pose_rad": [float(v) for v in grasp],
                "digits": list(FINGERS),
                "note": "jogged on the object; reuse at every time point",
            }, sort_keys=False))
            print(f"  grasp pose saved to {pose_file}")
    # Press past the jogged pose. Stopping where the fingers first touch leaves
    # the grasp position-limited, where force swings wildly with sub-millimetre
    # object drift; pressing in drives the contact motors to the current limit,
    # which is what makes the force stable.
    if args.grasp_preload_rad:
        for name in FINGERS:
            motors = (poses.THUMB_MOTORS if name == "thumb"
                      else poses.FINGER_MOTORS[name])
            for m in list(motors)[:2]:
                grasp[rig.hand.motor_ids.index(m)] += args.grasp_preload_rad
        grasp_source += f" + {args.grasp_preload_rad:+.3f} rad preload"
    poses.assert_within_mechanical_limits(grasp, "grasp with preload")
    print(f"grasp pose: {grasp_source}")

    ctx.write_manifest(
        {
            "operator": args.operator,
            "object": args.object,
            "simulated": rig.simulated,
            "settings": vars(args),
            "config": config_snapshot(rig.hand.config),
            "health": health,
            "grasp_source": grasp_source,
            "grasp_pose_rad": [float(v) for v in grasp],
            "cycle_plan": {
                "period_s": args.cycle_period_s,
                "cycles_per_min": (round(60.0 / args.cycle_period_s, 2)
                                   if args.cycle_period_s > 0 else "unpaced"),
                "planned_cycles": args.max_cycles or (
                    int(args.duration_h * 3600 / args.cycle_period_s)
                    if args.cycle_period_s > 0 else None),
            },
        }
    )

    monitor = SafetyMonitor(limits=SafetyLimits())
    # A saved calibration usually has +-pi software limits, so clip=True is no
    # protection; check against the URDF mechanical range before cycling 31k times.
    for label, pose in (("grasp", grasp), ("open", open_target)):
        poses.assert_within_mechanical_limits(pose, label)

    if rig.simulated:
        # Model the object: fingers cannot close past it, so the grasp is
        # force-limited and the actuators heat up, exercising the thermal guard.
        # -inf leaves a motor unconstrained; only the PIPs meet the object.
        contact = np.full(n, -np.inf)
        for motors in poses.FINGER_MOTORS.values():
            contact[motors[0]] = -0.30 + rig.hand.config.home_offsets_array[motors[0]]
        rig.hand.dxl_client.set_contact(contact)

    # With no period floor the cycle rate is whatever travel plus hold allows,
    # so a duration-bounded run cannot know its cycle count up front.
    total_cycles = args.max_cycles or (
        int(args.duration_h * 3600 / args.cycle_period_s)
        if args.cycle_period_s > 0 else 10**9)
    progress_every = max(1, min(500, total_cycles // 20))
    t0 = rig.clock.monotonic()
    deadline = t0 + args.duration_h * 3600.0
    baseline_fz: Dict[str, float] = {}
    baseline_accum: Dict[str, List[float]] = {f: [] for f in FINGERS}
    last_seq = 0
    escaped_streak = 0
    status = "completed"
    cycle = start_cycle

    try:
        while cycle < total_cycles and rig.clock.monotonic() < deadline:
            if ctx.stop_requested:
                status = "stopped_by_signal"
                break
            cycle_start = rig.clock.monotonic()

            # --- close and sample the loaded pose -------------------------
            # Velocity-only gate: the object stops the fingers short of the
            # commanded pose, so a position tolerance can never be met here. The
            # residual position error IS the grasp force in current-limited mode.
            # Travel to the grasp. This gets its own budget: closing onto a
            # taught pose is over a radian of travel, and starving it means the
            # fingers are told to open again before they ever arrive.
            closed_ok, _ = move_and_settle(
                rig, grasp, tolerance_rad=None,
                velocity_threshold_rad_s=args.settle_velocity_rad_s,
                timeout_s=args.close_timeout_s, dwell_s=args.settle_dwell_s,
                should_stop=lambda: ctx.stop_requested,
            )
            # --hold-s bounds only the time spent PRESSING, from arrival to the
            # open command. Sustained saturation is the thermal limit here.
            press_start = rig.clock.monotonic()
            if rig.tactile is not None and hasattr(rig.tactile, "set_grasping"):
                rig.tactile.set_grasping(True)
            closed = sample_settled(rig, args.settle_samples, args.settle_interval_s)
            closed_pos = np.mean([r[0] for r in closed], axis=0)
            closed_cur = np.mean([r[2] for r in closed], axis=0)
            cur_peak = float(np.max([np.max(np.abs(r[2])) for r in closed]))
            closed_err = tracking_error(grasp, closed_pos)
            fz_closed = read_tactile(rig)

            # Hold out the rest of the press window, then release.
            remaining_hold = args.hold_s - (rig.clock.monotonic() - press_start)
            if remaining_hold > 0:
                rig.clock.sleep(remaining_hold)
            hold_s = rig.clock.monotonic() - press_start

            # --- open and sample the free pose ----------------------------

            # Command the open pose but do not wait it out. The hand then sits
            # at open for the rest of the cycle period anyway, so the free-pose
            # sample is taken at the END of that wait, by which point it is
            # genuinely settled. Waiting here as well cost 1.2 s per cycle --
            # over half the cycle -- because the velocity gate rarely closed
            # inside the timeout even though the position was already there.
            if args.wait_for_open:
                open_ok, _ = move_and_settle(
                    rig, open_target, tolerance_rad=args.settle_tolerance_rad,
                    velocity_threshold_rad_s=args.settle_velocity_rad_s,
                    timeout_s=args.open_timeout_s, dwell_s=args.settle_dwell_s,
                    should_stop=lambda: ctx.stop_requested,
                )
            else:
                # Command the release, then spend the rest of the cycle period
                # here rather than blocking on the settle gate: the hand travels
                # home during that wait anyway. Blocking as well cost 1.2 s per
                # cycle, over half the cycle, because the velocity gate rarely
                # closed inside its timeout even with the position already there.
                rig.hand.set_positions(open_target, clip=True)
                sampling_s = args.settle_samples * args.settle_interval_s
                budget = args.cycle_period_s - (rig.clock.monotonic() - cycle_start)
                # NB: not `deadline` -- that name holds the whole run's deadline.
                open_until = rig.clock.monotonic() + max(
                    args.open_min_s, budget - sampling_s
                )
                while rig.clock.monotonic() < open_until and not ctx.stop_requested:
                    rig.clock.sleep(min(0.05, max(0.0, open_until - rig.clock.monotonic())))
                _p, vel_o, _c = rig.hand.read_pos_vel_cur()
                open_ok = bool(np.all(np.abs(vel_o) <= args.settle_velocity_rad_s))
            if rig.tactile is not None and hasattr(rig.tactile, "set_grasping"):
                rig.tactile.set_grasping(False)
            opened = sample_settled(rig, args.settle_samples, args.settle_interval_s)
            open_pos = np.mean([r[0] for r in opened], axis=0)
            open_err = tracking_error(open_target, open_pos)
            # Open-hand Fz is the per-cycle sensor-drift baseline.
            fz_open = read_tactile(rig)

            volts, temps = rig.hand.read_volt_temp()
            hw = rig.hand.read_hardware_error_status()
            stats = rig.hand.comm_stats()

            channels = (
                tactile_channels(fz_closed, fz_open,
                                 wrap_threshold_n=args.fz_wrap_threshold_n)
                if fz_closed is not None and fz_open is not None
                else {}
            )
            open_channels = (
                tactile_channels(fz_open, None,
                                 wrap_threshold_n=args.fz_wrap_threshold_n)
                if fz_open is not None
                else {}
            )
            if cycle < start_cycle + args.baseline_cycles:
                for finger, ch in channels.items():
                    baseline_accum[finger].append(ch["fz_sum_n"])
            elif not baseline_fz:
                baseline_fz = {
                    f: float(np.mean(v)) for f, v in baseline_accum.items() if v
                }
                ctx.event("GRASP_FORCE_BASELINE", **{k: round(v, 4) for k, v in baseline_fz.items()})

            seq = getattr(rig.tactile, "frame_seq", 0) if rig.tactile else 0
            sample = SafetySample(
                t=rig.clock.monotonic(),
                temperatures_c=temps,
                voltages_v=volts,
                hw_error_bits=list(hw.values()),
                comm_fail_rate=stats.read_failure_rate,
                # OPEN-pose error, not closed. At the closed pose the object
                # stops the fingers short of the commanded position by design --
                # that shortfall IS the grasp force in a current-limited grasp,
                # and with a taught pose plus preload it is routinely over a
                # radian. Only the free pose can say something actually broke.
                max_track_err_rad=open_err["max_rad"],
                track_err_motor=open_err["argmax"],
                free_gb=ctx.free_gb(),
            )
            action, reasons = monitor.evaluate(sample)

            # Object escape looks like the fingers closing PAST where the object
            # stops them, not like a large tracking error. Compare the settled
            # closed pose against the taught grasp: reaching it means nothing is
            # in the way any more.
            reached = float(np.max(grasp - closed_pos))
            if args.escape_cycles and reached > -args.escape_margin_rad:
                escaped_streak += 1
                if escaped_streak >= args.escape_cycles:
                    action = Action.ABORT
                    reasons.append(
                        f"fingers reached within {args.escape_margin_rad:.2f} rad of the "
                        f"commanded grasp for {escaped_streak} cycles -- the object has "
                        f"probably escaped"
                    )
            else:
                escaped_streak = 0

            row = {
                "cycle": cycle,
                "t_wall": round(rig.clock.wall(), 3),
                "t_elapsed_s": round(rig.clock.monotonic() - t0, 3),
                "period_s": round(rig.clock.monotonic() - cycle_start, 4),
                "closed_settled": int(closed_ok),
                "hold_s": round(hold_s, 4),
                "open_settled": int(open_ok),
                "temp_max_c": float(np.max(temps)),
                "volt_min_v": round(float(np.min(volts)), 2),
                "closed_err_max_rad": round(closed_err["max_rad"], 6),
                "closed_err_rms_rad": round(closed_err["rms_rad"], 6),
                "open_err_max_rad": round(open_err["max_rad"], 6),
                "open_err_rms_rad": round(open_err["rms_rad"], 6),
                "cur_peak_ma": round(cur_peak, 1),
                "cur_hold_mean_ma": round(float(np.mean(np.abs(closed_cur))), 1),
                "tactile_ok": int(fz_closed is not None),
                "tactile_seq_delta": seq - last_seq,
                "comm_reads": stats.reads,
                "comm_failures": stats.read_failures,
                "comm_stale": stats.stale_returns,
                "comm_fail_rate": round(stats.read_failure_rate, 6),
                "hw_err_max": max(hw.values()) if hw else 0,
                "thermal_paused": int(action is Action.PAUSE_COOL),
                "action": action.value,
                "reasons": "; ".join(reasons),
            }
            row.update(wide_row("temp_c", [float(t) for t in temps]))
            row.update(wide_row("closed_pos_rad", np.round(closed_pos, 6)))
            row.update(wide_row("open_pos_rad", np.round(open_pos, 6)))
            row.update(wide_row("cur_hold_ma", np.round(closed_cur, 1)))
            for finger in FINGERS:
                ch = channels.get(finger, {})
                och = open_channels.get(finger, {})
                row[f"fz_sum_n_{finger}"] = round(ch.get("fz_sum_n", float("nan")), 4)
                row[f"fz_open_baseline_n_{finger}"] = round(och.get("fz_sum_n", float("nan")), 4)
                row[f"n_active_{finger}"] = ch.get("n_active", 0)
                row[f"centroid_mm_{finger}"] = round(ch.get("centroid_mm", float("nan")), 3)
                row[f"n_wrapped_{finger}"] = och.get("n_wrapped", 0)
            cycles.write(row)
            last_seq = seq

            if cycle % args.stream_every == 0:
                for phase, rows in (("closed", closed), ("open", opened)):
                    for pos, vel, cur, ok in rows:
                        srow = {
                            "cycle": cycle,
                            "phase": phase,
                            "t_elapsed_s": round(rig.clock.monotonic() - t0, 3),
                            "read_ok": int(ok),
                        }
                        srow.update(wide_row("pos_rad", np.round(pos, 6)))
                        srow.update(wide_row("vel_rad_s", np.round(vel, 6)))
                        srow.update(wide_row("cur_ma", np.round(cur, 1)))
                        stream.write(srow)

            if reasons:
                ctx.event(action.value.upper(), cycle=cycle, reasons=reasons)
            if action is Action.ABORT:
                status = "aborted"
                print(f"ABORT at cycle {cycle}: {'; '.join(reasons)}")
                break
            if action is Action.PAUSE_COOL:
                print(f"Cooling at cycle {cycle}: {'; '.join(reasons)}")
                rig.hand.set_positions(open_target)
                while not monitor.cooldown_done(rig.hand.read_temperature()):
                    if ctx.stop_requested:
                        break
                    rig.clock.sleep(30.0)
                ctx.event("COOLDOWN_DONE", cycle=cycle)

            supervise_tactile(rig, ctx)

            elapsed = rig.clock.monotonic() - t0
            ctx.heartbeat(
                cycle=cycle,
                cycles_planned=total_cycles,
                elapsed_s=round(elapsed, 1),
                elapsed_h=round(elapsed / 3600.0, 3),
                max_temp_c=float(np.max(temps)),
                comm_fail_rate=round(stats.read_failure_rate, 6),
                free_gb=round(ctx.free_gb(), 1),
                action=action.value,
                tactile_ok=bool(fz_closed is not None),
            )
            if cycle % progress_every == 0:
                print(
                    f"cycle {cycle:6d}/{total_cycles}  "
                    f"{elapsed/3600:5.2f} h  {float(np.max(temps)):4.0f} C  "
                    f"open_err {open_err['max_rad']*1000:5.2f} mrad"
                )

            remaining = args.cycle_period_s - (rig.clock.monotonic() - cycle_start)
            rig.clock.sleep(max(0.0, remaining))
            cycle += 1
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        cycles.close()
        stream.close()
        elapsed = rig.clock.monotonic() - t0
        ctx.write_manifest(
            {
                "status": status,
                "cycles_completed": cycle,
                "elapsed_h": round(elapsed / 3600.0, 4),
                "grasp_force_baseline_n": baseline_fz,
                "comm_stats": rig.hand.comm_stats().snapshot()
                if rig.hand.is_connected or rig.simulated
                else {},
                "tactile_reconnects": getattr(rig.tactile, "reconnect_count", 0)
                if rig.tactile
                else 0,
            },
            name="run_end.yaml",
        )
        ctx.event("END", status=status, cycles=cycle)
        ctx.close()
        rig.close()
        print(f"\n{status}: {cycle} cycles in {elapsed/3600:.2f} h -> {ctx.run_dir}")
    return 0 if status in ("completed", "stopped_by_signal") else 1


if __name__ == "__main__":
    sys.exit(main())

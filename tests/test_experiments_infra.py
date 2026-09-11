"""Tests for the experiment harness: logging durability, safety logic, capture."""

import numpy as np
import pytest

from experiments.common.capture import (
    CaptureConfig,
    RingCapture,
    TactileTrace,
    TriggerConfig,
    pendulum_energy,
    rod_pendulum_energy,
    tactile_window_summary,
)
from experiments.common.clock import SimClock
from experiments.common.metrics import (
    repeatability_stats,
    tactile_channels,
    tracking_error,
    variance_ratio_bound,
)
from experiments.common.safety import (
    HW_ERR_OVERLOAD,
    Action,
    SafetyLimits,
    SafetyMonitor,
    SafetySample,
)
from experiments.common.telemetry import (
    CsvTableWriter,
    RotatingCsvWriter,
    read_csv_rows,
    wide_columns,
    wide_row,
)


# --- telemetry ------------------------------------------------------------


def test_writer_round_trip(tmp_path) -> None:
    cols = ["cycle"] + wide_columns("temp_c", 3)
    with CsvTableWriter(tmp_path / "c.csv", cols).open() as w:
        for i in range(4):
            w.write({"cycle": i, **wide_row("temp_c", [30 + i, 31, 32])})

    rows = read_csv_rows(tmp_path / "c.csv")
    assert [r["cycle"] for r in rows] == ["0", "1", "2", "3"]
    assert rows[2]["temp_c_m00"] == "32"


def test_unknown_column_raises_rather_than_shifting_data(tmp_path) -> None:
    with CsvTableWriter(tmp_path / "c.csv", ["a"]).open() as w:
        with pytest.raises(ValueError):
            w.write({"a": 1, "typo": 2})


def test_refuses_to_clobber_an_existing_run(tmp_path) -> None:
    CsvTableWriter(tmp_path / "c.csv", ["a"]).open().close()
    with pytest.raises(FileExistsError):
        CsvTableWriter(tmp_path / "c.csv", ["a"]).open()


def test_resume_repairs_a_torn_final_row(tmp_path) -> None:
    """A power cut mid-write leaves a partial line; it must not become a row."""
    path = tmp_path / "c.csv"
    with CsvTableWriter(path, ["a", "b"]).open() as w:
        w.write({"a": 1, "b": 2})
        w.write({"a": 3, "b": 4})
    with path.open("a") as fh:
        fh.write("5,")  # torn

    w = CsvTableWriter(path, ["a", "b"]).open(resume=True)
    assert w.rows_repaired == 1
    w.write({"a": 7, "b": 8})
    w.close()

    rows = read_csv_rows(path)
    assert [r["a"] for r in rows] == ["1", "3", "7"]
    assert all(r["b"] for r in rows)


def test_resume_repairs_a_complete_but_short_row(tmp_path) -> None:
    path = tmp_path / "c.csv"
    with CsvTableWriter(path, ["a", "b"]).open() as w:
        w.write({"a": 1, "b": 2})
    with path.open("a") as fh:
        fh.write("9\n")  # complete line, wrong field count

    w = CsvTableWriter(path, ["a", "b"]).open(resume=True)
    assert w.rows_repaired == 1
    w.close()
    assert len(read_csv_rows(path)) == 1


def test_rotation_starts_a_new_part_with_its_own_header(tmp_path) -> None:
    with RotatingCsvWriter(tmp_path, "stream", ["a"], max_bytes=64) as w:
        for i in range(100):
            w.write({"a": i})
        parts = w.parts

    assert len(parts) > 1
    for part in parts:
        assert part.read_text().startswith("a\n")
    total = sum(len(read_csv_rows(p)) for p in parts)
    assert total == 100


# --- safety ---------------------------------------------------------------


@pytest.mark.parametrize(
    "temp,expected",
    [(40, Action.OK), (56, Action.WARN), (63, Action.PAUSE_COOL), (75, Action.ABORT)],
)
def test_temperature_ladder(temp, expected) -> None:
    action, _ = SafetyMonitor().evaluate(SafetySample(t=0, temperatures_c=[temp]))
    assert action is expected


def test_hardware_error_bit_aborts() -> None:
    action, reasons = SafetyMonitor().evaluate(
        SafetySample(t=0, hw_error_bits=[0, HW_ERR_OVERLOAD])
    )
    assert action is Action.ABORT
    assert "overload" in reasons[0]


def test_a_motor_that_disabled_its_own_torque_aborts() -> None:
    action, _ = SafetyMonitor().evaluate(SafetySample(t=0, torque_enabled=[1, 1, 0]))
    assert action is Action.ABORT


def test_tracking_error_never_aborts_by_default() -> None:
    """A current-limited grasp is *supposed* to stop short of the commanded
    pose -- the object blocking the finger is the design, not a fault. A taught
    grasp plus preload routinely sits over a radian short, so this must not be
    an abort criterion."""
    monitor = SafetyMonitor()

    for _ in range(50):
        action, _ = monitor.evaluate(SafetySample(t=0, max_track_err_rad=1.6))
        assert action is Action.OK


def test_tracking_error_still_escalates_if_a_threshold_is_set() -> None:
    monitor = SafetyMonitor(
        limits=SafetyLimits(track_err_abort_rad=0.6, track_err_abort_cycles=3)
    )
    sample = SafetySample(t=0, max_track_err_rad=0.9)

    assert monitor.evaluate(sample)[0] is Action.WARN
    assert monitor.evaluate(sample)[0] is Action.WARN
    assert monitor.evaluate(sample)[0] is Action.ABORT


def test_cooldown_clears_only_below_the_resume_threshold() -> None:
    monitor = SafetyMonitor()
    monitor.evaluate(SafetySample(t=0, temperatures_c=[65]))
    assert monitor.cooling

    assert not monitor.cooldown_done([55])
    assert monitor.cooldown_done([45])
    assert not monitor.cooling


def test_low_disk_aborts() -> None:
    action, _ = SafetyMonitor().evaluate(SafetySample(t=0, free_gb=0.5))
    assert action is Action.ABORT


# --- metrics --------------------------------------------------------------


def test_tactile_channels_subtract_the_open_hand_baseline() -> None:
    fz = {"index": np.full(52, 5.0)}
    baseline = {"index": np.full(52, 4.0)}

    ch = tactile_channels(fz, baseline)["index"]

    assert ch["fz_sum_n"] == pytest.approx(52.0)
    assert ch["n_active"] == 52


def test_tactile_channels_flag_wrapped_samples() -> None:
    fz = {"index": np.zeros(52)}
    fz["index"][7] = 25.5  # an unsigned-Fz wrap, not a real 25 N contact

    assert tactile_channels(fz)["index"]["n_wrapped"] == 1


def test_repeatability_reports_three_sigma_and_iso_statistic() -> None:
    rng = np.random.default_rng(0)
    stats = repeatability_stats(rng.normal(0.207, 0.016, 200))

    assert stats["R_3sigma"] == pytest.approx(3 * stats["std"])
    # ISO's 1-D form is ~2.61 sigma, so it must be the smaller of the two.
    assert stats["RP_1d_iso"] < stats["R_3sigma"]
    assert stats["std_ci95_low"] < stats["std"] < stats["std_ci95_high"]


def test_detectable_sd_ratio_matches_the_published_bound() -> None:
    assert variance_ratio_bound(50, 50) == pytest.approx(1.327, abs=1e-3)
    assert variance_ratio_bound(100, 100) == pytest.approx(1.219, abs=1e-3)


def test_tracking_error_identifies_the_worst_joint() -> None:
    err = tracking_error([0.0, 0.0, 0.0], [0.0, -0.3, 0.1])

    assert err["max_rad"] == pytest.approx(0.3)
    assert err["argmax"] == 1


# --- capture --------------------------------------------------------------


def _scripted_capture(spike_at: int, n_motors: int = 3, **cfg):
    clock = SimClock()
    state = {"i": 0}

    def read():
        state["i"] += 1
        vel = np.zeros(n_motors)
        cur = np.full(n_motors, 100.0)
        if state["i"] >= spike_at:
            vel[0] = 3.0
            cur[0] = 600.0
        return np.zeros(n_motors), vel, cur

    config = CaptureConfig(**{"pre_s": 0.2, "post_s": 0.2, "expected_hz": 100.0, **cfg})
    return RingCapture(read, clock, config, list(range(n_motors))), clock


def test_velocity_spike_triggers_after_the_hold_count() -> None:
    capture, _ = _scripted_capture(spike_at=10)
    capture.arm(np.zeros(3))

    fired = [capture.poll_once() for _ in range(12)]
    triggered = [i for i, (t, _) in enumerate(fired) if t]

    assert triggered, "spike did not trigger"
    # hold_samples defaults to 2, so it fires on the second spiked sample.
    assert triggered[0] == 10
    assert fired[triggered[0]][1] == "velocity"


def test_capture_window_spans_pre_and_post_trigger() -> None:
    capture, clock = _scripted_capture(spike_at=5)
    capture.arm(np.zeros(3))
    for _ in range(20):
        triggered, reason = capture.poll_once()
        clock.sleep(0.01)
        if triggered:
            break

    event = capture.capture(reason, poll_interval_s=0.01)
    rel = event.t - event.trigger_t

    assert rel.min() < 0, "no pre-trigger samples"
    assert rel.max() >= 0.19, "post window too short"
    assert event.pos_rad.shape[1] == 3


def test_ring_buffer_wraps_without_losing_the_recent_window() -> None:
    capture, clock = _scripted_capture(spike_at=400, expected_hz=100.0)
    capture.arm(np.zeros(3))
    for _ in range(401):
        triggered, reason = capture.poll_once()
        clock.sleep(0.01)
        if triggered:
            break

    event = capture.capture(reason, poll_interval_s=0.01)
    rel = event.t - event.trigger_t

    assert event.t.size <= capture.config.capacity
    assert np.all(np.diff(event.t) >= 0), "samples out of order after wrap"
    assert rel.min() < 0


def test_arming_clears_the_refractory_so_the_next_strike_is_not_suppressed() -> None:
    capture, clock = _scripted_capture(spike_at=3)
    capture.arm(np.zeros(3))
    for _ in range(5):
        triggered, reason = capture.poll_once()
        if triggered:
            break
    capture.capture(reason, poll_interval_s=0.01)

    capture.arm(np.zeros(3))
    fired = any(capture.poll_once()[0] for _ in range(5))

    assert fired, "re-arming must not be gated by the rebound refractory"


def test_event_summary_reports_deflection_and_residual() -> None:
    clock = SimClock()
    config = CaptureConfig(pre_s=0.1, post_s=0.1, expected_hz=100.0)
    step = {"i": 0}

    def read():
        step["i"] += 1
        pos = np.zeros(3)
        if 12 <= step["i"] < 16:
            pos[0] = 0.25  # transient deflection
        return pos, np.zeros(3), np.zeros(3)

    capture = RingCapture(read, clock, config, [4, 5, 6])
    capture.arm(np.zeros(3))
    for _ in range(11):
        capture.poll_once()
        clock.sleep(0.01)
    event = capture.capture("manual", poll_interval_s=0.01)
    summary = event.summary(settle_s=0.05, settle_window_s=0.04)

    assert summary["peak_deflection_rad"] == pytest.approx(0.25, abs=1e-3)
    assert summary["peak_deflection_motor"] == 0


def test_pendulum_energy_matches_the_planned_working_point() -> None:
    e = pendulum_energy(0.100, 0.300, 45.0)

    assert e["energy_j"] == pytest.approx(0.0862, abs=1e-4)
    assert e["impact_speed_m_s"] == pytest.approx(1.313, abs=1e-3)


def test_pendulum_energy_rises_with_release_angle() -> None:
    energies = [pendulum_energy(0.1, 0.3, a)["energy_j"] for a in (20, 30, 45, 60)]

    assert energies == sorted(energies)


def test_rod_pendulum_matches_the_stick_working_point() -> None:
    """The 285 g, 21 in stick swung about its end: SOP_impact section 2."""
    e = rod_pendulum_energy(0.285, 0.5334, 45.0)

    assert e["type"] == "uniform_rod"
    assert e["energy_j"] == pytest.approx(0.2183, abs=2e-4)
    assert e["impact_speed_m_s"] == pytest.approx(2.144, abs=2e-3)
    # A uniform rod struck at its tip collides like one third of its mass.
    assert e["effective_mass_kg"] == pytest.approx(0.285 / 3.0, rel=1e-9)
    assert e["momentum_ns"] == pytest.approx(e["effective_mass_kg"] * e["impact_speed_m_s"])
    # The bench check: 20 free swings should average this.
    assert e["period_s"] == pytest.approx(1.196, abs=2e-3)
    # Energy bookkeeping: total KE equals the effective-mass KE at the tip.
    assert 0.5 * e["inertia_kgm2"] * e["omega_rad_s"] ** 2 == pytest.approx(e["energy_j"])


def test_rod_pendulum_rises_with_angle_and_falls_with_pivot_offset() -> None:
    energies = [rod_pendulum_energy(0.285, 0.5334, a)["energy_j"] for a in (20, 30, 45, 60)]

    assert energies == sorted(energies)
    offset = rod_pendulum_energy(0.285, 0.5334, 45.0, pivot_offset_m=0.015)
    assert offset["energy_j"] < energies[2]
    assert offset["strike_radius_m"] == pytest.approx(0.5334 - 0.015)


def test_rod_pendulum_tip_cap_adds_energy_and_effective_mass() -> None:
    bare = rod_pendulum_energy(0.285, 0.5334, 45.0)
    capped = rod_pendulum_energy(0.285, 0.5334, 45.0, tip_mass_kg=0.015)

    assert capped["energy_j"] > bare["energy_j"]
    assert capped["effective_mass_kg"] == pytest.approx(bare["effective_mass_kg"] + 0.015)


def test_rod_pendulum_rejects_a_pivot_past_the_middle() -> None:
    with pytest.raises(ValueError):
        rod_pendulum_energy(0.285, 0.5334, 45.0, pivot_offset_m=0.30)


def test_tactile_trace_keeps_only_new_frames_and_cuts_the_window() -> None:
    trace = TactileTrace(capacity=64)
    stored = [trace.sample(t=i * 0.01, seq=i // 3, fz=np.full(4, i)) for i in range(12)]

    # Sequence advances every third poll, so every third sample is kept.
    assert stored == [True, False, False] * 4
    window = trace.window(trigger_t=0.05, pre_s=0.03, post_s=0.02)
    assert window["tac_t"].tolist() == pytest.approx([0.03, 0.06])
    assert window["tac_seq"].tolist() == [1, 2]
    assert window["tac_fz_n"].shape == (2, 4)


def test_tactile_window_summary_confirms_contact_and_baseline() -> None:
    hz = 90.0
    t = np.arange(-2.0, 2.0, 1.0 / hz)
    fz = np.zeros((t.size, 52))
    fz[:, :5] = 0.05                               # resting offset on five taxels
    contact = (t >= 0.0) & (t <= 0.03)             # a 30 ms touch on ten taxels
    fz[np.ix_(contact, np.arange(10, 20))] += 3.0
    fz[5, 30] = 25.5                               # one wrapped taxel in the pre window
    summary = tactile_window_summary({"tac_t": t, "tac_fz_n": fz}, trigger_t=0.0)

    assert summary["tac_frames"] == t.size
    assert summary["tac_frame_hz"] == pytest.approx(hz, rel=1e-3)
    assert summary["tac_pre_fz_n"] == pytest.approx(0.25, abs=1e-6)
    assert summary["tac_peak_fz_n"] == pytest.approx(30.25, abs=1e-6)
    assert summary["tac_peak_taxels"] == 10
    assert summary["tac_post_fz_n"] == pytest.approx(0.25, abs=1e-6)
    assert summary["tac_shift_fz_n"] == pytest.approx(0.0, abs=1e-6)
    assert summary["tac_contact"] == 1
    assert summary["tac_wrapped"] == 1               # counted, not summed as 25.5 N


def test_tactile_window_summary_handles_an_empty_window() -> None:
    summary = tactile_window_summary({"tac_t": np.zeros(0), "tac_fz_n": np.zeros((0, 0))}, trigger_t=0.0)

    assert summary["tac_frames"] == 0
    assert summary["tac_contact"] == 0
    assert np.isnan(summary["tac_peak_fz_n"])


def test_strike_geometry_of_the_default_hold_pose() -> None:
    """The numbers SOP_impact sections 2 and 3 quote for the 30/30 deg pose."""
    from experiments.common import poses as p

    g = p.strike_geometry(p.impact_hold_pose("index"), "index")

    assert g["free_travel_pip_deg"] == pytest.approx(29.8, abs=0.1)
    assert g["free_travel_mcp_deg"] == pytest.approx(29.8, abs=0.1)
    assert g["pad_normal_deg_from_palm"] == pytest.approx(58.4, abs=0.2)
    assert g["pad_normal_toward"] == "fingertips"
    assert g["tilt_palm_up_deg"] == pytest.approx(31.6, abs=0.2)
    assert g["torque_arm_mcp_mm"] == pytest.approx(35.5, abs=0.2)
    assert g["torque_arm_pip_mm"] == pytest.approx(36.6, abs=0.2)
    assert g["fingertip_mm_per_rad_mcp"] == pytest.approx(73.7, abs=0.2)
    assert g["fingertip_mm_per_rad_pip"] == pytest.approx(72.2, abs=0.2)


def test_strike_geometry_free_travel_shrinks_toward_the_stop() -> None:
    from experiments.common import poses as p

    shallow = p.impact_hold_pose("index")
    shallow[4] = -0.20  # PIP only 11.5 deg from the extension stop
    g = p.strike_geometry(shallow, "index")

    assert g["free_travel_pip_deg"] == pytest.approx(11.5, abs=0.1)
    assert g["free_travel_mcp_deg"] == pytest.approx(29.8, abs=0.1)


# --- impact analysis ------------------------------------------------------


def _write_impact_run(root, rows, creep_rad_per_strike=0.001):
    """A synthetic impact run: strikes.csv, manifest, exclusions and npz windows."""
    import yaml

    run = root / "20260907-000000_impact"
    (run / "impact_events").mkdir(parents=True)
    (run / "run.yaml").write_text(yaml.safe_dump({
        "experiment": "impact",
        "settings": {"digit": "ring", "angle_deg": 45.0},
        "pendulum": {"energy_j": 0.218, "impact_speed_m_s": 2.14, "momentum_ns": 0.204},
        "config": {"goal_current_limit": 600},
        "strike_geometry": {"fingertip_mm_per_rad": 80.0, "torque_arm_mm": 40.0,
                            "free_travel_pip_deg": 12.0, "free_travel_mcp_deg": 40.0},
        "hold_pose_source": "given", "hold_pose_rad": [0.0] * 13,
    }))
    (run / "run_end.yaml").write_text(yaml.safe_dump({"strikes_completed": len(rows)}))
    (run / "exclusions.yaml").write_text(yaml.safe_dump({"reject_notes": ["0", "1"], "min_peak_deflection_deg": 5.0}))
    cols = ["strike", "peak_deflection_deg", "peak_current_ma", "residual_signed_rad",
            "residual_max_rad", "recovery_s", "hw_err_max", "note"]
    with (run / "strikes.csv").open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(v) for v in r) + "\n")
    t = np.linspace(-2.0, 2.0, 400)
    for k in range(1, len(rows) + 1):
        pos = np.zeros((t.size, 3))
        pos[:, 0] = -0.2 + creep_rad_per_strike * k          # the PIP settles a little further each strike
        pos[(t >= 0) & (t < 0.05), 0] += 0.1                  # the strike itself
        np.savez(run / "impact_events" / f"strike_{k:04d}.npz", t=t + 1000.0, pos_rad=pos,
                 vel_rad_s=np.zeros_like(pos), cur_ma=np.zeros_like(pos), read_ok=np.ones(t.size),
                 motor_ids=np.array([10, 11, 12]), hold_target_rad=np.array([-0.2, 0.0, 0.0]),
                 trigger_t=1000.0)
    return run


def test_impact_summary_excludes_misses_and_trends_the_settled_hold_pose(tmp_path) -> None:
    from experiments.analysis.campaign import impact_summary
    from experiments.analysis.load import Run

    rows = [
        (1, 6.0, 250, 0.001, 0.001, 0.08, 0, ""),
        (2, 6.2, 260, -0.001, 0.001, 0.08, 0, ""),
        (3, 2.0, 100, 0.0, 0.0, 0.05, 0, "1"),      # noted miss, also glancing
        (4, 6.1, 255, 0.002, 0.002, 0.08, 0, ""),
        (5, 3.0, 120, 0.0, 0.0, 0.05, 0, ""),       # glancing only
        (6, 6.3, 258, -0.002, 0.002, 0.08, 0, "0"),  # noted miss with a full deflection
    ]
    run = _write_impact_run(tmp_path, rows)

    s = impact_summary(Run(run))

    assert s["n_completed"] == 6
    assert s["n_strikes"] == 3 and s["n_usable"] == 3
    assert s["excluded_strikes"] == [3, 5, 6]
    assert "notes 0/1 = miss" in s["exclusion_rule"] and "peak < 5 deg" in s["exclusion_rule"]
    assert s["deflection_mean_deg"] == pytest.approx((6.0 + 6.2 + 6.1) / 3, abs=1e-6)
    assert s["deflection_max_deg"] == pytest.approx(6.2)
    assert s["arm_mm"] == 80.0 and s["torque_arm_mm"] == 40.0
    assert s["stop_margin_deg"] == pytest.approx(12.0 - 6.2, abs=1e-6)
    # The creep is on motor 0 (PIP) and is positive; usable strikes 1, 2, 4 span 3 creep steps.
    assert s["hold_drift_joint"] == "PIP"
    assert s["hold_drift_rad"] > 0
    assert s["hold_drift_mm"] == pytest.approx(s["hold_drift_rad"] * 80.0)
    assert s["hold_per_motor"][0]["offset_from_target_rad"] == pytest.approx(0.001 * (1 + 2 + 4) / 3, abs=1e-6)


def test_impact_summary_command_line_rule_overrides_the_run_file(tmp_path) -> None:
    from experiments.analysis.campaign import impact_summary
    from experiments.analysis.load import Run

    rows = [(k, 6.0, 250, 0.0, 0.0, 0.08, 0, "") for k in range(1, 5)] + [(5, 2.0, 100, 0.0, 0.0, 0.05, 0, "")]
    run = _write_impact_run(tmp_path, rows)

    lenient = impact_summary(Run(run), exclusions={"min_peak_deflection_deg": 1.0})
    assert lenient["n_strikes"] == 5 and lenient["excluded_strikes"] == []
    strict = impact_summary(Run(run), exclusions={"min_peak_deflection_deg": 7.0})
    assert strict["n_strikes"] == 0 and "no usable strikes" in " ".join(strict["missing"])


def test_impact_summary_keeps_only_the_first_n_usable_strikes(tmp_path) -> None:
    import yaml
    from experiments.analysis.campaign import impact_summary
    from experiments.analysis.load import Run

    rows = [(k, 6.0 + 0.1 * k, 250, 0.0, 0.0, 0.08, 0, "") for k in range(1, 8)]
    rows[2] = (3, 2.0, 100, 0.0, 0.0, 0.05, 0, "0")   # a miss in the middle
    run = _write_impact_run(tmp_path, rows)
    (run / "exclusions.yaml").write_text(yaml.safe_dump(
        {"reject_notes": ["0"], "min_peak_deflection_deg": 5.0, "max_usable": 4}))

    s = impact_summary(Run(run))

    assert s["n_completed"] == 7
    assert s["n_strikes"] == 4
    assert s["excluded_strikes"] == [3, 6, 7]          # the miss, then the surplus in order
    assert "first 4 usable kept" in s["exclusion_rule"]
    assert s["deflection_max_deg"] == pytest.approx(6.5)  # strike 5 is the last one kept


def test_note_matching_is_numeric_for_numbers_and_substring_for_words() -> None:
    from experiments.analysis.campaign import _note_matches

    assert _note_matches(0.0, ["0", "1"])           # the loader turned "0" into 0.0
    assert _note_matches("1", ["0", "1"])
    assert not _note_matches(float("nan"), ["0", "1"])
    assert not _note_matches("", ["0", "1"])
    assert _note_matches("missed, hit the nail", ["miss"])
    assert not _note_matches("clean", ["miss", "double"])
    assert not _note_matches("10", ["0", "1"])       # 10 is not 0 or 1


# --- pose safety ----------------------------------------------------------


@pytest.mark.parametrize(
    "label,pose_fn",
    [
        ("open", lambda: __import__("experiments.common.poses", fromlist=["p"]).open_pose()),
        ("grasp", lambda: __import__("experiments.common.poses", fromlist=["p"]).grasp_pose(1.0)),
        ("repeat_index", lambda: __import__("experiments.common.poses", fromlist=["p"]).repeatability_pose("index")),
        ("repeat_thumb", lambda: __import__("experiments.common.poses", fromlist=["p"]).repeatability_pose("thumb")),
        ("impact_hold", lambda: __import__("experiments.common.poses", fromlist=["p"]).impact_hold_pose("index")),
    ],
)
def test_every_commanded_pose_is_inside_the_mechanical_range(label, pose_fn) -> None:
    """A saved calibration carries +-pi software limits, so clip=True cannot
    catch a pose that would drive a joint into its hard stop. The URDF limits
    are the real range, and every pose the experiments command must respect them."""
    from experiments.common import poses as p

    assert p.check_within_mechanical_limits(pose_fn(), label) == []


@pytest.mark.parametrize("overshoot", [-0.10, 0.10])
def test_backlash_staging_poses_stay_inside_the_range(overshoot) -> None:
    from experiments.common import poses as p

    for digit in ("index", "thumb"):
        assert p.check_within_mechanical_limits(p.approach_pose(digit, overshoot), digit) == []


def test_an_out_of_range_pose_is_rejected() -> None:
    from experiments.common import poses as p

    bad = p.open_pose()
    bad[4] = -3.0  # index PIP hard stop is at -1.45 rad

    with pytest.raises(ValueError, match="mechanical range"):
        p.assert_within_mechanical_limits(bad, "bad")


# --- residual sign and contact settling -----------------------------------


def _event_with_residual(residual_rad, n_motors=3):
    """Build an ImpactEvent whose settled-after pose differs from settled-before."""
    from experiments.common.capture import CaptureConfig, RingCapture

    clock = SimClock()
    step = {"i": 0}
    after = np.zeros(n_motors)
    after[0] = residual_rad

    def read():
        step["i"] += 1
        # First samples are the pre-strike pose, later ones the shifted pose.
        pos = np.zeros(n_motors) if step["i"] < 12 else after
        return pos, np.zeros(n_motors), np.zeros(n_motors)

    capture = RingCapture(read, clock, CaptureConfig(pre_s=0.1, post_s=0.1, expected_hz=100.0), [4, 5, 6])
    capture.arm(np.zeros(n_motors))
    for _ in range(11):
        capture.poll_once()
        clock.sleep(0.01)
    return capture.capture("manual", poll_interval_s=0.01)


@pytest.mark.parametrize("residual", [+0.01, -0.01])
def test_residual_keeps_its_sign(residual) -> None:
    summary = _event_with_residual(residual).summary(settle_s=0.05, settle_window_s=0.04)

    assert summary["residual_signed_rad"] == pytest.approx(residual, abs=1e-6)
    assert summary["residual_max_rad"] == pytest.approx(abs(residual), abs=1e-6)
    assert summary["residual_motor"] == 0


def test_summing_magnitudes_invents_drift_that_signed_residuals_do_not() -> None:
    """A magnitude-only residual is non-negative, so its cumulative sum grows
    linearly in n even when the true drift is exactly zero, while a signed sum
    is a random walk growing only as sqrt(n). At n = 30 that is roughly a
    5x exaggeration, which would be published as damage -- hence the trend must
    use the signed value.

    Asserted over many draws rather than one, because a single signed sum is
    itself random and can wander far from zero.
    """
    rng = np.random.default_rng(0)
    sigma, n, trials = 0.001, 30, 2000
    draws = rng.normal(0.0, sigma, (trials, n))

    unsigned = np.abs(draws).sum(axis=1).mean()
    signed = np.abs(draws.sum(axis=1)).mean()

    # E|sum| grows as sqrt(n); E sum|.| grows as n. Both scaled by sigma.
    assert unsigned == pytest.approx(n * sigma * np.sqrt(2 / np.pi), rel=0.05)
    assert signed == pytest.approx(np.sqrt(n) * sigma * np.sqrt(2 / np.pi), rel=0.05)
    assert unsigned > 4 * signed, "the magnitude sum must be the larger artefact"


def test_contact_pose_settles_on_velocity_alone() -> None:
    """A grasped object stops the finger short of its commanded pose, so a
    position gate can never close. Velocity-only gating is what makes a
    contact pose settleable at all."""
    from experiments.common.hardware import build_rig, move_and_settle
    from experiments.common import poses

    rig = build_rig(dry_run=True)
    try:
        rig.hand.configure(enable_torque=True)
        n = rig.n_motors
        blocked = np.full(n, -np.inf)
        for motors in poses.FINGER_MOTORS.values():
            blocked[motors[0]] = -0.30 + rig.hand.config.home_offsets_array[motors[0]]
        rig.hand.dxl_client.set_contact(blocked)
        target = poses.grasp_pose(1.0)

        with_position_gate, _ = move_and_settle(rig, target, tolerance_rad=0.05, timeout_s=3.0)
        velocity_only, _ = move_and_settle(rig, target, tolerance_rad=None, timeout_s=3.0)
    finally:
        rig.close()

    assert not with_position_gate, "the object blocks the finger, so this cannot settle"
    assert velocity_only, "velocity-only gating must settle once the hand is still"


# --- control mode ---------------------------------------------------------


def test_repeatability_runs_in_pure_position_mode() -> None:
    """Free-space metrology must not run under a current cap.

    In current-based position mode the goal current can leave the servo short of
    target by a variable amount, and that variance lands in the reported spread
    as though it were mechanical repeatability.
    """
    from midas_hand_api.actuators import control_table as ct
    from experiments.common.hardware import build_rig

    rig = build_rig(dry_run=True, operating_mode=ct.OPERATING_MODE_POSITION)
    try:
        assert rig.hand.config.operating_mode == ct.OPERATING_MODE_POSITION
    finally:
        rig.close()


def test_contact_experiments_keep_the_current_limited_mode() -> None:
    """Endurance and impact both depend on mode 5: a force-limited grasp and a
    joint that yields under impact are the results, not side effects."""
    from midas_hand_api.actuators import control_table as ct
    from experiments.common.hardware import build_rig

    rig = build_rig(dry_run=True)
    try:
        assert rig.hand.config.operating_mode == ct.OPERATING_MODE_CURRENT_BASED_POSITION
    finally:
        rig.close()


# --- session durability ---------------------------------------------------


def _run_repeatability(tmp_path, monkeypatch, *, blow_up_with=None):
    """Run a short dry-run session, optionally interrupted mid-battery."""
    import experiments.repeatability as rep

    if blow_up_with is not None:
        real_block = rep.run_block

        def exploding(*a, **kw):
            real_block(*a, **kw)
            raise blow_up_with()

        monkeypatch.setattr(rep, "run_block", exploding)

    argv = [
        "--dry-run", "--phase", "baseline", "--digit", "index",
        "--trials", "5", "--scale-points", "0", "--backlash-trials", "0",
        "--out-dir", str(tmp_path),
    ]
    try:
        rep.main(argv)
    except BaseException:
        pass
    runs = sorted(tmp_path.glob("*_repeatability_*"))
    assert runs, "no run directory was created"
    return runs[0]


def test_identity_manifest_is_written_before_any_trial(tmp_path, monkeypatch) -> None:
    """campaign.py identifies a run by its manifest, so a session that dies
    part-way must still say which phase and digit it was."""
    import yaml

    run = _run_repeatability(tmp_path, monkeypatch, blow_up_with=KeyboardInterrupt)
    manifest = yaml.safe_load((run / "run.yaml").read_text())

    assert manifest["phase"] == "baseline"
    assert manifest["digit"] == "index"
    assert manifest["status"] == "started"


def test_interrupted_session_keeps_its_trials_and_is_discoverable(tmp_path, monkeypatch) -> None:
    import yaml

    from experiments.analysis.campaign import discover
    from experiments.common.telemetry import read_csv_rows

    run = _run_repeatability(tmp_path, monkeypatch, blow_up_with=KeyboardInterrupt)

    assert read_csv_rows(run / "trials.csv"), "readings taken before the interrupt were lost"
    end = yaml.safe_load((run / "run_end.yaml").read_text())
    assert end["status"] == "interrupted"

    campaign = discover([run])
    assert [(p.phase, p.digit) for p in campaign.repeatability] == [("baseline", "index")]


def test_an_unexpected_failure_is_recorded_rather_than_silent(tmp_path, monkeypatch) -> None:
    import yaml

    run = _run_repeatability(tmp_path, monkeypatch, blow_up_with=RuntimeError)
    end = yaml.safe_load((run / "run_end.yaml").read_text())

    assert end["status"] == "failed"


def test_completed_session_reports_completed(tmp_path, monkeypatch) -> None:
    import yaml

    run = _run_repeatability(tmp_path, monkeypatch)
    end = yaml.safe_load((run / "run_end.yaml").read_text())

    assert end["status"] == "completed"
    assert end["results"]["repeatability"]["n"] == 5

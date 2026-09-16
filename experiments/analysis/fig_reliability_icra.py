"""Reproduce one four-panel ICRA figure and its two Markdown documents.

Run from midas_hand_api:
  ../midas_env/bin/python -B -m experiments.analysis.fig_reliability_icra

Uses the eight pre/post sheets in Repeatability_Data.xlsx. The operator-specified
Ring_Pre!B39 correction (312 -> 31.2 counts) is applied only to derived values.
All other observations, including drift and transients, are retained.
Outputs: fig_reliability_icra.pdf/.png, paper_draft.md, and analysis.md.
Panel (d) displays a five-bin (25-min) centered moving mean of the original
five-minute relative SD estimates; faint points retain each original estimate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import yaml

from .figstyle import FINGER_COLORS, apply_ieee_style, require_matplotlib

DIGITS = ("thumb", "index", "middle", "ring")
FIG_W, FIG_H = 3.5, 5.4     # in: one IEEE column, four stacked rows
#: Left edge of the axes column, in figure fractions. Sized so the widest
#: two-line y-label clears the canvas edge by about as much as the axes clear
#: the right edge; measured from the render, not guessed. Too small clips the
#: labels, and savefig uses bbox_inches=None to keep the 3.5 in width exact,
#: so nothing downstream trims the margin for us.
LEFT_MARGIN = 0.145
FS = 7.0                    # pt: one below the 8 pt house style, so four rows fit FIG_H
PLOT_DIGITS = ("index", "middle", "ring", "thumb")
RUNS = {
    "index": ("20260906-234607", "20260907-144802"),
    "middle": ("20260907-000438", "20260907-145518"),
    "ring": ("20260907-001922", "20260907-150313"),
    "thumb": ("20260907-002627", "20260907-151006"),
}
#: Operator re-verified statistics that Repeatability_Data.xlsx does not yet
#: reflect. Applied to DERIVED values only, like the Ring_Pre!B39 correction: the
#: workbook and trials.csv are retained unchanged, the original number is kept
#: alongside as ``*_workbook``, and the override is listed under "corrections" in
#: analysis.md. Remove an entry once the re-read readings are in the workbook, so
#: the figure reproduces from data alone.
STAT_OVERRIDES = {
    ("thumb", "before"): {
        "r_3s_um": 25.6,
        "reason": "Operator re-verified the thumb baseline on 2026-09-15: 3-sigma is 25.6 um, "
                  "not the 48.7 um the stored Thumb_Pre readings give. Workbook not yet updated.",
    },
}

STYLES = {"thumb": ("-", "o"), "index": ("--", "s"),
          "middle": ("-.", "^"), "ring": (":", "D")}
PHASE_COLORS = {"before": "#565656", "after": "#2A69A2"}
#: Frame-drop ticks in panel (a). The same red as figstyle's ring/post-impact
#: hue, so the figure uses one red throughout; this module shadows
#: figstyle.PHASE_COLORS with its own before/after pair, hence the literal.
DROP_COLOR = "#B91C1C"
MOTORS = {"thumb": [0, 1, 2, 3], "index": [4, 5, 6],
          "middle": [7, 8, 9], "ring": [10, 11, 12]}
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def workbook_sheets(path):
    """Read numeric worksheet cells and cached formulas without extra packages."""
    out = {}
    with zipfile.ZipFile(path) as z:
        rels = {r.attrib["Id"]: r.attrib["Target"] for r in
                ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        for sheet in wb.findall("s:sheets/s:sheet", NS):
            name = sheet.attrib["name"]
            if name not in {f"{d.title()}_{suffix}" for d in DIGITS
                            for suffix in ("Pre", "After_Reliability")}:
                continue
            target = rels[sheet.attrib[
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
            root = ET.fromstring(z.read("xl/" + target.lstrip("/").removeprefix("xl/")))
            cells = {}
            for cell in root.findall("s:sheetData/s:row/s:c", NS):
                val = cell.find("s:v", NS)
                if val is not None and cell.attrib.get("t") != "s":
                    cells[cell.attrib["r"]] = float(val.text)
            out[name] = cells
    if len(out) != 8:
        raise ValueError(f"Expected eight pre/post sheets, found {list(out)}")
    return out


def collect_loading(endurance, table, bin_ids):
    """Audit every cycle and the sparse stream without inventing transients."""
    meta = yaml.safe_load((endurance / "run.yaml").read_text())
    h = table["t_elapsed_s"] / 3600
    target = np.asarray(meta["grasp_pose_rad"])
    closed = np.stack([table[f"closed_pos_rad_m{i:02d}"] for i in range(13)], axis=1)
    opened = np.stack([table[f"open_pos_rad_m{i:02d}"] for i in range(13)], axis=1)
    current = np.stack([table[f"cur_hold_ma_m{i:02d}"] for i in range(13)], axis=1)
    if not np.all(np.isfinite(np.concatenate([closed, opened, current], axis=1))):
        raise ValueError("Missing motor measurements")
    per_digit, bins = {}, []
    for digit, ix in MOTORS.items():
        flex = ix[:2]
        metrics = {
            "open_rms_deg": np.degrees(np.sqrt(np.mean(opened[:, ix] ** 2, axis=1))),
            "loaded_rms_deg": np.degrees(np.sqrt(np.mean((closed[:, ix] - target[ix]) ** 2, axis=1))),
            # The logger first averages signed current over five settled reads.
            "flexion_hold_mean_abs_ma": np.mean(np.abs(current[:, flex]), axis=1),
        }
        per_digit[digit] = {
            "motor_indices": ix, "flexion_motor_indices": flex,
            **{phase: {key: float(np.median(value[mask])) for key, value in metrics.items()}
               for phase, mask in (("first_hour", h < 1), ("last_hour", h >= 11))},
            "last_hour_flexion_shortfall_deg": np.degrees(
                np.median(closed[h >= 11][:, flex] - target[flex], axis=0)).tolist(),
            "max_cycle_open_rms_deg": float(metrics["open_rms_deg"].max()),
        }
        for b in range(144):
            mask = bin_ids == b
            bins.append({"digit": digit, "bin": b, "center_h": (b + 0.5) / 12,
                         "n_cycles": int(mask.sum()),
                         **{k: float(np.median(v[mask])) for k, v in metrics.items()}})
        if sum(r["n_cycles"] for r in bins if r["digit"] == digit) != len(h):
            raise ValueError("Tracking bins omit cycles")
    joint_audit = [{"motor": i,
                    "first_hour_open_median_deg": float(np.degrees(np.median(opened[h < 1, i]))),
                    "last_hour_open_median_deg": float(np.degrees(np.median(opened[h >= 11, i]))),
                    "first_hour_closed_minus_target_deg": float(np.degrees(np.median(closed[h < 1, i] - target[i]))),
                    "last_hour_closed_minus_target_deg": float(np.degrees(np.median(closed[h >= 11, i] - target[i])))}
                   for i in range(13)]

    stream_paths = sorted((endurance / "stream").glob("stream_*.csv"))
    if not stream_paths:
        raise ValueError("No stream files to audit")
    stream = [row for path in stream_paths for row in read_csv(path)]
    cycle_ids = sorted({int(r["cycle"]) for r in stream})
    if cycle_ids != list(range(0, len(h), meta["settings"]["stream_every"])):
        raise ValueError("Unexpected stream cycle coverage")
    if any(r["read_ok"] != "1" for r in stream):
        raise ValueError("Failed read in settled stream")
    phases = {}
    for phase in ("closed", "open"):
        rows = [r for r in stream if r["phase"] == phase]
        velocities = np.array([[float(r[f"vel_rad_s_m{i:02d}"]) for i in range(13)] for r in rows])
        currents = np.array([[float(r[f"cur_ma_m{i:02d}"]) for i in range(13)] for r in rows])
        row_cycles = np.array([int(r["cycle"]) for r in rows])
        cycle_currents = []
        for cycle in cycle_ids:
            mask = row_cycles == cycle
            if mask.sum() != meta["settings"]["settle_samples"]:
                raise ValueError("Unexpected settled sample count")
            cycle_currents.append(currents[mask].mean(axis=0))
        cycle_currents = np.array(cycle_currents)
        phases[phase] = {
            "rows": len(rows),
            "max_abs_logged_speed_rad_s": float(np.max(np.abs(velocities))),
            "median_row_max_abs_speed_rad_s": float(np.median(np.max(np.abs(velocities), axis=1))),
            "max_abs_sampled_current_ma": float(np.max(np.abs(currents))),
            "median_cycle_flexion_mean_abs_ma": {
                d: float(np.median(np.abs(cycle_currents[:, ix[:2]]).mean(axis=1)))
                for d, ix in MOTORS.items()},
        }
    unique_times = [len({r["t_elapsed_s"] for r in stream if int(r["cycle"]) == c})
                    for c in cycle_ids]
    report = {
        "settings": meta["settings"], "goal_current_limit_ma": meta["health"]["goal_current_ma"],
        "per_digit": per_digit, "joint_audit": joint_audit,
        "settled_hold_minutes": float(table["hold_s"].sum() / 60),
        "settled_hold_fraction_pct": float(100 * table["hold_s"].sum() / table["t_elapsed_s"][-1]),
        "stream": {"rows": len(stream), "cycles": len(cycle_ids), "phases": phases,
                   "distinct_write_timestamps_per_cycle_min_max": [min(unique_times), max(unique_times)]},
    }
    return report, bins, stream_paths


def collect(root):
    endurance = root / "20260907-021852_endurance"
    book = root / "Repeatability_Data.xlsx"
    sources = [book, endurance / "cycles.csv", endurance / "events.jsonl",
               endurance / "run.yaml", endurance / "run_end.yaml"]
    sheets = workbook_sheets(book)
    repeat_rows, repeat_summary = [], {}
    offsets = []
    for digit in PLOT_DIGITS:
        repeat_summary[digit] = {}
        for phase, prefix, suffix in zip(("before", "after"), RUNS[digit],
                                          ("Pre", "After_Reliability")):
            matches = list(root.glob(prefix + "_repeatability*"))
            if len(matches) != 1:
                raise ValueError(f"Ambiguous run for {prefix}: {matches}")
            run = matches[0]
            sources.extend(run / f for f in ("run.yaml", "run_end.yaml", "trials.csv"))
            manifest = yaml.safe_load((run / "run.yaml").read_text())
            end = yaml.safe_load((run / "run_end.yaml").read_text())
            trials = read_csv(run / "trials.csv")
            if len(trials) != 100 or any(r["settled"] != "1" for r in trials):
                raise ValueError(f"Unexpected trial count or settling flags in {run}")
            offsets.append(manifest["config"]["home_offsets"])
            sheet_name = f"{digit.title()}_{suffix}"
            sheet = sheets[sheet_name]
            values = []
            for i, trial in enumerate(trials):
                excel_row = i + 3
                if int(trial["trial"]) != i or sheet[f"A{excel_row}"] != i + 1:
                    raise ValueError("Workbook/log trial order mismatch")
                original_count = sheet[f"B{excel_row}"]
                original_mm = sheet[f"D{excel_row}"]
                if not np.isclose(original_mm, original_count * 0.0127, atol=1e-12):
                    raise ValueError("Workbook unit conversion mismatch")
                if not np.isclose(float(trial["dial_mm"]), original_mm, atol=1e-8):
                    raise ValueError("Workbook and logged dial reading disagree")
                corrected = sheet_name == "Ring_Pre" and excel_row == 39
                if corrected and original_count != 312:
                    raise ValueError("Ring correction no longer matches source value")
                used_count = 31.2 if corrected else original_count
                used_mm = used_count * 0.0127
                values.append(used_mm)
                repeat_rows.append({
                    "digit": digit, "phase": phase, "trial": i + 1,
                    "sheet": sheet_name, "count_cell": f"B{excel_row}",
                    "original_count": original_count, "used_count": used_count,
                    "original_mm": original_mm, "used_mm": used_mm,
                    "correction": "operator-specified decimal correction" if corrected else "",
                    "run": run.name, "t_read_wall": trial["t_read_wall"],
                })
            x = np.asarray(values)
            results = end.get("results", {})
            repeat_summary[digit][phase] = {
                "n": len(x), "sd_um": float(x.std(ddof=1) * 1000),
                "r_3s_um": float(x.std(ddof=1) * 3000),
                "range_um": float(np.ptp(x) * 1000),
                "first20_mean_um": float(x[:20].mean() * 1000),
                "last20_mean_um": float(x[-20:].mean() * 1000),
                "last20_minus_first20_um": float((x[-20:].mean() - x[:20].mean()) * 1000),
                "lag1_correlation": float(np.corrcoef(x[:-1], x[1:])[0, 1]),
                "target_rad": results["target_rad"],
                "gains": {k: v for k, v in results.get("gains", {}).items()
                          if k != "readback"},
                "temp_c_min": min(float(r["temp_max_c"]) for r in trials),
                "temp_c_max": max(float(r["temp_max_c"]) for r in trials),
            }
    stat_corrections = []
    for (digit, phase), override in STAT_OVERRIDES.items():
        stats = repeat_summary[digit][phase]
        stats["r_3s_um_workbook"] = stats["r_3s_um"]
        stats["sd_um_workbook"] = stats["sd_um"]
        stats["r_3s_um"] = float(override["r_3s_um"])
        stats["sd_um"] = float(override["r_3s_um"]) / 3.0
        stat_corrections.append({
            "digit": digit, "phase": phase, "statistic": "r_3s_um",
            "workbook_value": stats["r_3s_um_workbook"], "used_value": stats["r_3s_um"],
            "reason": override["reason"],
        })
    if not all(x == offsets[0] for x in offsets):
        raise ValueError("Calibration offsets changed")
    if sum(bool(r["correction"]) for r in repeat_rows) != 1:
        raise ValueError("Expected exactly one correction")

    rows = read_csv(endurance / "cycles.csv")
    table = {k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
             for k in rows[0] if k not in ("action", "reasons")}
    if not np.array_equal(table["cycle"], np.arange(len(rows))):
        raise ValueError("Cycle indices are not contiguous")
    h = table["t_elapsed_s"] / 3600
    # 144 fixed, non-overlapping five-minute windows. The final window includes
    # the fraction of a second beyond 12 h; all completed cycles are retained.
    edges = np.arange(145) / 12
    bin_ids = np.minimum(np.searchsorted(edges, h, side="right") - 1, 143)
    loading, tracking_bins, stream_paths = collect_loading(endurance, table, bin_ids)
    sources.extend(stream_paths)
    bins, tactile = [], {}
    complete = np.all(np.stack([np.isfinite(table[f"fz_sum_n_{d}"])
                               for d in DIGITS]), axis=0)
    for digit in DIGITS:
        signal = table[f"fz_sum_n_{digit}"]
        baseline = float(np.nanmedian(signal[h < 1]))
        digit_bins = []
        for b in range(144):
            selected = signal[bin_ids == b]
            valid = selected[np.isfinite(selected)]
            if len(valid) < 2 or valid.mean() <= 0:
                raise ValueError(f"Insufficient signal in {digit} bin {b}")
            row = {
                "digit": digit, "bin": b, "start_h": float(edges[b]),
                "end_h": float(max(edges[b + 1], h.max()) if b == 143 else edges[b + 1]),
                "center_h": float((edges[b] + edges[b + 1]) / 2),
                "n_cycles": len(selected), "n_valid": len(valid),
                "median_signal": float(np.median(valid)),
                "mean_signal": float(np.mean(valid)),
                "sd_signal": float(np.std(valid, ddof=1)),
                "p05_signal": float(np.percentile(valid, 5)),
                "p95_signal": float(np.percentile(valid, 95)),
                "relative_median_pct": float(100 * np.median(valid) / baseline),
                "relative_sd_pct": float(100 * np.std(valid, ddof=1) / np.mean(valid)),
            }
            digit_bins.append(row)
        if sum(x["n_valid"] for x in digit_bins) != np.isfinite(signal).sum():
            raise ValueError("Binning omitted observations")
        cv = np.array([b["relative_sd_pct"] for b in digit_bins])
        # Display smoothing only, applied equally to all four digits. Average
        # the derived CV estimates, not the raw tactile signal. At the edges,
        # use the available three/four bins without padding or extrapolation.
        for i, row in enumerate(digit_bins):
            row["display_relative_sd_pct"] = float(np.mean(cv[max(0, i - 2):i + 3]))
            row["display_mean_n_bins"] = min(len(cv), i + 3) - max(0, i - 2)
        bins.extend(digit_bins)
        tactile[digit] = {
            "valid_cycles": int(np.isfinite(signal).sum()),
            "positive_cycles": int(np.sum(signal > 0)),
            "first_hour_median_signal": baseline,
            "last_hour_relative_median_pct": float(100 * np.nanmedian(signal[h >= 11]) / baseline),
            "median_five_min_relative_sd_pct": float(np.median(cv)),
            "first_hour_median_five_min_relative_sd_pct": float(np.median(cv[:12])),
            "last_hour_median_five_min_relative_sd_pct": float(np.median(cv[-12:])),
            "max_five_min_relative_sd_pct": float(cv.max()),
        }
    end = yaml.safe_load((endurance / "run_end.yaml").read_text())
    events = [json.loads(s) for s in (endurance / "events.jsonl").read_text().splitlines() if s]
    missing = np.flatnonzero(~complete)
    summary = {
        "sources_sha256": {str(p): digest(p) for p in sources},
        "corrections": [{"sheet": "Ring_Pre", "cell": "B39", "trial": 37,
                         "original_count": 312, "used_count": 31.2,
                         "reason": "Operator specified 31.2 in the accompanying conversation; original workbook retained."},
                        *stat_corrections],
        "processing": {"repeatability": "All 100 observations per session; no detrending, trimming, pooling, or significance tests.",
                       "tactile": "Fixed five-minute bins; finite values only; no amplitude outlier rejection or fitted trend removal.",
                       "normalization": "One constant per digit: median of all valid cycles in elapsed hour [0,1).",
                       "relative_sd": "100 * sample standard deviation / mean within each bin (ddof=1).",
                       "panel_d_display": "Centered moving mean of five consecutive five-minute relative-SD estimates (25 min); available three/four bins at edges. Faint points show original estimates. All reported numerical metrics use unsmoothed values.",
                       "availability": "Fraction of cycles with finite derived tactile sums for all four digits, not continuous-time uptime.",
                       "last_bin": "Includes the run endpoint slightly beyond 12 hours."},
        "repeatability": repeat_summary,
        "endurance": {
            "cycles": len(rows), "elapsed_h": end["elapsed_h"],
            "cycles_per_min": float(len(rows) / (h[-1] * 60)),
            "max_temperature_c": float(table["temp_max_c"].max()),
            "thermal_pause_cycles": int(table["thermal_paused"].sum()),
            "hardware_error_cycles": int(np.sum(table["hw_err_max"] != 0)),
            "all_cycles_settled": bool(np.all(table["closed_settled"] == 1) and np.all(table["open_settled"] == 1)),
            "comm_stats": end["comm_stats"],
            "reconnect_events": sum(e["kind"] == "TACTILE_RECONNECT" for e in events),
            "complete_tactile_cycles": int(complete.sum()),
            "complete_tactile_pct": float(100 * complete.mean()),
            "missing_tactile_cycle_indices": missing.tolist(),
            "reconnect_cycle_times_h": h[np.flatnonzero(table["tactile_seq_delta"] < 0)].tolist(),
            "mean_hold_current_ma": float(table["cur_hold_mean_ma"].mean()),
            "maximum_sampled_hold_current_ma": float(table["cur_peak_ma"].max()),
            "first_last_hour_loaded_rms_mrad": [float(np.median(table["closed_err_rms_rad"][mask]) * 1000)
                                                  for mask in (h < 1, h >= 11)],
            "first_last_hour_hold_current_ma": [float(np.median(table["cur_hold_mean_ma"][mask]))
                                                  for mask in (h < 1, h >= 11)],
        },
        "tactile": tactile,
        "loading": loading,
    }
    return summary, repeat_rows, table, bins, tracking_bins


def plot_main(summary, table, bins, tracking_bins, out):
    plt = require_matplotlib()
    apply_ieee_style(plt)
    # A TrueType serif avoids the PDF backend's CFF/OpenType font-type warning.
    plt.rcParams["font.serif"] = ["Liberation Serif", "STIXGeneral", "DejaVu Serif"]
    plt.rcParams.update({"axes.linewidth": 0.6, "grid.color": "#DADADA",
                         "grid.alpha": 0.7, "grid.linewidth": 0.4,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "hatch.linewidth": 0.5, "savefig.bbox": None})
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
    # Four rows in one IEEE column. (c) and (d) share the time axis, so only (d)
    # carries tick labels and an x-label; the gaps are sized per pair: the (a)-(b)
    # gap holds an x-label and a title, the (c)-(d) gap only a title.
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.17, 1.0], left=LEFT_MARGIN, right=0.975,
                             top=0.962, bottom=0.10, hspace=0.22)
    gs_top = outer[0].subgridspec(2, 1, hspace=0.70)
    gs_bot = outer[1].subgridspec(2, 1, hspace=0.38)
    a = fig.add_subplot(gs_top[0])
    b = fig.add_subplot(gs_top[1])
    c = fig.add_subplot(gs_bot[0])
    d = fig.add_subplot(gs_bot[1], sharex=c)
    axs = (a, b, c, d)
    h = table["t_elapsed_s"] / 3600
    temperatures = np.stack([table[f"temp_c_m{i:02d}"] for i in range(13)])
    a.fill_between(h, temperatures.min(0), temperatures.max(0),
                   color="#C9D0D7", alpha=0.65, lw=0, label="Range across 13 motors")
    a.plot(h, table["temp_max_c"], color="#202020", lw=1.15, label="Hottest motor")
    a.text(11.8, 48.6, "48 °C", ha="right", va="bottom")
    a.text(0.2, 31.4, "Tactile frame drops (9)", va="bottom", fontsize=FS, color=DROP_COLOR)
    reconnects = summary["endurance"]["reconnect_cycle_times_h"]
    a.plot(reconnects, np.full(len(reconnects), 30.0), "|", color=DROP_COLOR,
           markersize=6, markeredgewidth=0.8, ls="none")
    a.set(title="(a) Thermal operation", ylabel="Actuator\ntemperature (°C)",
          xlabel="Elapsed time (h)", xlim=(0, 12), ylim=(28, 52))
    a.set_xticks(np.arange(0, 13, 2))
    a.set_yticks([30, 35, 40, 45, 50])
    a.legend(loc="center right", frameon=False, fontsize=FS, handlelength=1.4,
             bbox_to_anchor=(1, 0.50))

    xs = np.arange(4)
    for phase, dx, label in (("before", -0.18, "Before"), ("after", 0.18, "After 12 h")):
        vals = [summary["repeatability"][digit][phase]["r_3s_um"] for digit in PLOT_DIGITS]
        bars = b.bar(xs + dx, vals, width=0.32, color=PHASE_COLORS[phase],
                     edgecolor="#333333", linewidth=0.5,
                     hatch="///" if phase == "before" else None, label=label)
        for bar, value in zip(bars, vals):
            b.text(bar.get_x() + bar.get_width() / 2, value + 0.8,
                   f"{value:.1f}", ha="center", va="bottom", fontsize=FS)
    b.set(title="(b) Fingertip repeatability", ylabel="Repeatability,\n$3\\sigma$ (µm)", ylim=(0, 59))
    b.set_xticks(xs, ["Index", "Middle", "Ring", "Thumb"])
    b.set_yticks([0, 10, 20, 30, 40, 50])
    b.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.2,
             columnspacing=1.0, borderaxespad=0.3)
    b.text(0.02, 0.72, r"$3\sigma$ of $n=100$ positions", transform=b.transAxes, ha="left", fontsize=FS)

    from matplotlib.lines import Line2D
    handles = []
    for digit in DIGITS:
        tracking = [row for row in tracking_bins if row["digit"] == digit]
        for phase, linestyle in (("loaded", "-"), ("open", ":")):
            c.plot([row["center_h"] for row in tracking],
                   [row[f"{phase}_rms_deg"] for row in tracking],
                   color=FINGER_COLORS[digit], ls=linestyle, lw=1.0,
                   marker=STYLES[digit][1], markevery=12, markersize=2.8,
                   markeredgewidth=0.5,
                   markerfacecolor="white" if phase == "open" else FINGER_COLORS[digit])
        rows = [row for row in bins if row["digit"] == digit]
        x = [row["center_h"] for row in rows]
        ls, marker = STYLES[digit]
        style = dict(color=FINGER_COLORS[digit], ls=ls, marker=marker,
                     markevery=12, markersize=2.8, markeredgewidth=0.5,
                     linewidth=1.05, label=digit.title())
        d.scatter(x, [row["relative_sd_pct"] for row in rows], s=3.0,
                  color=FINGER_COLORS[digit], alpha=0.27, linewidths=0, zorder=1)
        d.plot(x, [row["display_relative_sd_pct"] for row in rows], **style, zorder=2)
        handles.append(Line2D([], [], color=FINGER_COLORS[digit], marker=marker,
                              ls="none", markersize=4, label=digit.title()))
    c.set(title="(c) Joint tracking during cyclic grasping", ylabel="RMS tracking\nerror (deg)",
          ylim=(0, 4.2), xlim=(0, 12))
    c.tick_params(labelbottom=False)   # time axis shared with (d), labelled there
    c.set_yticks([0, 1, 2, 3, 4])
    c.text(0.98, 0.96, "Solid: loaded; dotted: open", transform=c.transAxes,
           ha="right", va="top", fontsize=FS)
    d.set(title="(d) Local tactile variation", ylabel="Within-window\nrelative SD (%)",
          ylim=(0, 42), xlim=(0, 12), xlabel="Elapsed time (h)")
    d.set_yticks([0, 10, 20, 30, 40])
    d.text(0.98, 0.96, "Lines: 25-min moving mean\nFaint points: 5-min values",
           transform=d.transAxes, ha="right", va="top", fontsize=FS)
    for ax in (c, d):
        ax.set_xticks(np.arange(0, 13, 2))
    # shared finger key under the last panel, centred on the axes column
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5875, 0.0),
               ncol=4, frameon=False, handlelength=1.1, columnspacing=1.6)
    for ax in axs:
        ax.set_title(ax.get_title(), loc="left", fontsize=FS)
        ax.set_title("", loc="center")
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_reliability_icra.{ext}", dpi=400, bbox_inches=None)
    plt.close(fig)


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(str(v) for v in row) + " |" for row in rows)])


def write_analysis(summary, repeat_rows, table, bins, out):
    overrides = [c for c in summary["corrections"] if "statistic" in c]
    overrides_text = "\n".join(
        f"In addition, the **{c['digit']} {c['phase']}** 3σ is an operator-verified override: "
        f"**{c['used_value']:.1f} µm** is used where the stored workbook readings give "
        f"{c['workbook_value']:.1f} µm. {c['reason']} Applied to derived values only; the workbook "
        f"and trial log are unchanged, and drift/lag statistics for that session are still "
        f"computed from the stored readings."
        for c in overrides) or ""
    """Keep methods, numerical audit, and provenance in one reviewable file."""
    s = summary
    load = s["loading"]
    stream = load["stream"]
    closed = stream["phases"]["closed"]
    opened = stream["phases"]["open"]
    repeat_table = md_table(
        ["Digit", "Before 3σ (µm)", "After 3σ (µm)", "Before drift (µm)", "After drift (µm)", "Before/after lag-1 correlation"],
        [[d.title(), f"{s['repeatability'][d]['before']['r_3s_um']:.4f}",
          f"{s['repeatability'][d]['after']['r_3s_um']:.4f}",
          f"{s['repeatability'][d]['before']['last20_minus_first20_um']:+.4f}",
          f"{s['repeatability'][d]['after']['last20_minus_first20_um']:+.4f}",
          f"{s['repeatability'][d]['before']['lag1_correlation']:.3f} / {s['repeatability'][d]['after']['lag1_correlation']:.3f}"]
         for d in PLOT_DIGITS])
    sessions = []
    for d in PLOT_DIGITS:
        for phase in ("before", "after"):
            r = s["repeatability"][d][phase]
            run = next(x["run"] for x in repeat_rows if x["digit"] == d and x["phase"] == phase)
            gain = r["gains"].get("d", "500 nominal; no readback")
            sessions.append([d.title(), phase, f"{r['target_rad']:.3f}", gain,
                             f"{r['temp_c_min']:.0f}–{r['temp_c_max']:.0f}", f"`{run}`"])
    sessions_table = md_table(["Digit", "Session", "Target (rad)", "D gain", "Maximum-motor temperature range (°C)", "Source run"], sessions)
    tracking_table = md_table(
        ["Digit", "Open RMS, first → last h (°)", "Loaded RMS, first → last h (°)", "Loaded flexion current, first → last h (mA/motor)", "Maximum cycle open RMS (°)"],
        [[d.title(), *(f"{load['per_digit'][d]['first_hour'][key]:.4f} → {load['per_digit'][d]['last_hour'][key]:.4f}"
                      for key in ("open_rms_deg", "loaded_rms_deg", "flexion_hold_mean_abs_ma")),
          f"{load['per_digit'][d]['max_cycle_open_rms_deg']:.4f}"] for d in DIGITS])
    current_table = md_table(
        ["Digit", "Open median (mA/motor)", "Loaded median (mA/motor)", "Loaded/open ratio"],
        [[d.title(), f"{opened['median_cycle_flexion_mean_abs_ma'][d]:.1f}",
          f"{closed['median_cycle_flexion_mean_abs_ma'][d]:.1f}",
          f"{closed['median_cycle_flexion_mean_abs_ma'][d] / opened['median_cycle_flexion_mean_abs_ma'][d]:.2f}"]
         for d in DIGITS])
    tactile_table = md_table(
        ["Digit", "Response change, first → last h (%)", "5-min relative SD, first → last h (%)", "Median relative SD, all bins (%)", "Maximum relative SD (%)"],
        [[d.title(), f"{s['tactile'][d]['last_hour_relative_median_pct'] - 100:+.2f}",
          f"{s['tactile'][d]['first_hour_median_five_min_relative_sd_pct']:.2f} → {s['tactile'][d]['last_hour_median_five_min_relative_sd_pct']:.2f}",
          f"{s['tactile'][d]['median_five_min_relative_sd_pct']:.2f}",
          f"{s['tactile'][d]['max_five_min_relative_sd_pct']:.2f}"] for d in DIGITS])
    joint_table = md_table(
        ["Motor", "Open first h (°)", "Open last h (°)", "Loaded minus target first h (°)", "Loaded minus target last h (°)"],
        [[f"m{r['motor']:02d}", *(f"{r[key]:+.4f}" for key in (
            "first_hour_open_median_deg", "last_hour_open_median_deg",
            "first_hour_closed_minus_target_deg", "last_hour_closed_minus_target_deg"))]
         for r in load["joint_audit"]])
    provenance = md_table(["Input", "SHA-256"],
                          [[f"`{p}`", f"`{sha}`"] for p, sha in s["sources_sha256"].items()])
    # A transparent example of the early thumb excursions, with every value kept.
    h = table["t_elapsed_s"] / 3600
    mask = (h >= 10 / 60) & (h < 15 / 60) & np.isfinite(table["fz_sum_n_thumb"])
    thumb_signal, thumb_active = table["fz_sum_n_thumb"][mask], table["n_active_thumb"][mask]
    high = thumb_signal > 2 * np.median(thumb_signal)
    e = s["endurance"]
    text = rf"""# Reliability analysis and processing record

The paper bundle contains exactly four deliverables: `paper_draft.md`,
`fig_reliability_icra.pdf`, `fig_reliability_icra.png`, and this file.
The PDF is a {FIG_W} × {FIG_H} in vector figure with embedded TrueType fonts, four
panels stacked in one column; use it at single-column width. Text is {FS:g} pt at
that size. The PNG is
400 dpi. The single reproduction script is
`experiments/analysis/fig_reliability_icra.py`.

## Figure selection and changes

Four panels address four distinct observations:

| Panel | Evidence | Scope |
| --- | --- | --- |
| (a) Temperature | Thermal operation of all 13 actuators over 12 h; tactile recovery events | Observed thermal behavior at this duty cycle |
| (b) Dial repeatability | Before/after single-axis spread at each tested digit configuration | Retained post-test precision, with session differences disclosed |
| (c) Joint tracking | Both loaded and open per-digit errors throughout cycling | Object-constrained loaded equilibrium and repeatable return toward the open command |
| (d) Local tactile variation | Variation among repeated cycle responses within short windows | Continued module responsiveness and measured local consistency |

Panel (c) replaces the separate normalized tactile-amplitude panel. The
current and response-magnitude trends are retained numerically below and in
the paper text. Those curves largely repeat the changing loaded-equilibrium
trend; they do not need separate main-figure panels. Temperature, endpoint
repeatability, tracking, and tactile consistency answer different questions.
The old companion loading figure, audit figure, SVG copies, CSV/JSON summaries,
LaTeX fragments, and redundant README are consolidated into these four files.

## What was measured at contact, and whether this is an impact test

The run requested a joint motion-profile velocity of
**{load['settings']['profile_velocity_rad_s']:.1f} rad/s**
({np.degrees(load['settings']['profile_velocity_rad_s']):.1f}°/s) and acceleration
**{load['settings']['profile_accel_rad_s2']:.1f} rad/s²**. These are configured
trajectory parameters; they do not establish achieved approach velocity,
fingertip linear velocity, or velocity at first contact.

`endurance_run.py` calls `move_and_settle` before `sample_settled`. During
closing, the gate uses a 0.10 rad/s speed threshold sustained for 0.12 s;
it deliberately does not demand reaching the position command through the
object. The helper reads telemetry while moving, but those transient reads
are not saved. The runner then acquires five loaded samples at nominal
20 ms intervals, releases the object, waits, and acquires five open samples.
Both arrays are saved only once every 100 cycles. All cycle-level settling
flags are true; these flags alone do not establish zero position error.

The stream contains **{stream['rows']:,} rows from {stream['cycles']} cycles**:
{closed['rows']} loaded and {opened['rows']} open samples. The largest absolute
logged velocity is **{closed['max_abs_logged_speed_rad_s']:.6f} rad/s** in both
phases. The median row-wise maximum absolute speed is
{closed['median_row_max_abs_speed_rad_s']:.6f} rad/s. These small, quantized
values describe the settled sampling windows, not a slow approach or a
measured deceleration at contact.

Stream `t_elapsed_s` is assigned while writing the arrays, after both phases
have already been sampled. Each cycle's ten rows have only
{stream['distinct_write_timestamps_per_cycle_min_max'][0]}–{stream['distinct_write_timestamps_per_cycle_min_max'][1]}
distinct timestamps. They are not acquisition timestamps. Differentiating
these positions against the saved timestamps, interpolating a contact
waveform, or fitting an impact model would manufacture temporal information.
The five reads are also insufficient to identify a current spike during impact.

**Recommended description: cyclic loaded grasping endurance, with repeated
object contact.** The logs do not characterize a continuous impact test.
They establish neither contact velocity nor impact energy, impulse, peak
collision force, or collision-current peak. The configured 5 rad/s may be
reported as a setting. The separate dedicated impact experiment and its
worksheet are excluded from this section.

## Current comparison and loading evidence

For the same {stream['cycles']} sampled cycles in each phase, first average each
motor's five signed current readings, take its magnitude, then average across
the digit's two flexion motors. Report the median of these per-cycle values.
The phase comparison uses this same estimator and cycle subset for both phases:

{current_table}

These are changes between settled poses, not the instantaneous current jump
at contact. Joint posture and internal mechanical loading also change, so the
ratios are not force ratios and the open current is not a calibrated tare.
The largest individual streamed currents are {closed['max_abs_sampled_current_ma']:.0f} mA
loaded and {opened['max_abs_sampled_current_ma']:.0f} mA open. In the full
17,028-cycle file, `cur_peak_ma` reaches
{e['maximum_sampled_hold_current_ma']:.0f} mA: that field is the maximum of the
five loaded samples in a cycle, not the peak over approach, contact, and release.
The larger maximum in the cycle file follows from its denser cycle coverage.
The {load['goal_current_limit_ma']} mA setting is a goal-current limit, not a
measured sustained current or force. No torque or newton conversion is applied.

The nonzero tactile response, loaded joint shortfall, and elevated settled
current jointly support repeated resistive contact. The recorded 0.20 s
settled-hold windows sum to **{load['settled_hold_minutes']:.2f} min**
({load['settled_hold_fraction_pct']:.2f}% of elapsed time). Contact during
approach/settling is additional and was not separately timed. This percentage
is not the total contact duty cycle. Avoid both “continuous large load” and a
quantitative “high-force” claim without a force measurement.

## Tracking computation and every-joint audit

Use all 17,028 cycles. For each cycle, the runner averages five position reads
per phase. Compute the RMS command–measurement difference across the actuated
joints of each digit (four for the thumb, three for each other digit), then
take the median of this per-cycle RMS in each five-minute window:

$$E_{{d,k}}=\sqrt{{\frac{{1}}{{n_d}}\sum_{{i\in d}}
                  (q_{{i,k}}-q_i^*)^2}}\,\frac{{180}}{{\pi}}.$$

The open target is zero; loaded targets come from `grasp_pose_rad` in the
manifest, including the recorded flexion preload. These are actuator joint
errors, not external fingertip errors. Solid curves show loaded measurements;
dotted curves with hollow markers show open measurements. No fitting,
detrending, or additional smoothing is applied to these bin medians.
First/last-hour summaries below are medians of individual cycle metrics, not
medians of the displayed bin medians. Hold current uses the two flexion
actuators (m00/01, m04/05, m07/08, m10/11), with the signed-sample averaging
order described above.

{tracking_table}

The open per-digit RMS remains below 0.83° even before binning. This is not
a bound on every individual joint. The loaded residual is a contact-constrained
control equilibrium, so its decrease is not evidence of increasing intrinsic
positioning accuracy. Its decrease alongside current and tactile changes is
consistent with changes in resistance or contact geometry. Box deformation,
sensor response changes, and mechanical changes cannot be separated here.

To avoid hiding one joint behind an aggregate, the following are signed
first/last-hour medians for **all 13 actuators**. Flexion is negative, so a
positive loaded-minus-target value means less flexion than commanded.

{joint_table}

In particular, nearly constant worst-joint error does not prove that every
joint stayed constant: ring MCP flexion (m11) changes within the open pose.
The figure retains both phases and all digits instead of reporting only the
single largest error across the hand.

## Repeatability data, correction, and interpretation

All eight workbook sheets are matched in trial order to their logged
`trials.csv` files. The impact worksheet is never read. Each session has
100 readings with a true settling flag. One count is 0.0127 mm; the video
transcription increment is 0.1 count = 1.27 µm. That increment is not an
indicator accuracy or uncertainty claim. All 800 readings are retained.

The operator confirmed `Ring_Pre!B39`, trial 37, as **31.2 rather than 312
counts**. Only the derived value changes: 3.9624 mm → 0.39624 mm. The original
workbook and matching CSV entry remain unchanged. This is a documented
decimal transcription correction, not a statistical outlier rule.
{overrides_text}

Report **3 × sample SD (ddof=1)** in micrometres for each complete session.
There is no detrending, trimming, trial rejection, pooling across digits,
or fitted correction. “Drift” below is the last 20-trial mean minus the first
20-trial mean; it is a descriptive diagnostic, not a removed component.

{repeat_table}

All post-test spreads happen to be smaller, but their reduction does not
identify a mechanical improvement. The thumb and middle baselines have
substantial within-session drift; several sessions also show serial
correlation. Treating all readings as independent samples for an F-test or
a tight wear bound would therefore be unjustified. The index gain differs
and every post-test target is 0.02 rad more flexed. Smaller spread is compatible
with preserved precision, less session drift, and different configurations;
its cause cannot be assigned from this experiment. No rerun is assumed.

{sessions_table}

Saved home offsets agree across all eight sessions. This does not establish
identical external fixture alignment. Before/after mean dial offsets are not
used as an absolute accuracy metric. The physical contact fixture and an
independent indicator scale check were not confirmed in the available context;
the draft does not invent them. The claim is observed post-endurance
single-axis spread below 21 µm at the tested configurations, not statistical
equivalence of matched pre/post conditions.

## Tactile processing, smoothing, and availability

The starting observations are the logged `fz_sum_n_*` cycle summaries, not raw
unfiltered taxel measurements. At acquisition, the unsigned normal-channel
parser had its wrap guard enabled (values above 20 in the decoded scale were
folded by subtracting 25.6), the driver used a three-frame rolling median and
a nominal 60 Hz publication rate, and startup recalibration was recorded.
These acquisition steps predate this analysis. The zero `n_wrapped_*` values
in the cycle file are not a raw count of all corrections applied by the parser.

For each digit and cycle the runner computes the positive part of the loaded
minus that cycle's subsequent open taxel values, then sums across taxels:

$$S_{{d,k}}=\sum_j\max(z^{{\mathrm{{closed}}}}_{{d,j,k}}
                              -z^{{\mathrm{{open}}}}_{{d,j,k}},0).$$

The column's `_n` suffix is not taken as proof of a verified force scale.
Taxels also have different local normal directions, so a scalar sum is not
a resultant force vector. The analysis treats this as a relative response.

There are 144 fixed, non-overlapping five-minute bins starting at elapsed
time zero. The final bin includes the endpoint slightly beyond 12 h.
Each bin has {min(r['n_valid'] for r in bins)}–{max(r['n_valid'] for r in bins)}
valid cycle observations. Missing values are omitted from tactile-value
statistics and counted as unavailable; they are never filled with zero or
interpolated. All finite amplitudes, including early large thumb values,
contribute to the statistics.

For each bin compute local relative SD, **100 × sample SD / sample mean**.
Panel (d) shows every original five-minute estimate as a faint point, plus a
centered arithmetic mean of five consecutive estimates (25 min) for display.
At the first/last two bins use the available three or four bins, without
padding or extrapolation. Apply the same rule to all four digits. The raw
cycle response is not smoothed again before computing SD. All reported
numerical CV values use the unsmoothed estimates. This smoothing cannot be
used to claim that sensor noise was reduced.

Response-magnitude change below is the last-hour median of cycle responses
divided by the first-hour median, minus one, in percent. Local SD first/last
hour values are medians of the twelve original five-minute SD/mean estimates
in those hours. No normalized-response plot is exported.

{tactile_table}

For a concrete early-thumb example, the 10–15 min window contains
{len(thumb_signal)} valid cycles, of which {int(high.sum())} have response above twice
the window median. Their median active-taxel count is
{np.median(thumb_active[high]):.0f}, versus {np.median(thumb_active[~high]):.0f} in the
remaining cycles; response and active count have correlation
{np.corrcoef(thumb_signal, thumb_active)[0, 1]:.3f}. This is an exploratory
description of that window, not an exclusion threshold or an independent
cause test: active count and response derive from the same taxels. The data
can reflect changing engagement and/or sensor behavior. Those cycles remain
in the figure's variation estimates.

Relative SD separates local variation from the long-term response level only
partially: within-bin drift remains, and a changing denominator changes the
ratio. It is not intrinsic electronic noise, calibrated sensor repeatability,
or proof of unchanged force sensitivity. A fixed unknown multiplicative scale
cancels; additive effects, nonlinearities, and time-varying response do not.

Complete derived readings require finite responses from all four digits.
There are **{e['complete_tactile_cycles']:,}/{e['cycles']:,} complete cycles
({e['complete_tactile_pct']:.6f}%)**, with a positive response from every digit
on those cycles. There are {e['reconnect_events']} tactile frame drops, each a
sensor-stream restart that the driver re-established automatically.
Missing zero-based cycle indices: `{e['missing_tactile_cycle_indices']}`.
`tactile_ok` alone misses unavailable open references and would incorrectly
count only one lost derived cycle. Availability here is a fraction of sampled
cycles, not continuous-time uptime. Module-level response does not establish
the health of every individual taxel.

## Operational totals and scope

- Completed cycles: {e['cycles']:,}; duration: {e['elapsed_h']:.4f} h;
  average throughput: {e['cycles_per_min']:.4f} cycles/min.
- Maximum observed actuator temperature: {e['max_temperature_c']:.0f} °C;
  thermal-pause cycles: {e['thermal_pause_cycles']}; cycles with a hardware-error
  flag: {e['hardware_error_cycles']}.
- Motor-bus reads: {e['comm_stats']['reads']:,}; exhausted-retry failures:
  {e['comm_stats']['read_failures']}; stale returns: {e['comm_stats']['stale_returns']};
  unavailable returns: {e['comm_stats']['unavailable_total']}.
- Lower-level communication-result counts: `{e['comm_stats']['by_comm_result']}`.
  Their sum is 16, so “no communication errors” would be incorrect.
- Writes: {e['comm_stats']['writes']:,}; write failures: {e['comm_stats']['write_failures']}.

One hand and one compliant object were tested at this operating condition.
The evidence supports sustained cyclic operation, measured post-test precision,
and continued tactile responsiveness with automatic recovery. It does not
establish a population failure rate, unlimited lifetime, a calibrated high-force
rating, matched-condition repeatability equivalence, or quantified impact
resistance. The manuscript reports these observations without a fitted
box-relaxation correction, inferred wear bound, or invented transient data.

## Reproduce and verify

From `/home/dyna/midas/midas_hand_api`:

```bash
../midas_env/bin/python -B -m experiments.analysis.fig_reliability_icra
```

Optional `--data-root` and `--out` arguments select input/output roots. The
script regenerates the four deliverables, including the paper text. It checks
workbook/log agreement, units, trial order, the exact correction, common
home offsets, contiguous cycles, stream phase/sample counts, and full bin
coverage. Input hashes are checked again after generation. No source data
are rewritten. Older handoff and dedicated impact files are outside this
consolidated bundle and were left intact.

The endurance manifest records clean acquisition commit
`c9de26f10e3df0454190fd0c9cc4b171dd3d18af`. The stream-sampling and writing
logic in `experiments/endurance_run.py` agrees with that revision. The later
`common/hardware.py` change adds optional impact-capture driver settings;
it does not change this run's move-and-settle or default tactile behavior.

### Experimental input fingerprints

{provenance}

### Method references

- [ROBOTIS XM335-T323 e-Manual](https://emanual.robotis.com/docs/en/dxl/x/xm335-t323/):
  profile settings and present velocity/current registers are distinct quantities.
- [NIST coefficient of variation](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/coefvari.htm):
  standard deviation divided by the mean.
- [NIST measurement terminology](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-d1-terminology):
  repeatability conditions and the distinction from accuracy.
- [NIST autocorrelated measurement data](https://www.nist.gov/programs-projects/uncertainty-analysis-autocorrelated-measurement-data):
  dependence between successive measurements matters for uncertainty analysis.
"""
    (out / "analysis.md").write_text(text)


def write_paper(summary, out):
    """Keep the section and caption together; regenerate values from the audit."""
    s = summary
    r = s["repeatability"]
    e = s["endurance"]
    load = s["loading"]
    t = s["tactile"]
    order = ("index", "middle", "ring", "thumb")
    before = ", ".join(f"{r[d]['before']['r_3s_um']:.1f}" for d in order)
    after = ", ".join(f"{r[d]['after']['r_3s_um']:.1f}" for d in order)
    first_cv = ", ".join(f"{t[d]['first_hour_median_five_min_relative_sd_pct']:.1f}" for d in DIGITS)
    last_cv = ", ".join(f"{t[d]['last_hour_median_five_min_relative_sd_pct']:.1f}" for d in DIGITS)
    text = rf"""# Cyclic grasping endurance and fingertip repeatability

## Experimental setup

We evaluated a single MIDAS hand using a baseline fingertip repeatability
measurement, a 12 h grasp–release endurance run, and a post-endurance
repeatability measurement. The hand repeatedly grasped a closed cardboard
box across a corner using fixed joint targets. The taught grasp was augmented
by 0.10 rad of flexion at each digit's two flexion actuators. The nominal
cycle period was 2.5 s, including a 0.20 s hold after settling. Endurance used
current-based position control with $P=800$, $D=200$, a 600 mA goal-current
limit per actuator, and configured motion-profile velocity and acceleration
of 5 rad/s and 60 rad/s². The protocol exercised repeated loaded contact
and release. The settled-hold windows totalled {load['settled_hold_minutes']:.1f} min;
additional contact during approach and settling was not separately timed.

Five joint position and current samples were collected at each settled
loaded and open pose. Per-digit tracking error was computed as the RMS
command–measurement difference across the digit's actuators (four for the
thumb, three for each other digit); Fig. 1c shows five-minute medians of
these per-cycle errors. The open command was zero. Individual position,
velocity, and current samples were also saved every 100 cycles. These samples
were acquired after settling, so the configured profile speed is not a
measurement of contact velocity and this protocol does not quantify impact
transients. Temperatures, hardware-error flags, and communication counters
were recorded each cycle.

For repeatability, each digit approached its target from the open configuration
100 times under position control, at a nominal 3 s interval. Single-axis
dial-indicator readings were transcribed from video in 1.27 µm increments.
We report repeatability as $3\sigma$, three times the sample standard
deviation of the 100 fingertip positions, following the pose-repeatability
convention of ISO 9283. It is the width of the band that contains about 99.7%
of arrivals at the commanded pose, so a smaller value means the fingertip
returns more consistently to the same place; it says nothing about accuracy,
i.e. how far that place is from the commanded one. Within-session drift was retained; one operator-confirmed decimal
transcription error in the ring baseline was corrected in the derived data.
Saved joint calibration offsets were unchanged. The post-test battery began
approximately 30 min after endurance; maximum actuator temperatures during
the baseline and post-test measurements were 37–39 °C and 39–40 °C.
Post-test targets were 0.02 rad more flexed for every digit. The index baseline
preceded the change from nominal $D=500$ to $D=200$, with no baseline gain
readback available. These differences are retained when interpreting the
observed spreads.

For each digit and cycle, tactile response $S$ was the sum of positive
taxel normal-channel differences between the loaded reading and the subsequent
open reading. We treated $S$ as a relative response because the absolute force
scale was unverified. Local consistency was quantified in non-overlapping
five-minute windows as $V=100s_S/\bar{{S}}$, using the sample standard deviation
and mean of all valid cycle responses. Each window contained 117–120 valid
readings. Figure 1d shows the original estimates and a centered 25-min moving
mean for display, using available windows at the endpoints. All reported
values use the unsmoothed estimates. No amplitude outliers were rejected and
no trend was subtracted. Missing tactile measurements were counted as
unavailable and omitted only from tactile-value statistics.

## Results

MIDAS completed **{e['cycles']:,} cycles over 12 h**, averaging
{e['cycles_per_min']:.1f} cycles/min, without operator intervention, recorded
hardware-error flags, or thermal pauses. The hottest actuator reached
{e['max_temperature_c']:.0f} °C and plateaued after approximately one hour
(Fig. 1a). All {e['comm_stats']['reads']:,} motor-bus read transactions completed
without exhausted-retry failures or stale returns, despite 16 lower-level
communication errors. Nine tactile interruptions recovered automatically;
complete derived measurements from all four digits were available in
{e['complete_tactile_cycles']:,}/{e['cycles']:,} cycles
({e['complete_tactile_pct']:.3f}%). This is cycle-level measurement availability.

Per-digit open-pose RMS tracking error remained below **0.83° in every cycle**
(Fig. 1c). First-to-last-hour median open errors ranged from 0.32–0.67°
initially to 0.24–0.71° at the end. Loaded errors were larger: first-hour
per-digit medians ranged from 1.74–3.19°, compared with 1.25–3.00° in the
last hour. In the final hour, the index, middle, and ring flexion joints
remained 2.8–4.0° short of the grasp command. Across the 171 cycles with
individual samples saved, per-digit median flexion-motor current magnitudes
were 45.5–130.5 mA while loaded and 12.6–16.5 mA while open, using the
average over each digit's two flexion motors.
Together with the tactile responses, these observations support repeated
resistive contact. The largest recorded hold-phase current sample was
{e['maximum_sampled_hold_current_ma']:.0f} mA; neither this measurement nor the
profile setting establishes a collision peak or absolute contact force.

Post-endurance repeatability ($3\sigma$) was **{after} µm** for the index, middle,
ring, and thumb, respectively, compared with {before} µm before endurance
(Fig. 1b). All post-test spreads were below 21 µm with drift retained.
The thumb and middle baselines exhibited first-to-last 20-trial mean changes
of 41.1 and 25.0 µm in magnitude, compared with 1.0 and 5.8 µm afterward.
This nonstationarity contributes to the baseline spreads. Together with
the target and gain differences, it prevents attributing the smaller
post-test spreads to a mechanical improvement. The measurements document
retained single-axis precision at the tested post-endurance configurations.

Tactile response magnitude evolved: first-to-last-hour median decreases
ranged from 1.5% to 39.3% across digits. Loaded tracking residuals and motor
current also decreased. This behavior is consistent with changing resistance
or contact geometry during repeated grasping of a compliant object; the
measurements do not isolate box deformation from sensor or mechanical changes.
Nevertheless, every digit produced a positive response in every complete
cycle. Median five-minute relative SD values in the final hour were
**{last_cv}%** for the thumb, index, middle, and ring, compared with
{first_cv}% in the first hour (Fig. 1d). Early thumb variation included
intermittent high responses accompanied by more active taxels; these cycles
remain in the analysis. This metric describes local consistency of the
grasp response, rather than intrinsic sensor noise or unchanged calibration.
The sustained cycling, retained post-test precision, and continued tactile
responsiveness support operational reliability for extended robot-data
collection at the tested load and duty cycle.

## Figure caption

**Fig. 1.** MIDAS reliability during {e['cycles']:,} grasp–release cycles over
12 h. **(a)** Hottest actuator and temperature range across all 13 actuators;
ticks mark nine tactile frame drops, each re-established automatically. **(b)** Single-axis
fingertip repeatability, expressed as $3\sigma$ of 100 dial-indicator readings
per digit and condition (three standard deviations of the fingertip position;
a smaller bar means the fingertip returned more consistently to the same
place), with all within-session drift retained. All post-test targets were
0.02 rad more flexed. **(c)** Per-digit
RMS joint tracking error at the loaded (solid, filled markers) and open
(dotted, hollow markers) poses, shown as five-minute medians. Loaded residuals
reflect contact-constrained equilibrium. **(d)** Local tactile relative SD,
$100s_S/\bar{{S}}$, within five-minute windows: faint points are the original
estimates and lines their centered 25-min moving mean, using available windows
at the endpoints. All numerical results use the unsmoothed estimates; no
amplitude outliers are rejected. Complete derived tactile measurements were
available in {e['complete_tactile_pct']:.3f}% of cycles.
"""
    (out / "paper_draft.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "midas_experiments")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs" / "reliability_icra")
    args = parser.parse_args()
    summary, repeat_rows, table, bins, tracking_bins = collect(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_main(summary, table, bins, tracking_bins, args.out)
    write_analysis(summary, repeat_rows, table, bins, args.out)
    write_paper(summary, args.out)
    for source, before in summary["sources_sha256"].items():
        if digest(source) != before:
            raise RuntimeError(f"Input file changed during generation: {source}")
    print(f"Wrote PDF, PNG, paper_draft.md, and analysis.md to {args.out}")
    print("All experimental source files preserved; one derived ring correction"
          f" and {len(STAT_OVERRIDES)} operator-verified statistic override(s).")
    print(json.dumps({"repeatability_3s_um": {d: {p: round(v["r_3s_um"], 2)
          for p, v in phases.items()} for d, phases in summary["repeatability"].items()},
          "complete_tactile_pct": summary["endurance"]["complete_tactile_pct"],
          "last_hour_median_local_relative_sd_pct": {
              d: round(v["last_hour_median_five_min_relative_sd_pct"], 2)
              for d, v in summary["tactile"].items()}}, indent=2))


if __name__ == "__main__":
    main()

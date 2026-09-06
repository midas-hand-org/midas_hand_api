"""Paper figures, generated straight from run logs.

Every panel is a time series with a band, or a small number of estimates with
error bars. No raw scatter clouds and no stacked per-trial strips -- those are
what made the arXiv v1 reliability figure hard to read.

Usage::

    python -m experiments.analysis.figures --endurance <run_dir> --out figures/
    python -m experiments.analysis.figures --impact <run_dir> --out figures/
    python -m experiments.analysis.figures \
        --repeatability <baseline_dir> <post_endurance_dir> <post_impact_dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from experiments.analysis.figstyle import FINGER_COLORS, require_matplotlib, save
from experiments.analysis.load import Run, linear_drift_per, rolling, rolling_band

FINGERS = ("thumb", "index", "middle", "ring")


def figure_endurance(run: Run, out_dir: Path, window: int = 200):
    """Four stacked panels vs elapsed hours: the reliability centrepiece."""

    plt = require_matplotlib()
    t = run.table("cycles.csv")
    hours = t["t_elapsed_s"] / 3600.0
    fig, axes = plt.subplots(4, 1, figsize=(6.8, 8.2), sharex=True)

    # (a) thermal
    ax = axes[0]
    ax.plot(hours, t["temp_max_c"], color="#B91C1C", label="max motor")
    temps = np.vstack([t[k] for k in t if k.startswith("temp_c_m")])
    ax.fill_between(hours, temps.min(0), temps.max(0), color="#B91C1C", alpha=0.15,
                    label="min-max across motors")
    steady = float(np.nanmedian(t["temp_max_c"][hours > hours.max() * 0.5]))
    ax.axhline(steady, ls="--", lw=0.8, color="#444")
    ax.annotate(f"steady state {steady:.0f} °C", (hours.max() * 0.55, steady),
                textcoords="offset points", xytext=(0, -12), fontsize=7)
    ax.set_ylabel("actuator temp (°C)")
    ax.set_title("(a) Thermal")
    ax.legend(loc="lower right")

    # (b) free-pose tracking error -- the clean degradation indicator
    ax = axes[1]
    med, lo, hi = rolling_band(t["open_err_max_rad"] * 1000, window)
    ax.fill_between(hours, lo, hi, color="#1D4ED8", alpha=0.2, label="IQR")
    ax.plot(hours, med, color="#1D4ED8", label="median")
    ax.axhline(2 * np.pi / 4096 * 1000, ls=":", lw=0.8, color="#666",
               label="encoder quantisation")
    ax.set_ylabel("free-pose error (mrad)")
    ax.set_title("(b) Tracking error, open (free) pose")
    ax.legend(loc="upper right")

    # (c) contact-loaded error, plotted separately on purpose
    ax = axes[2]
    med, lo, hi = rolling_band(t["closed_err_max_rad"] * 1000, window)
    ax.fill_between(hours, lo, hi, color="#047857", alpha=0.2)
    ax.plot(hours, med, color="#047857")
    ax.set_ylabel("loaded error (mrad)")
    ax.set_title("(c) Tracking error, closed (contact-loaded) pose "
                 "— moves if the object softens")

    # (d) normalised grasp-force drift
    ax = axes[3]
    fits = []
    for finger in FINGERS:
        key = f"fz_sum_n_{finger}"
        if key not in t:
            continue
        fz = t[key]
        base = np.nanmean(fz[: min(300, len(fz))])
        if not np.isfinite(base) or base == 0:
            continue
        drift = 100.0 * (fz / base - 1.0)
        ax.plot(hours, rolling(drift, window), color=FINGER_COLORS[finger], label=finger)
        fit = linear_drift_per(hours, drift, per=10.0)
        if fit:
            fits.append(f"{finger}: {fit['drift_per']:+.2f} %/10 h")
    if fits:
        # One boxed block, outside the data, rather than labels over the traces.
        ax.text(1.005, 1.0, "\n".join(fits), transform=ax.transAxes,
                va="top", ha="left", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", lw=0.5))
    ax.axhline(0, ls="--", lw=0.8, color="#444")
    ax.set_ylabel("grasp-force drift (%)")
    ax.set_xlabel("elapsed time (h)")
    ax.set_title("(d) Normalised grasp force, open-hand baseline subtracted per cycle")
    ax.legend(loc="lower left", ncol=4)

    fig.tight_layout(rect=(0, 0, 0.84, 1))
    return save(fig, out_dir, "fig_endurance")


def figure_impact(run: Run, out_dir: Path):
    """Overlaid strike traces plus the cumulative residual."""

    plt = require_matplotlib()
    events = run.impact_events()
    if not events:
        raise SystemExit(f"No impact events in {run.path}")

    fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.0))

    # (a) deflection, all strikes overlaid
    ax = axes[0]
    for ev in events:
        rel = (ev["t"] - float(ev["trigger_t"])) * 1000.0
        keep = (rel >= -50) & (rel <= 250)
        pos = ev["pos_rad"][keep]
        base = ev["pos_rad"][rel < 0].mean(axis=0) if (rel < 0).any() else pos[0]
        ax.plot(rel[keep], np.degrees(np.abs(pos - base)).max(axis=1),
                color="#1D4ED8", alpha=0.25, lw=0.8)
    ax.set_ylabel("deflection (deg)")
    ax.set_xlabel("time from contact (ms)")
    ax.set_title(f"(a) Joint deflection, {len(events)} strikes overlaid")

    # (b) current, showing the goal-current plateau
    ax = axes[1]
    limit = run.manifest.get("config", {}).get("goal_current_limit")
    for ev in events:
        rel = (ev["t"] - float(ev["trigger_t"])) * 1000.0
        keep = (rel >= -50) & (rel <= 250)
        ax.plot(rel[keep], np.abs(ev["cur_ma"][keep]).max(axis=1),
                color="#B45309", alpha=0.25, lw=0.8)
    if limit:
        ax.axhline(limit, ls="--", lw=0.9, color="#111",
                   label=f"goal-current limit {limit:.0f} mA")
        ax.legend(loc="lower right")
    ax.set_ylabel("|current| (mA)")
    ax.set_xlabel("time from contact (ms)")
    ax.set_title("(b) Actuator current — saturation is the joint yielding, not resisting")

    # (c) cumulative residual across strikes
    ax = axes[2]
    strikes = run.table("strikes.csv")
    # Signed: a magnitude-only residual climbs even at zero true drift.
    resid_key = "residual_signed_deg" if "residual_signed_deg" in strikes else "residual_max_deg"
    if resid_key in strikes:
        idx = strikes["strike"]
        cum = np.cumsum(strikes[resid_key])
        ax.plot(idx, cum, "o-", color="#B91C1C", ms=3)
        fit = linear_drift_per(idx, cum, per=len(idx))
        if fit:
            ax.annotate(
                f"trend {fit['drift_per']:+.4f} ± {fit['ci95_per']:.4f} deg "
                f"over {len(idx)} strikes",
                (0.02, 0.9), xycoords="axes fraction", fontsize=7)
    ax.axhline(0, ls="--", lw=0.8, color="#444")
    ax.set_ylabel("cumulative residual (deg)")
    ax.set_xlabel("strike index")
    ax.set_title("(c) Cumulative residual offset — the damage indicator")

    fig.tight_layout()
    return save(fig, out_dir, "fig_impact")


def figure_repeatability(runs: List[Run], out_dir: Path):
    """Estimates with error bars at each time point. No per-trial scatter."""

    plt = require_matplotlib()
    from experiments.common.metrics import repeatability_stats

    entries = []
    for run in runs:
        man = run.manifest
        trials = run.table("trials.csv")
        if "dial_mm" not in trials:
            continue
        block = trials.get("block")
        mask = np.array([str(b) == "repeat" for b in block]) if block is not None else np.ones(len(trials["dial_mm"]), bool)
        values = trials["dial_mm"][mask]
        values = values[~np.isnan(values)]
        if values.size < 2:
            continue
        entries.append({
            "phase": man.get("phase", run.path.name),
            "digit": man.get("digit", "?"),
            "stats": repeatability_stats(values),
            "backlash": (man.get("results") or {}).get("backlash"),
        })
    if not entries:
        raise SystemExit("No repeatability trials found")

    digits = sorted({e["digit"] for e in entries})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))

    ax = axes[0]
    for di, digit in enumerate(digits):
        rows = [e for e in entries if e["digit"] == digit]
        xs = np.arange(len(rows)) + di * 0.18
        vals = [r["stats"]["R_3sigma"] for r in rows]
        lo = [3 * (r["stats"].get("std_ci95_low", r["stats"]["std"])) for r in rows]
        hi = [3 * (r["stats"].get("std_ci95_high", r["stats"]["std"])) for r in rows]
        err = np.vstack([np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)])
        ax.errorbar(xs, vals, yerr=err, fmt="o", ms=4, capsize=3, label=digit)
        ax.set_xticks(np.arange(len(rows)) + 0.09)
        ax.set_xticklabels([r["phase"].replace("_", "\n") for r in rows], fontsize=6.5)
    ax.set_ylabel("R = 3σ (mm)")
    ax.set_title("Repeatability (95% CI on σ)")
    ax.legend()

    ax = axes[1]
    for di, digit in enumerate(digits):
        rows = [e for e in entries if e["digit"] == digit and e["backlash"]]
        if not rows:
            continue
        xs = np.arange(len(rows)) + di * 0.18
        vals = [r["backlash"]["backlash_mm"] for r in rows]
        err = [r["backlash"]["ci95_mm"] for r in rows]
        ax.errorbar(xs, vals, yerr=err, fmt="s", ms=4, capsize=3, label=digit)
        ax.set_xticks(np.arange(len(rows)) + 0.09)
        ax.set_xticklabels([r["phase"].replace("_", "\n") for r in rows], fontsize=6.5)
    ax.axhline(0, ls="--", lw=0.8, color="#444")
    ax.set_ylabel("backlash (mm)")
    ax.set_title("Backlash — the sensitive wear metric")
    ax.legend()

    fig.tight_layout()
    return save(fig, out_dir, "fig_repeatability")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endurance", default=None)
    parser.add_argument("--impact", default=None)
    parser.add_argument("--repeatability", nargs="*", default=None)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--window", type=int, default=200)
    args = parser.parse_args(argv)

    out = Path(args.out)
    made = []
    if args.endurance:
        made += figure_endurance(Run(args.endurance), out, window=args.window)
    if args.impact:
        made += figure_impact(Run(args.impact), out)
    if args.repeatability:
        made += figure_repeatability([Run(p) for p in args.repeatability], out)
    if not made:
        parser.error("nothing to do: pass --endurance, --impact or --repeatability")
    for p in made:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

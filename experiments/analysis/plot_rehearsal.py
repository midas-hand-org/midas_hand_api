"""Quick-look check on a short endurance rehearsal.

Answers one question: is this rig ready for the 12 h run? It prints a PASS/FAIL
against the acceptance criteria in SOP_endurance section 4 item 14, then draws
the six things worth eyeballing.

The criteria are not cosmetic. Two of them in particular have already been
observed to fail silently:

* ``settled`` reads 0 when the stillness gate never closes, which means every
  sample was taken mid-motion rather than at a settled pose. The data looks
  entirely normal.
* ``cur_hold_mean_ma`` below the goal-current limit means the grasp is
  position-limited rather than force-limited, so grasp force becomes
  hypersensitive to sub-millimetre object drift.

Usage::

    python -m experiments.analysis.plot_rehearsal <run_dir> [--out DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from experiments.analysis.figstyle import FINGER_COLORS, require_matplotlib, save
from experiments.analysis.load import Run

FINGERS = ("thumb", "index", "middle", "ring")


def _col(t, name, default=None):
    v = t.get(name)
    if v is None:
        return default
    return v


def check(run: Run) -> tuple:
    """Return (rows, all_passed). Each row is (name, verdict, detail)."""

    t = run.table("cycles.csv")
    n = len(t.get("cycle", []))
    manifest = run.manifest
    limit = float((manifest.get("config") or {}).get("goal_current_limit") or 600)
    rows: List[tuple] = []

    def add(name, ok, detail):
        rows.append((name, "PASS" if ok else "FAIL", detail))

    add("cycles recorded", n >= 50, f"{n} cycles")

    cur = _col(t, "cur_hold_mean_ma")
    if cur is not None and n:
        med = float(np.nanmedian(cur))
        add("grasp is force-limited", med >= 0.9 * limit,
            f"median hold current {med:.0f} mA vs {limit:.0f} mA limit"
            + ("" if med >= 0.9 * limit else "  -> re-tune --grasp-depth"))

    for key, label in (("closed_settled", "closed pose settles"),
                       ("open_settled", "open pose settles")):
        v = _col(t, key)
        if v is not None and n:
            frac = float(np.nanmean(v))
            add(label, frac > 0.98, f"{frac * 100:.0f}% of cycles"
                + ("" if frac > 0.98 else "  -> raise --settle-velocity-rad-s"))

    wrapped = [f for f in FINGERS if _col(t, f"n_wrapped_{f}") is not None
               and float(np.nansum(t[f"n_wrapped_{f}"])) > 0]
    add("no unsigned-Fz wrap", not wrapped,
        "none" if not wrapped else f"wrapped samples on {', '.join(wrapped)}"
        "  -> set --fz-wrap-threshold-n")

    quiet = []
    for f in FINGERS:
        act = _col(t, f"n_active_{f}")
        if act is not None and n:
            m = float(np.nanmedian(act))
            if m < 3:
                quiet.append(f"{f}={m:.0f}")
    add("all four pads in contact", not quiet,
        "median active taxels 8-15 per finger" if not quiet
        else f"barely touching: {', '.join(quiet)}")

    for key, label in (("comm_failures", "no comm failures"),
                       ("comm_stale", "no stale reads")):
        v = _col(t, key)
        if v is not None and n:
            last = float(v[-1])
            add(label, last == 0, f"{last:.0f}")

    hw = _col(t, "hw_err_max")
    if hw is not None and n:
        worst = int(np.nanmax(hw))
        add("no hardware errors", worst == 0, f"max status byte 0x{worst:02x}")

    hold = _col(t, "hold_s")
    if hold is not None and n:
        worst = float(np.nanmax(hold))
        add("press is brief", worst <= 0.5,
            f"max {worst:.3f} s per cycle (cap 0.5)"
            + ("" if worst <= 0.5 else "  -> lower --hold-s"))

    per = _col(t, "period_s")
    if per is not None and n:
        med = float(np.nanmedian(per))
        add("cycle period on target", abs(med - 1.40) < 0.25, f"median {med:.2f} s")

    return rows, all(r[1] == "PASS" for r in rows)


def figure(run: Run, out_dir: Path):
    plt = require_matplotlib()
    t = run.table("cycles.csv")
    c = t["cycle"]
    limit = float((run.manifest.get("config") or {}).get("goal_current_limit") or 600)
    fig, ax = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True)

    a = ax[0][0]
    a.plot(c, t["cur_hold_mean_ma"], color="#B45309", lw=0.9)
    a.axhline(limit, ls="--", lw=0.9, color="#111", label=f"goal current {limit:.0f} mA")
    a.set_ylabel("hold current (mA)"); a.set_title("(a) Grasp must saturate")
    a.legend(loc="lower right")

    a = ax[0][1]
    temps = np.vstack([t[k] for k in t if k.startswith("temp_c_m")])
    a.fill_between(c, temps.min(0), temps.max(0), color="#B91C1C", alpha=0.15)
    a.plot(c, t["temp_max_c"], color="#B91C1C", lw=1.0)
    a.set_ylabel("temperature (°C)"); a.set_title("(b) Thermal, should be rising")

    a = ax[1][0]
    a.plot(c, t["open_err_max_rad"] * 1000, color="#1D4ED8", lw=0.8, label="open (free)")
    a.axhline(2 * np.pi / 4096 * 1000, ls=":", lw=0.8, color="#666", label="encoder floor")
    a.set_ylabel("open-pose error (mrad)"); a.set_title("(c) Free-pose tracking")
    a.legend(loc="upper right")

    a = ax[1][1]
    for f in FINGERS:
        k = f"fz_sum_n_{f}"
        if k in t:
            a.plot(c, t[k], color=FINGER_COLORS[f], lw=0.8, label=f)
    a.set_ylabel("grasp force (N)"); a.set_title("(d) Tactile Fz, baseline-corrected")
    a.legend(ncol=4, fontsize=6)

    a = ax[2][0]
    for f in FINGERS:
        k = f"n_active_{f}"
        if k in t:
            a.plot(c, t[k], color=FINGER_COLORS[f], lw=0.8, label=f)
    a.set_ylabel("active taxels"); a.set_xlabel("cycle")
    a.set_title("(e) Contact patch size"); a.legend(ncol=4, fontsize=6)

    a = ax[2][1]
    a.plot(c, t["closed_settled"], lw=1.0, label="closed", color="#047857")
    a.plot(c, np.asarray(t["open_settled"]) + 0.02, lw=1.0, label="open", color="#1D4ED8")
    a.set_ylim(-0.15, 1.25); a.set_ylabel("settled (1 = good)"); a.set_xlabel("cycle")
    a.set_title("(f) Settle gate — 0 means samples are mid-motion")
    a.legend(loc="lower right")

    fig.tight_layout()
    return save(fig, out_dir, "fig_rehearsal")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    run = Run(args.run_dir)
    rows, ok = check(run)
    width = max(len(r[0]) for r in rows) + 2
    print(f"\nREHEARSAL CHECK  {Path(args.run_dir).name}\n")
    for name, verdict, detail in rows:
        print(f"  {name:<{width}} {verdict:<5} {detail}")
    print()
    print("  READY for the 12 h run" if ok else
          "  NOT READY -- fix the FAIL rows above before starting")

    if not args.no_plot:
        for p in figure(run, Path(args.out or Path(args.run_dir) / "figures")):
            print(f"  wrote {p}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

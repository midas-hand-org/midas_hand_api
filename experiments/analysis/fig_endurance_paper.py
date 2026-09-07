"""Publication figure for the endurance run (paper section IV-C).

Four stacked panels on a shared time axis, sized for a single ICRA column.
The ordering carries the argument: the hand is thermally stable (a) and its
free-pose tracking error does not move (b), while the loaded error falls (c)
and grasp force follows it down (d) -- which together attribute the force
decline to the object deforming rather than to the mechanism.

Panel (b) is plotted against the encoder quantisation, because that is the
honest resolution limit: the entire 12 h excursion is two counts wide, so "no
degradation" means "below what this instrument can resolve", not "exactly
zero".

Usage::

    python -m experiments.analysis.fig_endurance_paper <run_dir> <out_stem>
"""
import sys
import numpy as np
from experiments.analysis.figstyle import require_matplotlib
from experiments.analysis.load import Run, rolling, linear_drift_per

RUN = sys.argv[1]
OUT = sys.argv[2]
COL = {"thumb": "#B45309", "index": "#1D4ED8", "middle": "#047857", "ring": "#B91C1C"}
FINGERS = ("thumb", "index", "middle", "ring")
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d8d8d4"

plt = require_matplotlib()
plt.rcParams.update({
    "font.size": 7.2, "axes.titlesize": 7.8, "axes.labelsize": 7.2,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid": True, "grid.alpha": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

r = Run(RUN)
t = r.table("cycles.csv")
h = t["t_elapsed_s"] / 3600.0
n = len(h)
W = 400                                   # rolling window, cycles (~17 min)
COUNT = 2 * np.pi / 4096 * 1000           # one encoder count, mrad

fig, ax = plt.subplots(4, 1, figsize=(3.45, 7.1), sharex=True,
                       gridspec_kw={"hspace": 0.42})

# (a) thermal -------------------------------------------------------------
a = ax[0]
temps = np.vstack([t[k] for k in t if k.startswith("temp_c_m")])
a.fill_between(h, temps.min(0), temps.max(0), color="#B91C1C", alpha=0.10, lw=0)
a.plot(h, t["temp_max_c"], color="#B91C1C", lw=1.3)
steady = float(np.median(t["temp_max_c"][n // 2:]))
a.axhline(49, ls=(0, (4, 3)), lw=0.7, color=MUTED)
a.text(11.8, 49.4, "v1: 49 °C", ha="right", va="bottom", fontsize=6.2, color=MUTED)
a.text(6.0, steady - 3.2, f"steady state {steady:.0f} °C", fontsize=6.8, color="#B91C1C")
a.text(0.35, 34.5, "coolest motor", fontsize=6.2, color=MUTED)
a.set_ylabel("actuator\ntemperature (°C)")
a.set_ylim(31, 52)
a.set_title("(a)  Thermal equilibrium reached in ~1 h", loc="left", color=INK)

# (b) free-pose error — the result ----------------------------------------
b = ax[1]
y = t["open_err_max_rad"] * 1000
yr = rolling(y, W)
mid = float(np.nanmedian(yr))
b.axhspan(mid - COUNT, mid + COUNT, color="#1D4ED8", alpha=0.09, lw=0)
b.plot(h, yr, color="#1D4ED8", lw=1.3)
lo, hi = np.nanmedian(y[:500]), np.nanmedian(y[-500:])
span = (np.nanmax(yr) - np.nanmin(yr)) / COUNT
b.text(0.30, mid + COUNT * 1.55, "± one encoder count", fontsize=6.2, color="#1D4ED8")
b.text(4.6, 17.05,
       f"{lo:.1f} → {hi:.1f} mrad across 17,028 cycles;\n"
       f"total excursion {span:.0f} encoder counts",
       fontsize=6.6, color=INK, va="bottom")
b.set_ylabel("free-pose\ntracking error (mrad)")
b.set_ylim(16.6, 24.2)
b.set_title("(b)  No measurable degradation", loc="left", color=INK)

# (c) loaded error — the object crushing ----------------------------------
c = ax[2]
yc = t["closed_err_max_rad"] * 1000
c.plot(h, rolling(yc, W), color="#047857", lw=1.3)
f = linear_drift_per(h, yc, per=12.0)
c.annotate(f"{f['drift_per']:+.1f} mrad / 12 h:\nfingers reach steadily deeper",
           xy=(0.42, 0.62), xycoords="axes fraction", fontsize=6.8, color="#047857")
c.set_ylabel("loaded\ntracking error (mrad)")
c.set_title("(c)  The object is deforming, not the hand", loc="left", color=INK)

# (d) grasp force ---------------------------------------------------------
d = ax[3]
for name in FINGERS:
    v = t[f"fz_sum_n_{name}"]
    base = np.nanmedian(v[:500])
    pct = rolling(100.0 * (v / base - 1.0), W)
    d.plot(h, pct, color=COL[name], lw=1.2)
    d.annotate(name, xy=(12.05, pct[~np.isnan(pct)][-1]), fontsize=6.4,
               color=COL[name], va="center", annotation_clip=False)
d.axhline(0, ls=(0, (4, 3)), lw=0.7, color=MUTED)
d.set_ylabel("grasp force,\nnormalised (%)")
d.set_xlabel("elapsed time (h)")
d.set_xlim(0, 12)
d.set_title("(d)  Grasp force follows the object, not wear", loc="left", color=INK)

for a_ in ax:
    a_.set_axisbelow(True)
    a_.grid(axis="y")
    a_.grid(axis="x", alpha=0.5)

fig.savefig(OUT + ".pdf", bbox_inches="tight", dpi=300)
fig.savefig(OUT + ".png", bbox_inches="tight", dpi=220)
print("wrote", OUT + ".pdf/.png")

"""Draft reliability figure for paper section IV-C (five panels, single column).

Panels (a)-(d) share the 12 h time axis; (e) is the before/after fingertip
repeatability from the dial indicator and is a PLACEHOLDER until ``dial_mm``
has been transcribed from the videos.

(a) actuator temperature + event rug (tactile reconnects; bus had none)
(b) unloaded servo tracking error against the encoder count
(c) servo effort at the grasp pose, indexed to the first hour: loaded
    tracking error, hold current, and force per unit current on the
    load-bearing finger
(d) grasp force per finger in newtons, with a standard-linear-solid
    relaxation model fitted to the load-bearing (middle) contact
(e) repeatability before vs after -- placeholder

Usage::

    python -m experiments.analysis.fig_reliability_v2 <run_dir> <out_stem>
"""
import json
import sys
from datetime import datetime

import numpy as np
from scipy.optimize import curve_fit

from experiments.analysis.figstyle import FINGER_COLORS as COL, PHASE_COLORS, require_matplotlib
from experiments.analysis.load import Run, rolling

RUN = sys.argv[1]
OUT = sys.argv[2]
FINGERS = ("thumb", "index", "middle", "ring")
INK, MUTED, GRID, FAINT = "#1a1a1a", "#5a5a5a", "#d8d8d4", "#9a9a96"

plt = require_matplotlib()
plt.rcParams.update({
    "font.size": 7.0, "axes.titlesize": 7.6, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.3,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid": True, "grid.alpha": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.fontset": "dejavusans",
})

r = Run(RUN)
t = r.table("cycles.csv")
h = t["t_elapsed_s"] / 3600.0
n = len(h)
W = 400                                   # rolling window, cycles (~17 min)
COUNT = 2 * np.pi / 4096 * 1000           # one encoder count, mrad
first_hour = h < 1.0
last_hour = h > 11.0

# Events -> elapsed hours -----------------------------------------------------
t0_wall = datetime.fromisoformat(r.manifest.get("started_at", "2026-09-07T02:18:52")) \
    if isinstance(r.manifest.get("started_at"), str) else None
if t0_wall is None:
    # fall back to first wall-clock sample in cycles.csv
    t0_wall = datetime.fromtimestamp(float(t["t_wall"][0]))
reconnects = []
for ev in r.events():
    if ev.get("kind") == "TACTILE_RECONNECT":
        reconnects.append((datetime.fromisoformat(ev["at"]) - t0_wall).total_seconds() / 3600.0)
lost = int(n - np.nansum(t["tactile_ok"]))
reads = int(np.nanmax(t["comm_reads"])) if "comm_reads" in t else 0
fails = int(np.nansum(t["comm_failures"])) + int(np.nansum(t["comm_stale"]))

# Figure ----------------------------------------------------------------------
fig = plt.figure(figsize=(3.45, 9.0))
outer = fig.add_gridspec(2, 1, height_ratios=[4.4, 1.15], hspace=0.24)
gs = outer[0].subgridspec(4, 1, height_ratios=[1.0, 1.0, 1.05, 1.35], hspace=0.50)
axA = fig.add_subplot(gs[0])
axB = fig.add_subplot(gs[1], sharex=axA)
axC = fig.add_subplot(gs[2], sharex=axA)
axD = fig.add_subplot(gs[3], sharex=axA)
axE = fig.add_subplot(outer[1])
for a_ in (axA, axB, axC):
    plt.setp(a_.get_xticklabels(), visible=False)
    a_.tick_params(axis="x", length=0)

# (a) thermal + event rug -------------------------------------------------------
a = axA
temps = np.vstack([t[k] for k in t if k.startswith("temp_c_m")])
a.fill_between(h, temps.min(0), temps.max(0), color="#B91C1C", alpha=0.10, lw=0)
a.plot(h, t["temp_max_c"], color="#B91C1C", lw=1.3)
steady = float(np.median(t["temp_max_c"][n // 2:]))
a.axhline(49, ls=(0, (4, 3)), lw=0.7, color=MUTED)
a.text(11.85, 49.5, "v1: 49 °C", ha="right", va="bottom", fontsize=6.0, color=MUTED)
a.text(6.0, steady - 3.6, f"hottest motor, steady {steady:.0f} °C", fontsize=6.6, color="#B91C1C")
a.text(0.3, 33.6, "coolest motor", fontsize=6.0, color=MUTED)
# rug: one tick per tactile-board re-sync; the bus had nothing to plot
for x in reconnects:
    a.plot([x, x], [30.6, 32.0], color=MUTED, lw=0.7, solid_capstyle="butt")
a.text(0.3, 29.6, f"tactile board re-sync ×{len(reconnects)} ({lost} cycle lost)   ·   bus: {fails} errors",
       fontsize=5.9, color=MUTED, va="top")
a.set_ylabel("actuator\ntemperature (°C)")
a.set_ylim(26.0, 52)
a.set_yticks([35, 40, 45, 50])
a.set_title("(a)  Thermal equilibrium in 1 h, zero interventions", loc="left", color=INK)

# (b) unloaded tracking error -------------------------------------------------------
b = axB
y = t["open_err_max_rad"] * 1000
yr = rolling(y, W)
mid = float(np.nanmedian(yr))
b.axhspan(mid - COUNT, mid + COUNT, color="#1D4ED8", alpha=0.09, lw=0)
b.plot(h, yr, color="#1D4ED8", lw=1.3)
lo, hi = np.nanmedian(y[:500]), np.nanmedian(y[-500:])
span = (np.nanmax(yr) - np.nanmin(yr)) / COUNT
b.text(0.3, mid + COUNT * 1.5, "± one encoder count", fontsize=6.0, color="#1D4ED8")
b.text(4.6, 17.0,
       f"{lo:.1f} → {hi:.1f} mrad over {n:,} cycles;\n"
       f"total excursion {span:.0f} encoder counts",
       fontsize=6.4, color=INK, va="bottom")
b.set_ylabel("unloaded tracking\nerror (mrad)")
b.set_ylim(16.6, 24.2)
b.set_title("(b)  Servo tracking unchanged to encoder resolution", loc="left", color=INK)

# (c) servo effort at the grasp pose, indexed ----------------------------------------
c = axC
def indexed(v):
    base = np.nanmedian(v[first_hour])
    return 100.0 * rolling(v, W) / base
err_l = t["closed_err_rms_rad"]
cur = t["cur_hold_mean_ma"]
# force per unit current on the load-bearing finger (middle: MCP pitch + PIP motors)
i_mid = np.abs(t["cur_hold_ma_m07"]) + np.abs(t["cur_hold_ma_m08"])
fpi = t["fz_sum_n_middle"] / i_mid
series = [
    ("loaded tracking error", indexed(err_l), "#047857"),
    ("hold current", indexed(cur), "#7C3AED"),
    ("force per mA, middle", indexed(fpi), INK),
]
for k, (label, v, colr) in enumerate(series):
    c.plot(h, v, color=colr, lw=1.2 if colr != INK else 0.9,
           ls="-" if colr != INK else (0, (3, 2)))
    end = v[~np.isnan(v)][-1]
    # stacked in-panel key, lower left, where no series passes
    c.plot([0.35, 0.95], [86.5 - 3.6 * k] * 2, color=colr, lw=1.2 if colr != INK else 0.9,
           ls="-" if colr != INK else (0, (3, 2)))
    c.text(1.2, 86.5 - 3.6 * k, f"{label}   {end - 100:+.0f}%", fontsize=6.1, color=colr, va="center")
c.axhline(100, lw=0.6, color=MUTED, ls=(0, (4, 3)))
c.set_ylabel("at grasp pose,\nindexed to hour 1 (%)")
c.set_ylim(76, 112)
c.set_yticks([80, 90, 100, 110])
c.set_title("(c)  Fingers reach deeper with less effort", loc="left", color=INK)

# (d) grasp force + box relaxation model ---------------------------------------------
d = axD
def sls(tt, f_inf, df, tau):
    """Standard-linear-solid stress relaxation at constant displacement."""
    return f_inf + df * np.exp(-tt / tau)

fit_from = 0.5                              # exclude initial seating transient
LABEL_Y = {"middle": +1.6, "ring": +1.4, "index": -1.3, "thumb": -1.3}   # offset from line end, N
for name in FINGERS:
    v = t[f"fz_sum_n_{name}"]
    vr = rolling(v, W)
    heavy = name == "middle"
    d.plot(h, vr, color=COL[name], lw=1.4 if heavy else 0.9, alpha=1.0 if heavy else 0.75)
    end = vr[~np.isnan(vr)][-1]
    d.text(11.85, end + LABEL_Y[name], name, fontsize=6.2, color=COL[name], ha="right", va="center")

vm = rolling(t["fz_sum_n_middle"], W)
m = (h >= fit_from) & np.isfinite(vm)
p, _ = curve_fit(sls, h[m], vm[m], p0=[vm[m][-1], vm[m][0] - vm[m][-1], 5.0], maxfev=50000)
yh = sls(h[m], *p)
r2 = 1 - np.sum((vm[m] - yh) ** 2) / np.sum((vm[m] - vm[m].mean()) ** 2)
hf = np.linspace(fit_from, 12, 300)
d.plot(hf, sls(hf, *p), color=INK, lw=0.9, ls=(0, (4, 2)))
d.axhline(p[0], lw=0.5, color=FAINT, ls=(0, (1, 2)))
d.text(7.6, p[0] - 0.7, r"$F_\infty$ = " + f"{p[0]:.1f} N", fontsize=6.0, color=MUTED, ha="right", va="top")
d.text(4.3, 22.2,
       "box relaxation (SLS):  " + r"$F(t) = F_\infty + \Delta F\,e^{-t/\tau}$" + "\n"
       + rf"$\tau$ = {p[2]:.1f} h,  $\Delta F$ = {p[1]:.1f} N,  $R^2$ = {r2:.2f}",
       fontsize=6.2, color=INK, va="bottom")
d.set_ylabel("grasp force,\nsummed $F_z$ (N)")
d.set_xlabel("elapsed time (h)")
d.set_xlim(0, 12)
d.set_xticks(range(0, 13, 2))
d.set_ylim(0, 27.5)
d.set_title("(d)  Grasp force follows the object relaxing", loc="left", color=INK)

# (e) repeatability placeholder ----------------------------------------------------------
e = axE
digits = ["thumb", "index", "middle", "ring"]
xs = np.arange(len(digits))
wbox = 0.32
for i, dg in enumerate(digits):
    for k, (phase, dx) in enumerate((("baseline", -wbox / 2 - 0.02), ("post_endurance", wbox / 2 + 0.02))):
        e.add_patch(plt.Rectangle((xs[i] + dx - wbox / 2, 0.02), wbox, 0.05,
                                  facecolor="none", edgecolor=PHASE_COLORS[phase],
                                  lw=0.8, ls=(0, (3, 2)), hatch="////", alpha=0.55))
e.set_xticks(xs)
e.set_xticklabels(digits)
e.set_xlim(-0.6, len(digits) - 0.4)
e.set_ylim(0, 0.10)
e.set_ylabel("fingertip repeatability\n$R = 3s$ (mm), $n$ = 100")
e.text(0.5, 0.60, "PLACEHOLDER — dial-indicator readings\nnot yet transcribed from video",
       transform=e.transAxes, ha="center", va="center", fontsize=7.0, color="#B91C1C",
       bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#B91C1C", lw=0.7))
from matplotlib.lines import Line2D
e.legend(handles=[Line2D([], [], color=PHASE_COLORS["baseline"], lw=1.4, label="before"),
                  Line2D([], [], color=PHASE_COLORS["post_endurance"], lw=1.4, label="after 12 h")],
         loc="upper right", frameon=False, ncol=2, handlelength=1.4, columnspacing=1.0)
e.set_title("(e)  Fingertip repeatability before vs after", loc="left", color=INK)

for a_ in (axA, axB, axC, axD, axE):
    a_.set_axisbelow(True)
    a_.grid(axis="y")
    a_.grid(axis="x", alpha=0.5)
e.grid(axis="x", visible=False)

fig.savefig(OUT + ".pdf", bbox_inches="tight", dpi=300)
fig.savefig(OUT + ".png", bbox_inches="tight", dpi=250)
print("wrote", OUT + ".pdf/.png")
print(f"SLS fit (middle, from {fit_from} h): F_inf={p[0]:.2f} N  dF={p[1]:.2f} N  tau={p[2]:.2f} h  R2={r2:.3f}")
print("reconnects (h):", np.round(reconnects, 2))

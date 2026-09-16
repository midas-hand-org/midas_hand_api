"""Publication figure for the pendulum impact test (paper section IV-A).

Three panels sized for a single ICRA column. The order carries the argument:
the struck joint deflects and returns (a) while the actuator current stays well
inside its limit (b), so the joint yields rather than resists; the external
"no damage" check, dial-indicator repeatability before and after the block (c),
is drawn from the two dial batteries when given, else as a placeholder.
The encoder-side settled-pose trend is deliberately not plotted: it resolves
drift only to a few encoder counts, and the dial is seventy times sharper.
``campaign.py`` still reports it.

Only usable strikes are drawn: the run's ``exclusions.yaml`` removes noted
misses and glancing hits, exactly as ``campaign.py`` does for the numbers.

Usage::

    python -m experiments.analysis.fig_impact_paper <impact_run_dir> \
        --before <post_endurance repeatability run> --after <post_impact repeatability run> \
        [--out <dir>] [--height-in <inches>]

Without ``--before/--after`` panel (c) is drawn as a placeholder. ``--height-in``
defaults to 4.9; 3.78 gives a saved page 80 % as tall for a tighter column.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from experiments.analysis.campaign import impact_summary, usable_strike_mask
from experiments.analysis.figstyle import PHASE_COLORS, apply_ieee_style, require_matplotlib, save
from experiments.analysis.load import Run
from experiments.common.metrics import repeatability_stats

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("run")
_ap.add_argument("--before", default=None, help="repeatability run before the block (post_endurance)")
_ap.add_argument("--after", default=None, help="repeatability run after the block (post_impact)")
_ap.add_argument("--out", default=None)
_ap.add_argument("--height-in", type=float, default=4.9,
                 help="figure height in inches. 4.9 is the original; 3.78 makes the saved page 80 %% as tall.")
_args = _ap.parse_args()
RUN = Path(_args.run)
OUT = Path(_args.out) if _args.out else RUN / "figures"

#: Fixed order and hue per joint of the struck finger; the captured motors are
#: (PIP, MCP flex, MCP abduct). Validated as a categorical triple.
JOINTS = ("PIP", "MCP", "ABD")
JOINT_COL = {"PIP": "#1D4ED8", "MCP": "#047857", "ABD": "#B45309"}
INK, MUTED, GRID, FAINT = "#1a1a1a", "#5a5a5a", "#d8d8d4", "#ececea"
COUNT_DEG = np.degrees(2 * np.pi / 4096)  # one encoder count

plt = require_matplotlib()
apply_ieee_style(plt)
NOTE = 8.0  # annotation size: never below the 8 pt IEEE caption
plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid": True, "grid.alpha": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False,
})

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
run = Run(RUN)
summary = impact_summary(run)
manifest = run.manifest
pendulum = manifest.get("pendulum") or {}
limit_ma = float((manifest.get("config") or {}).get("goal_current_limit") or 600)
strikes = run.table("strikes.csv")
rule_path = RUN / "exclusions.yaml"
rule = yaml.safe_load(rule_path.read_text()) if rule_path.exists() else {}
keep = usable_strike_mask(strikes, rule)
events = [e for e, k in zip(run.impact_events(), keep) if k]
if not events:
    raise SystemExit(f"no usable strike windows in {RUN}")

grid_ms = np.arange(-20.0, 251.0, 1.0)


def on_grid(ev, channel, col):
    """One channel of one strike resampled onto the common time grid (ms)."""
    rel = (ev["t"] - float(ev["trigger_t"])) * 1000.0
    y = np.asarray(ev[channel])[:, col]
    return np.interp(grid_ms, rel, y, left=np.nan, right=np.nan)


def deflection_deg(ev, col):
    rel = ev["t"] - float(ev["trigger_t"])
    pos = ev["pos_rad"][:, col]
    base = pos[(rel < -0.05) & (rel > -1.5)].mean()
    # Flexion is negative in motor space, so a palmar strike that extends the
    # joint reads positive here.
    return np.degrees(on_grid(ev, "pos_rad", col) - base)


defl = {j: np.array([deflection_deg(ev, i) for ev in events]) for i, j in enumerate(JOINTS)}
curr = {j: np.array([np.abs(on_grid(ev, "cur_ma", i)) for ev in events]) for i, j in enumerate(JOINTS)}

n = len(events)

# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(3.5, _args.height_in))  # IEEE single column is 3.5 in
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95],
                      left=0.15, right=0.985, top=0.95, bottom=0.085, wspace=0.66, hspace=0.50)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_d = fig.add_subplot(gs[1, 0])   # (c) repeatability
ax_e = fig.add_subplot(gs[1, 1])   # (d) test setup schematic, tall

# (a) deflection: every usable strike faint, the median bold, MCP median thin
for tr in defl["PIP"]:
    ax_a.plot(grid_ms, tr, color=JOINT_COL["PIP"], alpha=0.12, lw=0.6)
med_pip = np.nanmedian(defl["PIP"], axis=0)
med_mcp = np.nanmedian(defl["MCP"], axis=0)
ax_a.plot(grid_ms, med_pip, color=JOINT_COL["PIP"], lw=1.4, label="PIP")  # the struck joint; say so in the caption
ax_a.plot(grid_ms, med_mcp, color=JOINT_COL["MCP"], lw=1.0, label="MCP")
ax_a.axhline(0, color=MUTED, lw=0.5)
peak = summary.get("deflection_mean_deg") or float(np.nanmax(med_pip))
sd = summary.get("deflection_sd_deg") or 0.0
i_pk = int(np.nanargmax(med_pip))
ax_a.annotate(f"{peak:.1f} $\\pm$ {sd:.1f}°", xy=(float(grid_ms[i_pk]), float(med_pip[i_pk])),
              xytext=(-14, 9.0), fontsize=NOTE, color=INK, va="center", ha="left",
              arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
# No recovery annotation: recovery_s in strikes.csv is the FIRST re-entry into a
# 1.15 deg band on the way down (~80 ms), before the -1.8 deg undershoot, so it
# is not a settling time and would mislabel the trace. Settling (last exit from
# +/-1 deg, ~165 ms median) is stated in the text instead of on the panel.
lo = min(-1.5, float(np.nanmin(np.nanmedian(defl["PIP"], axis=0))) - 0.8)
ax_a.set_xlim(-20, 250)
ax_a.set_ylim(lo, max(10.4, float(np.nanmax(defl["PIP"])) + 2.5))
ax_a.set_xticks([0, 100, 200])
ax_a.set_yticks([-2, 0, 2, 4, 6, 8])
ax_a.set_xlabel("Time from trigger (ms)")
ax_a.set_ylabel("Deflection (deg)")
ax_a.set_title("(a) Joint deflection", loc="center")
ax_a.legend(loc="upper right", handlelength=1.2, labelspacing=0.2, borderaxespad=0.2)

# (b) current on the struck joint's motor, against the goal-current limit
for tr in curr["PIP"]:
    ax_b.plot(grid_ms, tr, color=JOINT_COL["PIP"], alpha=0.12, lw=0.6)
ax_b.plot(grid_ms, np.nanmedian(curr["PIP"], axis=0), color=JOINT_COL["PIP"], lw=1.4)
ax_b.axhline(limit_ma, color=INK, ls=(0, (4, 2)), lw=0.8)
ax_b.text(245, limit_ma - 15, f"{limit_ma:.0f} mA limit", ha="right", va="top", fontsize=NOTE, color=INK)
# The peak-current numbers (262 mA mean, 44 % of the limit) are stated in the
# text rather than on the panel: the dashed limit and the curve below it already
# carry the point, and a second annotation crowds a 1.7 in wide axis.
ax_b.set_xlim(-20, 250)
ax_b.set_ylim(0, limit_ma * 1.1)
ax_b.set_xticks([0, 100, 200])
ax_b.set_yticks([0, 200, 400, 600])
ax_b.set_xlabel("Time from trigger (ms)")
ax_b.set_ylabel("PIP motor current (mA)")
ax_b.set_title("(b) Actuator effort", loc="center")

# (c) dial-indicator repeatability before vs after the block
def dial_values(path):
    """The 100 'repeat' dial readings of one battery, in mm; None if not transcribed."""
    if not path:
        return None, None
    run_r = Run(path)
    trials = run_r.table("trials.csv")
    if "dial_mm" not in trials:
        return None, run_r
    block = trials.get("block")
    mask = np.array([str(b) == "repeat" for b in block]) if block is not None else np.ones(len(trials["dial_mm"]), bool)
    vals = np.asarray(trials["dial_mm"], dtype=float)[mask]
    vals = vals[np.isfinite(vals)]
    return (vals if vals.size >= 2 else None), run_r


before, before_run = dial_values(_args.before)
after, after_run = dial_values(_args.after)

if before is not None and after is not None:
    # Two histograms of the deviation from each battery's own mean. The indicator
    # is re-mounted between sessions, so only the spread is comparable, and the
    # spread is the whole message: same width before and after.
    dev_b = (before - before.mean()) * 1000.0
    dev_a = (after - after.mean()) * 1000.0
    st_b, st_a = repeatability_stats(before), repeatability_stats(after)
    from scipy.stats import gaussian_kde

    edge = np.ceil(max(np.abs(dev_b).max(), np.abs(dev_a).max()) / 5.0) * 5.0 + 5.0
    xs = np.linspace(-edge, edge, 600)
    _peak = 0.0
    for dev, st, col, label in (
        (dev_b, st_b, PHASE_COLORS["baseline"], "before impact"),      # blue
        (dev_a, st_a, PHASE_COLORS["post_impact"], f"after {n} impacts"),  # red
    ):
        # Readings are quantised to 1.27 µm, so a fixed 3 µm kernel rather than
        # Scott's rule, which would draw the quantisation as ripples.
        kde = gaussian_kde(dev, bw_method=3.0 / dev.std(ddof=1))
        ys = kde(xs)
        _peak = max(_peak, float(ys.max()))
        ax_d.fill_between(xs, 0, ys, color=col, alpha=0.18, lw=0)
        ax_d.plot(xs, ys, color=col, lw=1.4,
                  label=f"{label}\n$\\sigma$ = {st['std'] * 1e3:.1f} µm")
    ax_d.axvline(0, color=MUTED, lw=0.5)
    ax_d.set_xlim(-edge, edge)
    ax_d.set_ylim(0, _peak * 2.1)  # provisional; re-set below from the legend's rendered edge
    ax_d.set_yticks([])
    ax_d.set_xlabel("Fingertip position $-$ mean (µm)")
    ax_d.set_ylabel("Density")
    ax_d.grid(False)
    ax_d.set_xticks([-40, -20, 0, 20, 40])
    _leg = ax_d.legend(loc="upper left", handlelength=1.2, labelspacing=0.5, borderaxespad=0.2,
                       frameon=True, framealpha=1.0, edgecolor="none", facecolor="white")
    ax_d.set_title("(c) Repeatability, 100 trials", loc="center")
else:
    _leg, _peak = None, 0.0
    ax_d.set_axis_off()
    ax_d.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax_d.transAxes, fill=False,
                                 ls=(0, (3, 2)), lw=0.7, ec=MUTED))
    ax_d.text(0.5, 0.62, "dial-indicator repeatability R = 3σ, before vs after the block: "
                         "ring (struck) and middle (control)",
              transform=ax_d.transAxes, ha="center", va="center", fontsize=6.2, color=INK, wrap=True)
    ax_d.text(0.5, 0.22, "pending needle readings from video", transform=ax_d.transAxes, ha="center", va="center",
              fontsize=5.9, color=MUTED, style="italic")
    ax_d.set_title("(c) Repeatability before / after", loc="center")

# (d) the test setup, as line art in the figure's own font. Not to scale: the
# hand is enlarged so the struck pad is legible next to a 533 mm rod. The hand
# stands upright on its mount with the fingertip pad at the bottom of the swing.
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

ax = ax_e
ax.set_aspect("equal")
ax.set_axis_off()
ax.set_xlim(-3.4, 5.1)
ax.set_ylim(-0.3, 10.6)
LW = 1.0
pivot = np.array([2.0, 9.3])
length = 4.7
tip = pivot + np.array([0.0, -length])                     # rod vertical at impact
theta = np.radians(60.0)
release = pivot + length * np.array([-np.sin(theta), -np.cos(theta)])
# stand and pivot bolt
ax.plot([0.9, 3.1], [10.2, 10.2], color=INK, lw=LW)
ax.plot([pivot[0], pivot[0]], [pivot[1] + 0.18, 10.2], color=INK, lw=LW)
# bench, mount, and the hand standing upright with the finger pointing up
ax.plot([-0.6, 4.7], [0.0, 0.0], color=INK, lw=LW)
ax.add_patch(Rectangle((1.55, 0.0), 2.2, 0.6, fill=False, ec=INK, lw=LW))        # vise / angle plate
ax.add_patch(FancyBboxPatch((1.15, 0.6), 3.0, 1.6, boxstyle="round,pad=0.02,rounding_size=0.3",
                            fill=False, ec=INK, lw=LW))                            # palm
ax.add_patch(FancyBboxPatch((2.28, 2.2), 0.86, 1.45, boxstyle="round,pad=0.02,rounding_size=0.35",
                            fill=False, ec=INK, lw=LW))                            # middle phalanx
ax.add_patch(FancyBboxPatch((2.28, 3.65), 0.8, 1.55, boxstyle="round,pad=0.02,rounding_size=0.38",
                            fill=True, fc="#e9e9e6", ec=INK, lw=LW))               # distal, pad faces the rod
# rod at release (dashed) and at impact (solid), striker cap on both
ax.plot([pivot[0], release[0]], [pivot[1], release[1]], color=MUTED, lw=LW, ls=(0, (3, 2)))
ax.add_patch(Circle(release, 0.22, fill=False, ec=MUTED, lw=LW, ls=(0, (3, 2))))
ax.plot([pivot[0], tip[0]], [pivot[1], tip[1] + 0.22], color=INK, lw=LW * 1.7)
ax.add_patch(Circle(tip, 0.22, fill=True, fc="white", ec=INK, lw=LW))
ax.add_patch(Circle(pivot, 0.18, fill=True, fc="white", ec=INK, lw=LW))
# swing arc with arrow head, and the release angle
r_arc = 2.6
ax.add_patch(Arc(pivot, 2 * r_arc, 2 * r_arc, angle=0.0, theta1=213.0, theta2=266.0, color=MUTED, lw=LW))
ax.annotate("", xy=pivot + r_arc * np.array([-np.sin(np.radians(3.0)), -np.cos(np.radians(3.0))]),
            xytext=pivot + r_arc * np.array([-np.sin(np.radians(9.0)), -np.cos(np.radians(9.0))]),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=LW, mutation_scale=7))
ax.text(pivot[0] - 0.95, pivot[1] - 1.75, "60°", fontsize=NOTE, color=INK, ha="center", va="center")
# labels; the rod's mass and length are in the caption
ax.text(pivot[0] + 0.4, pivot[1] + 0.3, "pivot", fontsize=NOTE, color=INK, ha="left", va="center")
ax.text(pivot[0] + 0.35, pivot[1] - 2.3, "rod", fontsize=NOTE, color=INK, ha="left", va="center")
ax.text(release[0] - 0.9, release[1] - 0.45, "release", fontsize=NOTE, color=MUTED, ha="left", va="top")
# part labels sit in the empty left flank, so nothing spills past the right edge
ax.text(2.05, 3.95, "fingertip", fontsize=NOTE, color=INK, ha="right", va="center")  # below the striker cap
ax.text(0.8, 1.4, "hand", fontsize=NOTE, color=INK, ha="right", va="center")
ax.text(1.2, 0.3, "mount", fontsize=NOTE, color=MUTED, ha="right", va="center")
ax.set_title("(d) Test setup", loc="center")

# ---------------------------------------------------------------------------
# post-layout fixes; both need a rendered figure
# ---------------------------------------------------------------------------
fig.canvas.draw()
_r = fig.canvas.get_renderer()
# (c): the legend is positioned in axes coordinates, so its rendered bottom edge
# sets the y-limit: the taller peak stays 6 % of the axis height below it at any
# figure height, instead of a fixed headroom factor that fits only one height.
if _leg is not None:
    _lb = _leg.get_window_extent(_r).transformed(ax_d.transAxes.inverted())
    ax_d.set_ylim(0, _peak / max(_lb.y0 - 0.06, 0.30))
# (d): centre the schematic on panel (c)'s full extent, x-label included, rather
# than on the bare axes box, which left it sitting high. The box is stretched down
# to (c)'s tight bottom and the limits are widened to fill it at equal aspect, so
# the drawing keeps its scale and the title stays level with (c)'s.
_bb_c = ax_d.get_tightbbox(_r).transformed(fig.transFigure.inverted())
_pe = ax_e.get_position(original=True)
_box = [_pe.x0, _bb_c.y0, _pe.width, _pe.y1 - _bb_c.y0]
_w_in, _h_in = _box[2] * fig.get_figwidth(), _box[3] * fig.get_figheight()
_x0, _x1 = ax_e.get_xlim()
_y0, _y1 = ax_e.get_ylim()
_xc, _yc = 0.5 * (_x0 + _x1), 0.5 * (_y0 + _y1)
_H = (_x1 - _x0) * _h_in / _w_in            # data height that fills the box at equal aspect
# Centre the drawing on (c)'s visible extent, title top to x-label bottom, rather
# than on the box centre: the title sits above the box, so the two differ by half
# its height. Positive shift = the drawing must sit above the box centre.
_shift = (0.5 * (_bb_c.y0 + _bb_c.y1) - (_box[1] + 0.5 * _box[3])) * fig.get_figheight() * (_x1 - _x0) / _w_in
ax_e.set_position(_box)
if _H >= (_y1 - _y0):
    ax_e.set_ylim(_yc - _shift - _H / 2, _yc - _shift + _H / 2)
else:
    _W = (_y1 - _y0) * _w_in / _h_in
    ax_e.set_xlim(_xc - _W / 2, _xc + _W / 2)

paths = save(fig, OUT, "fig_impact_paper")
for p in paths:
    print("wrote", p)

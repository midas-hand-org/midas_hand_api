"""Shared figure setup. matplotlib is imported lazily and only here."""

from __future__ import annotations

#: One colour per digit, used consistently across every figure in the paper.
FINGER_COLORS = {
    "thumb": "#B45309",
    "index": "#1D4ED8",
    "middle": "#047857",
    "ring": "#B91C1C",
}
PHASE_COLORS = {
    "baseline": "#1D4ED8",
    "post_endurance": "#B45309",
    "post_impact": "#B91C1C",
}


def require_matplotlib():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "Plotting needs matplotlib. Install it with:\n"
            "    pip install -e '.[analysis]'"
        ) from exc
    matplotlib.use("Agg")  # headless, so this works over ssh
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.2,
        }
    )
    return plt


def apply_ieee_style(plt) -> None:
    """Text conventions for an IEEE conference figure (IEEEtran).

    Times-compatible serif to match the body text: Nimbus Roman (URW Times),
    then Liberation Serif (Times New Roman metrics), then STIX. Text no smaller
    than the 8 pt caption at final size, mathtext in STIX so Greek and symbols
    match, and TrueType (Type 42) embedding so IEEE PDF eXpress does not reject
    Type 3 fonts. Call after :func:`require_matplotlib`.
    """

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0, "axes.titlesize": 8.0, "axes.labelsize": 8.0,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def save(fig, out_dir, stem: str) -> list:
    """Write PDF (for LaTeX) and PNG (for slides)."""

    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        paths.append(p)
    return paths

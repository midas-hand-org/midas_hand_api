"""Per-cycle aggregation. Pure numpy, no hardware, no I/O."""

from __future__ import annotations

import csv
from functools import lru_cache
from importlib import resources
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

#: Packaged taxel geometry, by taxel count.
_GEOMETRY_FILES = {
    52: "paxini_fingertip_15mm_52pts.csv",
    127: "paxini_fingertip_26mm_127pts.csv",
}


@lru_cache(maxsize=4)
def taxel_geometry(n_points: int) -> np.ndarray:
    """Return the (N, 3) taxel coordinates in millimetres.

    Note the pad is a curved 3-D cap, not a plane: measured nearest-neighbour
    pitch is ~2.8 mm for the 52-point fingertip and ~2.5 mm for the 127-point
    thumb. Each taxel's "Fz" is a *local* normal, so a sum over taxels adds
    vectors that do not share a direction -- which is why grasp force is
    reported as normalised drift rather than newtons.
    """

    filename = _GEOMETRY_FILES.get(int(n_points))
    if filename is None:
        raise KeyError(f"No packaged geometry for {n_points} taxels")
    resource = resources.files("midas_hand_api").joinpath("assets", filename)
    with resources.as_file(resource) as path:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    return np.array([[float(r["X"]), float(r["Y"]), float(r["Z"])] for r in rows])


def tactile_channels(
    fz: Mapping[str, np.ndarray],
    baseline: Optional[Mapping[str, np.ndarray]] = None,
    *,
    active_threshold_n: float = 0.2,
    wrap_threshold_n: float = 20.0,
) -> Dict[str, Dict[str, float]]:
    """Reduce one tactile frame to per-finger scalars.

    Returns, per finger:
        ``fz_sum_n``      -- summed baseline-corrected normal force
        ``fz_max_n``      -- largest single-taxel reading
        ``n_active``      -- taxels above ``active_threshold_n``; a contact-patch
                             size diagnostic. If grasp force drifts while this
                             stays flat, the drift is force, not geometry.
        ``centroid_mm``   -- force-weighted contact centroid, distance from the
                             pad origin. Migration here means the patch moved.
        ``n_wrapped``     -- taxels reading implausibly high, which for an
                             unsigned Fz parse means a negative value wrapped to
                             full scale. A data-quality channel.
    """

    out: Dict[str, Dict[str, float]] = {}
    for name, raw in fz.items():
        values = np.asarray(raw, dtype=float)
        if baseline is not None and name in baseline:
            values = values - np.asarray(baseline[name], dtype=float)
        corrected = np.clip(values, 0.0, None)
        active = corrected > active_threshold_n
        centroid_mm = 0.0
        if active.any():
            try:
                geometry = taxel_geometry(values.size)
                weights = corrected[active]
                centre = (geometry[active] * weights[:, None]).sum(0) / weights.sum()
                centroid_mm = float(np.linalg.norm(centre))
            except KeyError:
                centroid_mm = float("nan")
        out[name] = {
            "fz_sum_n": float(corrected.sum()),
            "fz_max_n": float(corrected.max()) if corrected.size else 0.0,
            "n_active": int(active.sum()),
            "centroid_mm": centroid_mm,
            "n_wrapped": int((np.asarray(raw, dtype=float) > wrap_threshold_n).sum()),
        }
    return out


def tracking_error(
    commanded_rad: Sequence[float], measured_rad: Sequence[float]
) -> Dict[str, float]:
    """Joint-space tracking error summary, in radians."""

    err = np.asarray(commanded_rad, float) - np.asarray(measured_rad, float)
    return {
        "max_rad": float(np.max(np.abs(err))),
        "rms_rad": float(np.sqrt(np.mean(err**2))),
        "argmax": int(np.argmax(np.abs(err))),
    }


def repeatability_stats(samples: Sequence[float]) -> Dict[str, float]:
    """ISO-9283-flavoured repeatability for one axis.

    Reports ``R = 3 * s`` (the conservative choice) alongside the ISO
    unidirectional statistic reduced to one axis, ``RP1D = mean|d| + 3*std|d|``,
    and a chi-square confidence interval on ``s`` -- because a standard
    deviation from a few dozen trials is itself an uncertain quantity, and the
    whole point of the measurement is to bound degradation.
    """

    x = np.asarray(samples, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("Need at least two samples")
    s = float(np.std(x, ddof=1))
    d = np.abs(x - x.mean())
    stats = {
        "n": int(n),
        "mean": float(x.mean()),
        "std": s,
        "R_3sigma": 3.0 * s,
        "RP_1d_iso": float(d.mean() + 3.0 * np.std(d, ddof=1)),
        "range": float(x.max() - x.min()),
    }
    try:
        from scipy.stats import chi2

        df = n - 1
        stats["std_ci95_low"] = s * float(np.sqrt(df / chi2.ppf(0.975, df)))
        stats["std_ci95_high"] = s * float(np.sqrt(df / chi2.ppf(0.025, df)))
    except ImportError:
        pass
    return stats


def variance_ratio_bound(n_before: int, n_after: int, alpha: float = 0.05) -> float:
    """Smallest detectable ratio of standard deviations, two-sided.

    With n=50 per condition this is ~1.33, i.e. the protocol cannot resolve a
    change in sigma below +33%. Reporting that bound is what makes a null result
    defensible instead of an overclaim.
    """

    try:
        from scipy.stats import f as f_dist
    except ImportError:
        return float("nan")
    crit = f_dist.ppf(1.0 - alpha / 2.0, n_before - 1, n_after - 1)
    return float(np.sqrt(crit))

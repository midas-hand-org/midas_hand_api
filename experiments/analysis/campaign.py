"""Cross-run campaign analysis: the one place the paper's central claim is made.

Every other module in ``experiments/`` answers a question about a single run.
The claim the paper actually rests on is a *comparison between* runs -- is the
hand the same after 30k cycles and 30 impacts as it was before? -- and that
comparison is exactly where a reliability section overclaims. Three failure
modes are worth naming, because this module exists to make each of them hard:

* **Comparing quantities that are not comparable.** The dial indicator is
  re-fixtured between time points, so the raw mean reading is an arbitrary
  session-local number. v1's "average 0.207 mm" is that number. Spreads and
  within-session differences survive re-fixturing; means do not. Means are
  printed here for the record and never differenced.
* **Reporting a null without its resolution.** With n = 50 per condition an
  F-test cannot see a change in sigma below about 33 %, so "no degradation
  observed" is compatible with a 30 % degradation. Every comparison below
  carries the 95 % one-sided upper bound on the sigma ratio, and the generated
  sentences say what was *not ruled out* rather than asserting a null.
* **Letting the paper text drift from the data.** The numbers in the prose are
  substituted from the run logs by ``--latex``, so the sentence and the table
  cannot disagree.

A campaign is just a set of run directories -- repeatability runs tagged
``baseline`` / ``post_endurance`` / ``post_impact`` for one or more digits, one
or more endurance runs, an impact run, and optionally the health checks. What
each directory is, is read from its manifest, not from its name. Partial
campaigns are the normal case mid-experiment, so a missing phase, a missing run
type or a missing column is reported as unavailable and never raises.

Usage::

    python -m experiments.analysis.campaign ~/midas_experiments/*
    python -m experiments.analysis.campaign /tmp/camp/* --latex --out report/
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from experiments.analysis.load import Run, linear_drift_per
from experiments.common.metrics import repeatability_stats, variance_ratio_bound
from experiments.common.telemetry import write_atomic_json

PHASES = ("baseline", "post_endurance", "post_impact")
#: Three comparisons. post_endurance vs baseline is the endurance claim.
#: post_impact vs post_endurance isolates the impact block: the endurance wear is
#: in both sessions and cancels, and post_endurance was measured hours before
#: the strikes. post_impact vs baseline is kept as the whole-campaign bound but
#: mixes both stressors (and the ring baseline battery of 7 Sep is not usable).
COMPARISONS = (
    ("post_endurance", "baseline"),
    ("post_impact", "post_endurance"),
    ("post_impact", "baseline"),
)
FINGERS = ("thumb", "index", "middle", "ring")

#: Fingertip displacement per radian of MCP or PIP rotation at the impact hold
#: pose (73.7 and 72.2 mm/rad from the FK model). Used only to express
#: joint-space drift as a fingertip displacement, which is the unit the impact
#: claim is written in. 53 mm was the straight-finger PIP-to-tip distance and
#: understated the displacement by 27%.
FINGERTIP_ARM_MM = 73.0

#: Arm of a force normal to the fingertip pad about the MCP (35.5 mm) and PIP
#: (36.6 mm) in the impact hold pose, from the FK model. This is the arm the
#: Table III bridge uses: breakaway torque -> force at the pad.
TORQUE_ARM_MM = 36.0

#: Single-joint backdrive torque, Table III.
BREAKAWAY_TORQUE_NM = 0.02

#: Event kinds that mean something had to be done about the run. WARN is
#: deliberately excluded: it is the monitor noticing, not the run being touched.
INTERVENTION_KINDS = (
    "PAUSE_COOL",
    "COOLDOWN_DONE",
    "ABORT",
    "RESUME",
    "OPERATOR_ABORT",
    "TACTILE_RECONNECT",
    "TACTILE_RECONNECT_FAILED",
    "HARDWARE_ERROR",
)

NA = "n/a"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _scipy_stats():
    """Return ``scipy.stats`` or None. Imported lazily: the analysis has to run
    on a machine that only has numpy, it just says less when it does."""

    try:
        from scipy import stats

        return stats
    except ImportError:
        return None


def read_manifest(run: Run, name: str = "run.yaml") -> Tuple[Dict[str, Any], Optional[str]]:
    """``(manifest, problem)``. Never raises.

    ``run.yaml`` and ``run_end.yaml`` are written with a plain ``write_text``,
    so a power cut during the write leaves a valid run directory holding an
    empty or half-written manifest -- and surviving a power cut is the whole
    point of the endurance harness. An unparseable manifest must cost that run
    its metadata, not cost the campaign its report, so the problem is returned
    to be printed rather than raised.
    """

    try:
        raw = run.manifest_end if name == "run_end.yaml" else run.manifest
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        return {}, f"{name} could not be parsed ({type(exc).__name__}: {exc})"
    if raw is None:
        return {}, f"{name} is empty: the run did not finish writing it"
    if not isinstance(raw, dict):
        return {}, f"{name} is not a mapping but a {type(raw).__name__}"
    return raw, None


def read_events(run: Run) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """``(events, problem)``. A torn final line costs the tail, not the report.

    ``CsvTableWriter`` repairs a torn tail on resume precisely because a run can
    die mid-write; ``events.jsonl`` has no such repair, so the last line of a
    killed run may be half a JSON object.
    """

    import json

    try:
        return run.events(), None
    except (OSError, UnicodeDecodeError, ValueError):
        # ValueError covers json.JSONDecodeError: re-read line by line below and
        # keep whatever parses.
        pass
    kept: List[Dict[str, Any]] = []
    path = run.path / "events.jsonl"
    dropped = 0
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                dropped += 1
                continue
            if isinstance(record, dict):
                kept.append(record)
            else:
                dropped += 1
    except OSError as exc:
        return [], f"events.jsonl could not be read ({exc})"
    return kept, f"events.jsonl: {dropped} unparseable line(s) skipped"


def _num(table: Dict[str, np.ndarray], name: str) -> Optional[np.ndarray]:
    """Numeric column, or None if absent or entirely non-numeric.

    ``Run.table`` hands back an object array when a column parsed as all-NaN, so
    the dtype check is not redundant.
    """

    if name not in table:
        return None
    col = table[name]
    if col.dtype == object:
        out = np.full(len(col), np.nan)
        for i, v in enumerate(col):
            try:
                out[i] = float(v)
            except (TypeError, ValueError):
                pass
        col = out
    col = np.asarray(col, dtype=float)
    return None if col.size == 0 or np.all(np.isnan(col)) else col


def _strings(table: Dict[str, np.ndarray], name: str) -> Optional[np.ndarray]:
    if name not in table:
        return None
    return np.array([str(v) for v in table[name]])


def _fmt(value: Optional[float], spec: str = ".4f", *, scale: float = 1.0) -> str:
    if value is None:
        return NA
    try:
        v = float(value) * scale
    except (TypeError, ValueError):
        return NA
    return NA if not np.isfinite(v) else format(v, spec)


def _adaptive(value: Optional[float], decimals: int = 4, *, sign: bool = False) -> str:
    """Fixed-point with enough decimals that a small number is not shown as zero.

    A quiet impact run can have a drift two orders below the reporting
    precision, and "0.0000 +/- 0.0000 rad" reads as a missing measurement rather
    than as a very small one.
    """

    if value is None:
        return NA
    value = float(value)
    if not np.isfinite(value):
        return NA
    while decimals < 8 and value != 0.0 and round(abs(value), decimals) == 0.0:
        decimals += 1
    return format(value, f"{'+' if sign else ''}.{decimals}f")


def _pct(value: Optional[float], spec: str = ".1f") -> str:
    """Format a fraction as a percentage."""

    return NA if value is None or not np.isfinite(value) else format(100.0 * value, spec) + "%"


def _conf(cmp: Dict[str, Any]) -> str:
    """Confidence label for a comparison, e.g. "95%".

    Taken from the comparison's own alpha rather than written into the string:
    ``--alpha 0.1`` used to print a 90 % bound under a hard-coded "95%" heading,
    both in the table and in the sentence generated for the paper.
    """

    return f"{cmp.get('confidence_pct', 95.0):.0f}%"


def _p_value(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return NA
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _nanmedian(x: Optional[np.ndarray]) -> Optional[float]:
    if x is None or not np.any(np.isfinite(x)):
        return None
    return float(np.nanmedian(x))


def _nanpercentile(x: Optional[np.ndarray], q: float) -> Optional[float]:
    if x is None or not np.any(np.isfinite(x)):
        return None
    return float(np.nanpercentile(x[np.isfinite(x)], q))


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------


@dataclass
class RepeatPoint:
    """One repeatability session: one digit at one time point."""

    phase: str
    digit: str
    path: Path
    stats: Optional[Dict[str, float]] = None
    backlash: Optional[Dict[str, float]] = None
    scale_mm_per_rad: Optional[float] = None
    scale_r2: Optional[float] = None
    home_offsets: Optional[List[float]] = None
    simulated: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def sigma_mrad(self) -> Optional[float]:
        """Spread normalised by the in-situ sensitivity, in milliradians.

        This is the quantity that is comparable across sessions: the raw mm
        spread carries the fixture's mm/rad sensitivity with it.

        The magnitude of the sensitivity is used, not its signed value: an
        indicator mounted to read on the opposite side of the tab regresses to a
        negative mm/rad, and a spread is a positive quantity either way. (The
        sign is kept where it means something -- see the backlash table, where a
        negative k genuinely flips which direction the play is in.)
        """

        if self.stats is None or not self.scale_mm_per_rad:
            return None
        return 1000.0 * self.stats["std"] / abs(self.scale_mm_per_rad)


@dataclass
class Campaign:
    repeatability: List[RepeatPoint] = field(default_factory=list)
    endurance: List[Run] = field(default_factory=list)
    impact: List[Run] = field(default_factory=list)
    health: List[Run] = field(default_factory=list)
    unknown: List[Path] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    @property
    def digits(self) -> List[str]:
        order = {d: i for i, d in enumerate(("index", "middle", "ring", "thumb"))}
        return sorted({p.digit for p in self.repeatability}, key=lambda d: order.get(d, 99))

    def point(self, digit: str, phase: str) -> Optional[RepeatPoint]:
        """The session for one (digit, phase), or None.

        When a time point was measured twice -- a botched session repeated the
        same afternoon is the usual reason -- the first is used and
        :meth:`duplicate_points` reports the rest, because silently analysing
        one of two candidate baselines is how a comparison gets made against
        the wrong data.
        """

        for p in self.repeatability:
            if p.digit == digit and p.phase == phase:
                return p
        return None

    def duplicate_points(self) -> List[Tuple[str, str, List[Path]]]:
        """Time points measured more than once, as (digit, phase, ignored)."""

        seen: Dict[Tuple[str, str], List[Path]] = {}
        for p in self.repeatability:
            seen.setdefault((p.digit, p.phase), []).append(p.path)
        return [
            (digit, phase, paths[1:])
            for (digit, phase), paths in seen.items()
            if len(paths) > 1
        ]


def _repeat_stats_from_trials(table: Dict[str, np.ndarray]) -> Optional[Dict[str, float]]:
    """Recompute the unidirectional statistics from the trial rows.

    Recomputed rather than read from the manifest so that a session the operator
    stopped early -- which never got its results block written -- still analyses.
    """

    dial = _num(table, "dial_mm")
    if dial is None:
        return None
    block = _strings(table, "block")
    mask = block == "repeat" if block is not None else np.ones(dial.size, bool)
    values = dial[mask & np.isfinite(dial)]
    if values.size < 2:
        return None
    return repeatability_stats(values)


def _backlash_from_trials(table: Dict[str, np.ndarray]) -> Optional[Dict[str, float]]:
    """B = mean(from flexion) - mean(from extension), within one session."""

    dial = _num(table, "dial_mm")
    block = _strings(table, "block")
    approach = _strings(table, "approach")
    if dial is None or block is None or approach is None:
        return None
    in_block = (block == "backlash") & np.isfinite(dial)
    a = dial[in_block & (approach == "flexion")]
    b = dial[in_block & (approach == "extension")]
    if a.size < 2 or b.size < 2:
        return None
    se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    return {
        "backlash_mm": float(a.mean() - b.mean()),
        "se_mm": se,
        "ci95_mm": 1.96 * se,
        "n_per_direction": int(min(a.size, b.size)),
    }


def _unsettled_trials(table: Dict[str, np.ndarray]) -> int:
    """Trials in the repeat block whose approach never met the settle gate.

    ``repeatability.run_block`` records the dial reading whether or not the pose
    settled, so an approach that timed out short of the target contributes its
    reading to the spread. That inflates s, and an inflated s at a later time
    point is indistinguishable from wear -- so the count is surfaced.
    """

    settled = _num(table, "settled")
    if settled is None:
        return 0
    block = _strings(table, "block")
    mask = block == "repeat" if block is not None else np.ones(settled.size, bool)
    return int(np.sum(mask & (settled < 0.5)))


def load_repeat_point(
    run: Run, manifest: Optional[Dict[str, Any]] = None
) -> Optional[RepeatPoint]:
    if manifest is None:
        manifest, problem = read_manifest(run)
    else:
        problem = None
    phase = str(manifest.get("phase") or "").strip()
    digit = str(manifest.get("digit") or "").strip() or "?"
    if not phase:
        # Fall back to the run tag, which is "<phase>_<digit>".
        tag = str(manifest.get("tag") or "")
        phase = next((p for p in PHASES if tag.startswith(p)), tag or "unknown")
    try:
        table = run.table("trials.csv")
    except OSError:
        table = {}
    results = manifest.get("results") or {}
    point = RepeatPoint(
        phase=phase,
        digit=digit,
        path=run.path,
        stats=_repeat_stats_from_trials(table) or results.get("repeatability"),
        backlash=_backlash_from_trials(table) or results.get("backlash"),
        scale_mm_per_rad=results.get("scale_mm_per_rad"),
        scale_r2=results.get("scale_r2"),
        home_offsets=(manifest.get("config") or {}).get("home_offsets"),
        simulated=bool(manifest.get("simulated")),
    )
    if problem:
        point.notes.append(problem)
    if point.stats is None:
        point.notes.append("no usable unidirectional trials")
    if point.backlash is None:
        point.notes.append("no backlash block")
    if point.scale_mm_per_rad is None:
        point.notes.append("no in-situ scale calibration: spread is in mm only")
    elif point.scale_r2 is None or not (float(point.scale_r2) >= 0.999):
        # Written as "not >=" so that a NaN R^2 -- what a degenerate sweep with
        # zero variation in the dial readings produces -- is flagged rather than
        # slipping through a "< 0.999" test that NaN fails.
        r2 = "not recorded" if point.scale_r2 is None else f"{float(point.scale_r2):.5f}"
        point.notes.append(
            f"scale R^2 = {r2}, not > 0.999: the fixture was not solid, so the "
            "mm/rad used to normalise this session's spread is itself suspect"
        )
    unsettled = _unsettled_trials(table)
    if unsettled:
        point.notes.append(
            f"{unsettled} of the unidirectional trials did not settle; an "
            "unsettled approach inflates s and reads as degradation"
        )
    return point


def discover(paths: Sequence[Path]) -> Campaign:
    """Sort run directories by what their manifest says they are.

    A directory with no ``run.yaml`` is treated as a container and scanned one
    level down, so ``campaign.py ~/midas_experiments`` works as well as a glob.
    Because both forms are documented, both get used, and a shell that expands
    to a parent *and* one of its children would otherwise analyse that child
    twice -- doubling the strike and cycle counts that go straight into the
    generated sentences. Runs are therefore keyed by resolved path and taken
    once.
    """

    campaign = Campaign()
    queue: List[Path] = []
    seen: set = set()

    def enqueue(path: Path) -> None:
        try:
            key = path.resolve()
        except OSError:
            key = path.absolute()
        if key in seen:
            return
        seen.add(key)
        queue.append(path)

    for raw in paths:
        path = Path(raw)
        if not path.is_dir():
            campaign.unknown.append(path)
        elif (path / "run.yaml").exists():
            enqueue(path)
        else:
            try:
                children = sorted(c for c in path.iterdir() if (c / "run.yaml").exists())
            except OSError as exc:
                campaign.problems.append(f"{path}: cannot be listed ({exc})")
                children = []
            if children:
                for child in children:
                    enqueue(child)
            else:
                campaign.unknown.append(path)

    for path in queue:
        run = Run(path)
        manifest, problem = read_manifest(run)
        if problem:
            campaign.problems.append(f"{path.name}: {problem}")
        kind = str(manifest.get("experiment") or "").strip()
        if kind == "repeatability":
            point = load_repeat_point(run, manifest)
            if point is not None:
                campaign.repeatability.append(point)
        elif kind == "endurance":
            campaign.endurance.append(run)
        elif kind == "impact":
            campaign.impact.append(run)
        elif kind == "health":
            campaign.health.append(run)
        else:
            campaign.unknown.append(path)
    order = {p: i for i, p in enumerate(PHASES)}
    campaign.repeatability.sort(key=lambda p: (p.digit, order.get(p.phase, 99)))
    return campaign


# --------------------------------------------------------------------------
# 1. repeatability comparison
# --------------------------------------------------------------------------


IDENTICAL_MODULES = ("index", "middle", "ring")

#: Key under which section_repeatability stores its cross-digit aggregate. It is
#: kept in the same mapping for convenience but is NOT shaped like a digit's
#: comparisons, so every consumer that walks the per-digit results must skip it.
POOLED_KEY = "_pooled"


def per_digit_items(sigma):
    """Iterate only the genuine per-digit entries of a repeatability result."""

    return ((d, c) for d, c in sigma.items() if not d.startswith("_"))


def pooled_sigma(points) -> Optional[Dict[str, Any]]:
    """Pool sample variances across digits of the same design.

    Index, middle and ring are the same finger module, so their spreads estimate
    one quantity and can be pooled: s2_p = sum((n_i-1) s_i^2) / sum(n_i-1) with
    df = sum(n_i - 1). Three fingers at 100 trials gives df = 297, which resolves
    a change in sigma of about 12% against 22% for any one of them alone.

    Pooling is only legitimate if the per-finger spreads are actually consistent,
    so the caller is handed ``spread_ratio`` (largest s over smallest) to show
    alongside. The thumb is a different mechanism and must never be pooled in.
    """

    usable = [p for p in points if p.stats and p.stats.get("n", 0) >= 2]
    if len(usable) < 2:
        return None
    num = sum((p.stats["n"] - 1) * p.stats["std"] ** 2 for p in usable)
    df = sum(p.stats["n"] - 1 for p in usable)
    if df <= 0 or num <= 0:
        return None
    sigmas = [p.stats["std"] for p in usable]
    return {
        "digits": [p.digit for p in usable],
        "std": float(np.sqrt(num / df)),
        "df": int(df),
        "n_equivalent": int(df + 1),
        "spread_ratio": float(max(sigmas) / min(sigmas)) if min(sigmas) > 0 else float("nan"),
        "per_digit_std": {p.digit: p.stats["std"] for p in usable},
    }


def pooled_comparison(after, before, *, alpha: float = 0.05) -> Optional[Dict[str, Any]]:
    """F-test and one-sided upper bound on two pooled spreads."""

    if after is None or before is None:
        return None
    ratio = after["std"] / before["std"] if before["std"] > 0 else float("nan")
    out = {
        "sigma_before": before["std"], "sigma_after": after["std"],
        "sigma_ratio": ratio, "df_before": before["df"], "df_after": after["df"],
        "alpha": float(alpha), "confidence_pct": 100.0 * (1.0 - alpha),
        "digits": after["digits"],
    }
    stats = _scipy_stats()
    if stats is None:
        return out
    f_stat = (after["std"] / before["std"]) ** 2 if before["std"] > 0 else float("nan")
    out["f_stat"] = float(f_stat)
    cdf = float(stats.f.cdf(f_stat, after["df"], before["df"]))
    out["p_value"] = float(2.0 * min(cdf, 1.0 - cdf))
    # Same derivation as sigma_comparison: the upper bound on sigma_a/sigma_b
    # uses F_{1-alpha} with the degrees of freedom REVERSED.
    out["sigma_ratio_upper"] = float(
        ratio * np.sqrt(stats.f.ppf(1.0 - alpha, before["df"], after["df"]))
    )
    out["min_detectable_ratio"] = float(
        np.sqrt(stats.f.ppf(1.0 - alpha / 2.0, after["df"], before["df"]))
    )
    return out


def sigma_comparison(
    after: RepeatPoint, before: RepeatPoint, *, alpha: float = 0.05
) -> Dict[str, Any]:
    """Two-sided F-test plus the one-sided upper bound the paper claims against.

    The test is run on the *normalised* spread (mm divided by the session's
    mm/rad sensitivity) whenever both sessions calibrated their scale, because
    two indicators mounted at different radii report different mm for the same
    joint motion. Dividing by a constant is a deterministic rescaling, so the
    ratio of normalised sample variances is still F-distributed.

    The upper bound follows from ``(s_a^2/sigma_a^2)/(s_b^2/sigma_b^2) ~
    F(nu_a, nu_b)``: rearranging ``P(sigma_a^2/sigma_b^2 <= U) = 1 - alpha``
    gives ``U = (s_a^2/s_b^2) / F_{alpha}(nu_a, nu_b)``, and by the reciprocal
    identity ``F_{alpha}(nu_a, nu_b) = 1 / F_{1-alpha}(nu_b, nu_a)``, so

        sigma_ratio_upper = (s_a/s_b) * sqrt(F_{1-alpha}(nu_b, nu_a))

    With equal spreads and n = 50 per condition that is 1.27, which is the
    number in SOP_health_check section 5.

    ``min_detectable_ratio`` is the *observed* ratio s_a/s_b that the two-sided
    test would call significant, so its degrees of freedom go (nu_a, nu_b) in
    that order. ``variance_ratio_bound`` takes (n_before, n_after) and returns
    the critical value for s_before/s_after, which is the other way round, so
    the after-session n goes in first. With the protocol's n = 50 against 50 the
    order makes no difference; with a session stopped
    early it does, and getting it backwards misstates by how much the protocol
    can see (at n_a = 10, n_b = 80 the reversed value is 1.85 against a true
    1.51, and at n_a = 50, n_b = 20 it is 1.42 against a true 1.52 -- a claimed
    resolution the data do not support).
    """

    out: Dict[str, Any] = {
        "after_phase": after.phase,
        "before_phase": before.phase,
        "digit": after.digit,
        "normalised": False,
        "alpha": float(alpha),
        "confidence_pct": 100.0 * (1.0 - float(alpha)),
        "n_after": None,
        "n_before": None,
    }
    if after.stats is None or before.stats is None:
        out["unavailable"] = "one of the two sessions has no usable trials"
        return out

    s_a, s_b = after.stats["std"], before.stats["std"]
    n_a, n_b = int(after.stats["n"]), int(before.stats["n"])
    out["n_after"], out["n_before"] = n_a, n_b
    if after.sigma_mrad is not None and before.sigma_mrad is not None:
        s_a, s_b = after.sigma_mrad, before.sigma_mrad
        out["normalised"] = True
    out["s_after"], out["s_before"] = float(s_a), float(s_b)
    out["units"] = "mrad" if out["normalised"] else "mm (NOT scale-normalised)"
    if n_a < 2 or n_b < 2:
        out["unavailable"] = "fewer than two trials in one session: no spread to compare"
        return out
    # A degenerate spread is a stuck indicator or a reading quantised coarser
    # than the motion, not a perfect hand. Left alone it detonates: floating
    # point leaves s ~ 1e-16 rather than 0, so s_b > 0 passes, the ratio comes
    # out at 1e15, and the module writes "did not degrade by more than about
    # 8e16%" into the paper. Judge degeneracy against the mean reading, which
    # is what the indicator's resolution is a fraction of.
    scale = max(
        abs(float(after.stats["mean"])), abs(float(before.stats["mean"])), 1e-9
    )
    if not np.isfinite(s_a) or not np.isfinite(s_b) or min(s_a, s_b) <= 1e-9 * scale:
        out["unavailable"] = (
            "one session has an effectively zero spread, so the ratio is "
            "undefined. Check the indicator: a stuck needle, or a resolution "
            "coarser than the motion being measured, reads as perfect "
            "repeatability."
        )
        return out
    ratio = float(s_a / s_b)
    out["sigma_ratio"] = ratio
    # (nu_a, nu_b): the critical value for the observed s_after/s_before.
    out["min_detectable_ratio"] = float(variance_ratio_bound(n_a, n_b, alpha))

    stats = _scipy_stats()
    if stats is None:
        out["note"] = (
            "scipy is not installed: F-test, p-value and the sigma-ratio upper "
            "bound are unavailable. Install scipy to complete the comparison."
        )
        return out

    df_a, df_b = n_a - 1, n_b - 1
    f_stat = ratio**2
    out.update(
        {
            "F": float(f_stat),
            "df_num": df_a,
            "df_den": df_b,
            "p": float(
                2.0
                * min(
                    stats.f.cdf(f_stat, df_a, df_b),
                    stats.f.sf(f_stat, df_a, df_b),
                )
            ),
            # One-sided 95 % upper bound; see the derivation in the docstring.
            "sigma_ratio_upper": float(
                ratio * np.sqrt(stats.f.ppf(1.0 - alpha, df_b, df_a))
            ),
        }
    )
    out["p"] = min(1.0, out["p"])
    return out


def sigma_verdict(cmp: Dict[str, Any], alpha: float = 0.05) -> str:
    if "unavailable" in cmp:
        return cmp["unavailable"]
    p, upper = cmp.get("p"), cmp.get("sigma_ratio_upper")
    if p is None or upper is None:
        return "inconclusive: no F distribution available"
    if p < alpha:
        direction = "increased" if cmp["sigma_ratio"] > 1 else "decreased"
        return f"resolved: sigma {direction} (p = {_p_value(p)})"
    if upper < 1.0:
        return "not resolved as an increase; the data bound sigma below its earlier value"
    return (
        f"not resolved at n = {cmp['n_before']}/{cmp['n_after']}: an increase in sigma "
        f"of up to {100 * (upper - 1):.0f}% is not excluded"
    )


# --------------------------------------------------------------------------
# 2. backlash comparison
# --------------------------------------------------------------------------


def backlash_comparison(after: RepeatPoint, before: RepeatPoint) -> Dict[str, Any]:
    """Difference of two backlash estimates, with what a difference can resolve.

    Each B is itself a difference of means inside one session, so the fixture
    zero cancels exactly and only the sensitivity carries across. The change
    between time points is a difference of two independent estimates, so its
    standard error is sqrt(2) times a single estimate's -- that sqrt(2) is the
    honest resolution figure, and it is roughly three times finer than what the
    SD comparison can see.
    """

    out: Dict[str, Any] = {
        "after_phase": after.phase,
        "before_phase": before.phase,
        "digit": after.digit,
    }
    if after.backlash is None or before.backlash is None:
        out["unavailable"] = "one of the two sessions has no backlash block"
        return out
    b_a, b_b = after.backlash, before.backlash
    delta = float(b_a["backlash_mm"] - b_b["backlash_mm"])
    se = float(np.sqrt(b_a["se_mm"] ** 2 + b_b["se_mm"] ** 2))
    out.update(
        {
            "after_mm": float(b_a["backlash_mm"]),
            "before_mm": float(b_b["backlash_mm"]),
            "delta_mm": delta,
            "se_mm": se,
            "ci95_mm": 1.96 * se,
            # The nominal resolution the protocol was designed to, quoted from
            # the baseline session alone: CI * sqrt(2).
            "resolvable_mm": float(b_b["ci95_mm"] * np.sqrt(2.0)),
            "resolved": bool(abs(delta) > 1.96 * se),
        }
    )
    for label, point in (("after", after), ("before", before)):
        if point.scale_mm_per_rad:
            out[f"{label}_mrad"] = 1000.0 * out[f"{label}_mm"] / point.scale_mm_per_rad
    if after.scale_mm_per_rad and before.scale_mm_per_rad:
        out["delta_mrad"] = out["after_mrad"] - out["before_mrad"]
    return out


# --------------------------------------------------------------------------
# 3. endurance summary
# --------------------------------------------------------------------------


def endurance_summary(run: Run) -> Dict[str, Any]:
    """Everything the reliability table needs from one endurance run."""

    manifest, manifest_problem = read_manifest(run)
    end, end_problem = read_manifest(run, "run_end.yaml")
    try:
        cycles = run.table("cycles.csv")
    except OSError:
        cycles = {}
    out: Dict[str, Any] = {
        "path": str(run.path),
        "status": end.get("status", "unknown (no run_end.yaml: the run did not finish)"),
        "simulated": bool(manifest.get("simulated")),
        "object": manifest.get("object") or "",
        "missing": [m for m in (manifest_problem, end_problem) if m],
    }

    elapsed = _num(cycles, "t_elapsed_s")
    out["cycles_completed"] = int(
        end.get("cycles_completed") or (len(elapsed) if elapsed is not None else 0)
    )
    hours = end.get("elapsed_h")
    if hours is None and elapsed is not None:
        hours = float(np.nanmax(elapsed)) / 3600.0
    out["elapsed_h"] = float(hours) if hours is not None else None
    plan = manifest.get("cycle_plan") or {}
    out["cycles_per_min"] = plan.get("cycles_per_min")

    # -- interventions --------------------------------------------------
    events, events_problem = read_events(run)
    if events_problem:
        out["missing"].append(events_problem)
    counts: Dict[str, int] = {}
    incidents = 0
    previous = ""
    for event in events:
        kind = str(event.get("kind", ""))
        if kind not in INTERVENTION_KINDS:
            continue
        counts[kind] = counts.get(kind, 0) + 1
        # The headline figure counts *incidents*, not log lines. COOLDOWN_DONE
        # is the close of the PAUSE_COOL immediately before it, so counting
        # both doubles every thermal pause; and supervise_tactile retries once
        # per cycle for as long as the sensor is out, so one unplugged cable
        # would otherwise be reported as tens of thousands of interventions in
        # a sentence that reads "completed N cycles with M interventions".
        # Consecutive repeats of one kind are one incident; the raw per-kind
        # counts are kept in ``interventions`` and printed alongside.
        if kind != "COOLDOWN_DONE" and kind != previous:
            incidents += 1
        previous = kind
    out["interventions"] = counts
    out["interventions_total"] = int(incidents)
    out["intervention_events_total"] = int(sum(counts.values()))

    # -- thermal --------------------------------------------------------
    temp = _num(cycles, "temp_max_c")
    if temp is None:
        out["missing"].append("temp_max_c")
        out["temp_steady_c"] = out["temp_max_c"] = None
    else:
        # Steady state is the second half of the run: the first half contains
        # the warm-up transient, and averaging it in understates the plateau.
        half = elapsed > np.nanmax(elapsed) / 2.0 if elapsed is not None else slice(None)
        out["temp_steady_c"] = _nanmedian(temp[half])
        out["temp_max_c"] = float(np.nanmax(temp))

    # -- tracking error -------------------------------------------------
    for label, column in (
        ("open", "open_err_max_rad"),
        ("closed", "closed_err_max_rad"),
    ):
        col = _num(cycles, column)
        if col is None:
            out["missing"].append(column)
            out[f"{label}_err_median_mrad"] = out[f"{label}_err_p95_mrad"] = None
            continue
        out[f"{label}_err_median_mrad"] = _nanmedian(col * 1000.0)
        out[f"{label}_err_p95_mrad"] = _nanpercentile(col * 1000.0, 95.0)

    # -- grasp-force drift ----------------------------------------------
    drift: Dict[str, Any] = {}
    baseline_n = end.get("grasp_force_baseline_n") or {}
    hours_axis = elapsed / 3600.0 if elapsed is not None else None
    for finger in FINGERS:
        fz = _num(cycles, f"fz_sum_n_{finger}")
        if fz is None or hours_axis is None:
            continue
        base = baseline_n.get(finger)
        if not base or not np.isfinite(base):
            # The run may have stopped before the baseline block closed.
            head = fz[: min(300, fz.size)]
            base = float(np.nanmean(head)) if np.any(np.isfinite(head)) else None
        if not base:
            continue
        fit = linear_drift_per(hours_axis, 100.0 * (fz / base - 1.0), per=10.0)
        if fit:
            drift[finger] = {
                "baseline_n": float(base),
                "pct_per_10h": fit["drift_per"],
                "ci95_pct_per_10h": fit["ci95_per"],
                # |slope| + CI: the honest one-sided statement about a drift
                # whose interval straddles zero is a bound, not the point
                # estimate, and "drifted by at most x" is a bound claim.
                "bound_pct_per_10h": float(
                    abs(fit["drift_per"]) + fit["ci95_per"]
                ),
            }
    out["grasp_force_drift"] = drift
    # A drift quoted per 10 h from a 20-minute run is an extrapolation of 30x,
    # and the fitted slope of a short span says nothing about a long one.
    span = out["elapsed_h"]
    out["drift_extrapolation"] = float(10.0 / span) if span and span > 0 else None
    if not drift:
        out["missing"].append("fz_sum_n_* (no tactile grasp-force drift)")

    # -- bus and sensor integrity ---------------------------------------
    comm = end.get("comm_stats") or {}
    rate = comm.get("read_failure_rate")
    fail_col = _num(cycles, "comm_fail_rate")
    if rate is None and fail_col is not None:
        rate = float(fail_col[-1])
    out["comm_fail_rate"] = rate
    stale = comm.get("stale_returns")
    stale_col = _num(cycles, "comm_stale")
    if stale is None and stale_col is not None:
        stale = int(stale_col[-1])
    out["comm_stale"] = stale
    out["comm_reads"] = comm.get("reads")

    wrapped_cols = [
        col
        for col in (_num(cycles, f"n_wrapped_{f}") for f in FINGERS)
        if col is not None
    ]
    if wrapped_cols:
        per_cycle = np.nansum(np.vstack(wrapped_cols), axis=0)
        out["wrapped_fz_cycle_fraction"] = float(np.mean(per_cycle > 0))
        out["wrapped_fz_total"] = int(np.nansum(per_cycle))
    else:
        out["missing"].append("n_wrapped_* (no wrapped-Fz rate)")
        out["wrapped_fz_cycle_fraction"] = out["wrapped_fz_total"] = None

    closed_ok, open_ok = _num(cycles, "closed_settled"), _num(cycles, "open_settled")
    if closed_ok is None and open_ok is None:
        out["missing"].append("closed_settled/open_settled")
        out["unsettled_fraction"] = None
    else:
        parts = [c for c in (closed_ok, open_ok) if c is not None]
        stacked = np.vstack(parts)
        out["unsettled_fraction"] = float(np.mean(np.any(stacked < 0.5, axis=0)))
        out["unsettled_closed_fraction"] = (
            float(np.mean(closed_ok < 0.5)) if closed_ok is not None else None
        )
        out["unsettled_open_fraction"] = (
            float(np.mean(open_ok < 0.5)) if open_ok is not None else None
        )
    out["tactile_reconnects"] = end.get(
        "tactile_reconnects", counts.get("TACTILE_RECONNECT", 0)
    )
    return out


# --------------------------------------------------------------------------
# 4. impact summary
# --------------------------------------------------------------------------


#: Strike exclusion rule when a run directory carries no ``exclusions.yaml``.
DEFAULT_IMPACT_EXCLUSIONS: Dict[str, Any] = {"reject_notes": [], "min_peak_deflection_deg": 0.0}

#: Order of a finger's captured motors, from ``poses.FINGER_MOTORS``.
FINGER_MOTOR_ROLES = ("PIP", "MCP", "ABD")


def _note_matches(value: Any, reject: Sequence[str]) -> bool:
    """True if an operator note marks the strike as unusable.

    ``Run.table`` turns a note column into floats when any note parses, so the
    note "0" arrives as 0.0 and a blank as NaN; numbers are compared as numbers
    and words by substring (``"miss"`` matches ``"missed, hit the nail"``).
    """

    text = str(value).strip().lower()
    if text in ("", "nan", "none"):
        return False
    try:
        number: Optional[float] = float(text)
    except ValueError:
        number = None
    for r in reject:
        r = str(r).strip().lower()
        if not r:
            continue
        try:
            r_number: Optional[float] = float(r)
        except ValueError:
            r_number = None
        if r_number is not None:
            if number is not None and number == r_number:
                return True
        elif r in text:
            return True
    return False


def usable_strike_mask(strikes: Dict[str, np.ndarray], rule: Dict[str, Any]) -> np.ndarray:
    """Which rows of ``strikes.csv`` count: not a noted miss, not a glancing hit."""

    n = len(next(iter(strikes.values()))) if strikes else 0
    keep = np.ones(n, dtype=bool)
    reject = [str(r) for r in (rule.get("reject_notes") or [])]
    notes = _strings(strikes, "note")
    if notes is not None and reject:
        for i, v in enumerate(notes):
            if _note_matches(v, reject):
                keep[i] = False
    min_peak = float(rule.get("min_peak_deflection_deg") or 0.0)
    peak = _num(strikes, "peak_deflection_deg")
    if peak is not None and min_peak > 0.0:
        keep &= ~(peak < min_peak)
    # A block planned as N strikes and topped up after misses: analyse the first
    # N usable ones in order, so the count is the planned one and nothing is
    # picked by value.
    max_usable = int(rule.get("max_usable") or 0)
    if max_usable > 0:
        order = np.flatnonzero(keep)
        keep[order[max_usable:]] = False
    return keep


def hold_pose_trend(
    run: Run, *, keep: Optional[np.ndarray] = None, pre_s: float = 1.5, guard_s: float = 0.05
) -> Optional[Dict[str, Any]]:
    """Where the joint settles when re-commanded to the same hold pose, per strike.

    The runner re-commands the hold pose before every strike, so the settled
    position in the window before each trigger is the same target reached again
    against a fixed software zero. A trend in it is the accumulating damage
    indicator; the per-strike residual (after minus before) is only the
    immediate settling offset and is erased by the next re-command.

    Returns per-motor fits (slope x n with 95% CI, scatter, offset from target)
    and the index of the worst motor, or None without enough windows.
    """

    try:
        events = run.impact_events()
    except Exception:
        return None
    if keep is not None and len(keep) == len(events):
        events = [e for e, k in zip(events, keep) if k]
    if len(events) < 3:
        return None
    before: List[np.ndarray] = []
    motor_ids = target = None
    for event in events:
        t, pos = np.asarray(event.get("t")), np.asarray(event.get("pos_rad"))
        if t.size == 0 or pos.ndim != 2:
            return None
        rel = t - float(event["trigger_t"])
        pre = (rel < -guard_s) & (rel >= -guard_s - pre_s)
        if not pre.any():
            pre = rel < 0
        if not pre.any():
            return None
        before.append(pos[pre].mean(axis=0))
        motor_ids = event.get("motor_ids", motor_ids)
        target = event.get("hold_target_rad", target)
    matrix = np.asarray(before)
    n, m = matrix.shape
    idx = np.arange(1, n + 1, dtype=float)
    sxx = float(np.sum((idx - idx.mean()) ** 2))
    stats = _scipy_stats()
    tcrit = float(stats.t.ppf(0.975, n - 2)) if stats is not None and n > 2 else 1.96
    per_motor: List[Dict[str, Any]] = []
    for j in range(m):
        fit = linear_drift_per(idx, matrix[:, j], per=float(n))
        sd = float(np.std(matrix[:, j], ddof=1))
        per_motor.append({
            "role": FINGER_MOTOR_ROLES[j] if j < len(FINGER_MOTOR_ROLES) else f"m{j}",
            "motor_id": int(motor_ids[j]) if motor_ids is not None else j,
            "drift_rad": fit["drift_per"] if fit else float("nan"),
            "ci95_rad": fit["ci95_per"] if fit else float("nan"),
            "sd_rad": sd,
            "detectable_rad": float(tcrit * sd / np.sqrt(sxx) * n) if sxx > 0 else float("nan"),
            "offset_from_target_rad": (
                float(matrix[:, j].mean() - float(target[j])) if target is not None else float("nan")
            ),
            "first_last_rad": float(matrix[-3:, j].mean() - matrix[:3, j].mean()),
        })
    worst = max(
        range(m),
        key=lambda j: abs(per_motor[j]["drift_rad"]) if np.isfinite(per_motor[j]["drift_rad"]) else -1.0,
    )
    return {"n": n, "per_motor": per_motor, "worst": worst}


def signed_residuals(
    run: Run, *, settle_s: float = 1.5, window_s: float = 0.5, keep: Optional[np.ndarray] = None
) -> Tuple[Optional[np.ndarray], bool]:
    """Per-strike residual offset, keeping its sign, from the captured windows.

    ``strikes.csv`` stores ``max |after - before|``, which is unsigned: its
    cumulative sum rises monotonically whatever the joint does, so a positive
    trend in that column is an artefact of the absolute value rather than
    evidence of drift. The npz windows still hold the raw positions, so the
    signed residual of the worst-affected motor is recovered here. The windows
    are the ones ``capture.EventWindow.summary`` uses, so the magnitudes match
    ``strikes.csv`` strike for strike.

    Returns ``(residuals, settled)``. ``settled`` is False when a capture was
    too short to contain the post-strike settle window -- a rehearsal with a
    small ``--post-s`` -- in which case the last sample is used and the number
    is a deflection still in progress, not a residual.
    """

    try:
        events = run.impact_events()
    except Exception:
        # np.load raises BadZipFile / EOFError / ValueError on a truncated or
        # half-written capture, and one bad file in impact_events/ must not
        # cost the whole campaign its report. The caller falls back to the
        # unsigned column and prints the caveat that goes with it.
        return None, False
    if keep is not None and len(keep) == len(events):
        events = [e for e, k in zip(events, keep) if k]
    if not events:
        return None, False
    out: List[float] = []
    settled = True
    for event in events:
        t, pos = np.asarray(event.get("t")), np.asarray(event.get("pos_rad"))
        if t.size == 0 or pos.ndim != 2:
            return None, False
        rel = t - float(event["trigger_t"])
        pre = rel < 0
        before = pos[pre].mean(axis=0) if pre.any() else pos[0]
        post = (rel >= settle_s) & (rel < settle_s + window_s)
        if post.any():
            after = pos[post].mean(axis=0)
        else:
            after = pos[-1]
            settled = False
        delta = after - before
        out.append(float(delta[int(np.argmax(np.abs(delta)))]))
    return np.asarray(out), settled


def impact_summary(
    run: Run, *, arm_mm: Optional[float] = None, exclusions: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Summarise one impact run.

    Strikes are filtered first: the run's ``exclusions.yaml`` (``reject_notes``,
    ``min_peak_deflection_deg``), overridden by ``exclusions`` from the command
    line, removes noted misses and glancing hits. ``n_strikes`` is the usable
    count every statistic is built on; ``n_completed`` is what the runner logged.

    ``arm_mm`` converts joint drift to fingertip millimetres. When it is not
    given, the run's own ``strike_geometry`` (written by ``impact_test.py`` for
    the pose actually struck) is used, and :data:`FINGERTIP_ARM_MM` only as the
    last resort. The same applies to the torque arm behind the Table III bridge.
    """

    manifest, manifest_problem = read_manifest(run)
    end, end_problem = read_manifest(run, "run_end.yaml")
    try:
        strikes = run.table("strikes.csv")
    except OSError:
        strikes = {}
    pendulum = manifest.get("pendulum") or {}
    settings = manifest.get("settings") or {}
    geometry = manifest.get("strike_geometry") or {}
    if arm_mm is not None:
        arm_source = "--moment-arm-mm"
    elif geometry.get("fingertip_mm_per_rad"):
        arm_mm = float(geometry["fingertip_mm_per_rad"])
        arm_source = "manifest strike_geometry"
    else:
        arm_mm = FINGERTIP_ARM_MM
        arm_source = "the 30/30 deg constant"
    torque_arm_mm = float(geometry.get("torque_arm_mm") or TORQUE_ARM_MM)
    events, events_problem = read_events(run)
    out: Dict[str, Any] = {
        "path": str(run.path),
        "simulated": bool(manifest.get("simulated")),
        "digit": settings.get("digit"),
        "angle_deg": settings.get("angle_deg"),
        "energy_j": pendulum.get("energy_j"),
        "impact_speed_m_s": pendulum.get("impact_speed_m_s"),
        "momentum_ns": pendulum.get("momentum_ns"),
        # Present for the rod striker: the mass the finger actually collides
        # with (one third of a uniform rod struck at its end).
        "effective_mass_kg": pendulum.get("effective_mass_kg"),
        "striker_type": pendulum.get("type"),
        "arm_mm": arm_mm,
        "arm_source": arm_source,
        "torque_arm_mm": torque_arm_mm,
        "hold_pose_source": manifest.get("hold_pose_source"),
        "hold_pose_rad": manifest.get("hold_pose_rad"),
        "free_travel_deg": (
            min(float(geometry["free_travel_pip_deg"]), float(geometry["free_travel_mcp_deg"]))
            if geometry.get("free_travel_pip_deg") is not None
            else None
        ),
        # Every key the report reads unconditionally is set here, before any
        # early return: a run aborted before its first strike is the ordinary
        # partial case, and it used to leave "no_trigger_events" unset and take
        # the whole report down with a KeyError.
        "no_trigger_events": sum(
            1 for e in events if str(e.get("kind")) == "NO_TRIGGER"
        ),
        "notes_logged": 0,
        "missing": [m for m in (manifest_problem, end_problem, events_problem) if m],
    }

    index = _num(strikes, "strike")
    out["n_strikes"] = int(end.get("strikes_completed") or (index.size if index is not None else 0))
    out["n_completed"] = out["n_strikes"]
    if index is None:
        out["missing"].append("strikes.csv (no per-strike rows)")
        return out

    # -- usable strikes ------------------------------------------------------
    rule = dict(DEFAULT_IMPACT_EXCLUSIONS)
    rule_path = run.path / "exclusions.yaml"
    if rule_path.exists():
        try:
            loaded = yaml.safe_load(rule_path.read_text()) or {}
            rule.update({k: v for k, v in loaded.items() if v is not None})
        except Exception as exc:
            out["missing"].append(f"exclusions.yaml unreadable ({exc})")
    if exclusions:
        rule.update({k: v for k, v in exclusions.items() if v is not None})
    keep = usable_strike_mask(strikes, rule)
    out["n_usable"] = int(keep.sum())
    out["n_excluded"] = int((~keep).sum())
    out["excluded_strikes"] = [int(v) for v in index[~keep]]
    parts = []
    if rule.get("reject_notes"):
        parts.append("notes " + "/".join(str(r) for r in rule["reject_notes"]) + " = miss")
    if float(rule.get("min_peak_deflection_deg") or 0.0) > 0.0:
        parts.append(f"peak < {float(rule['min_peak_deflection_deg']):g} deg = glancing")
    if int(rule.get("max_usable") or 0) > 0:
        parts.append(f"first {int(rule['max_usable'])} usable kept")
    out["exclusion_rule"] = "; ".join(parts) if parts else "none"
    out["n_strikes"] = out["n_usable"]
    strikes = {k: v[keep] for k, v in strikes.items()}
    index = index[keep]
    if index.size == 0:
        out["missing"].append("no usable strikes after exclusions")
        return out
    if out["energy_j"] is None:
        out["energy_j"] = _nanmedian(_num(strikes, "energy_j"))
        out["impact_speed_m_s"] = _nanmedian(_num(strikes, "impact_speed_m_s"))

    deflection = _num(strikes, "peak_deflection_deg")
    if deflection is None:
        out["missing"].append("peak_deflection_deg")
        out["deflection_mean_deg"] = out["deflection_max_deg"] = None
    else:
        out["deflection_mean_deg"] = float(np.nanmean(deflection))
        out["deflection_max_deg"] = float(np.nanmax(deflection))
        out["deflection_sd_deg"] = float(np.nanstd(deflection, ddof=1)) if deflection.size > 1 else None

    current = _num(strikes, "peak_current_ma")
    limit = settings.get("current_limit_ma") or (manifest.get("config") or {}).get(
        "goal_current_limit"
    )
    out["current_limit_ma"] = float(limit) if limit else None
    if current is None:
        out["missing"].append("peak_current_ma")
        out["peak_current_mean_ma"] = out["peak_current_max_ma"] = None
    else:
        out["peak_current_mean_ma"] = float(np.nanmean(current))
        out["peak_current_max_ma"] = float(np.nanmax(current))
        if limit:
            # Saturation is the evidence, not a defect: at the goal-current
            # limit the joint is torque-limited and can only give way. Present
            # current sits a few mA either side of the clip, so a strike counts
            # as saturated from 97% of the limit up.
            at_limit = current >= 0.97 * float(limit)
            out["saturated_fraction"] = float(np.mean(at_limit))
            out["saturated"] = bool(out["saturated_fraction"] > 0.5)
            out["peak_current_fraction"] = out["peak_current_max_ma"] / float(limit)

    recovery = _num(strikes, "recovery_s")
    out["recovery_mean_s"] = float(np.nanmean(recovery)) if recovery is not None else None
    if recovery is None:
        out["missing"].append("recovery_s")

    hw = _num(strikes, "hw_err_max")
    out["hw_error_strikes"] = int(np.nansum(hw > 0)) if hw is not None else None
    note = _strings(strikes, "note")
    out["notes_logged"] = (
        int(sum(1 for v in note if v.strip() and v.strip().lower() != "nan"))
        if note is not None
        else 0
    )

    # -- tactile: contact confirmed, baseline unchanged ---------------------
    tac_peak = _num(strikes, "tac_peak_fz_n")
    out["tactile_recorded"] = bool(tac_peak is not None and np.isfinite(tac_peak).any())
    if out["tactile_recorded"]:
        tac_pre = _num(strikes, "tac_pre_fz_n")
        tac_shift = _num(strikes, "tac_shift_fz_n")
        tac_contact = _num(strikes, "tac_contact")
        tac_hz = _num(strikes, "tac_frame_hz")
        tac_wrapped = _num(strikes, "tac_wrapped")
        rise = tac_peak - tac_pre if tac_pre is not None else tac_peak
        out["tactile_contact_strikes"] = (
            int(np.nansum(tac_contact > 0)) if tac_contact is not None else None
        )
        out["tactile_rise_mean_n"] = float(np.nanmean(rise))
        out["tactile_shift_mean_n"] = float(np.nanmean(tac_shift)) if tac_shift is not None else None
        out["tactile_shift_max_n"] = (
            float(np.nanmax(np.abs(tac_shift))) if tac_shift is not None else None
        )
        out["tactile_frame_hz"] = float(np.nanmedian(tac_hz)) if tac_hz is not None else None
        out["tactile_wrapped"] = int(np.nansum(tac_wrapped)) if tac_wrapped is not None else 0

    # -- stop margin: did the deflection approach the extension stop? --------
    if out.get("deflection_max_deg") is not None and out.get("free_travel_deg") is not None:
        out["stop_margin_deg"] = float(out["free_travel_deg"]) - float(out["deflection_max_deg"])

    # -- settled hold pose across the run: the damage indicator ---------------
    trend = hold_pose_trend(run, keep=keep)
    if trend:
        worst = trend["per_motor"][trend["worst"]]
        out["hold_drift_joint"] = worst["role"]
        out["hold_drift_rad"] = worst["drift_rad"]
        out["hold_drift_ci95_rad"] = worst["ci95_rad"]
        out["hold_drift_mm"] = worst["drift_rad"] * arm_mm
        out["hold_drift_ci95_mm"] = worst["ci95_rad"] * arm_mm
        out["hold_sd_rad"] = worst["sd_rad"]
        out["hold_detectable_mm"] = worst["detectable_rad"] * arm_mm
        out["hold_per_motor"] = trend["per_motor"]

    # -- immediate post-strike settling offset (erased by the next re-command) --
    signed, settled = signed_residuals(run, keep=keep)
    if signed is None:
        # impact_test.py now writes a signed column too, so the CSV fallback is
        # only unsigned for runs recorded before that. Prefer signed wherever it
        # exists: summing magnitudes trends upward even at zero true drift.
        signed_col = _num(strikes, "residual_signed_rad")
        if signed_col is not None and signed_col.size:
            residual = signed_col
            out["residual_signed"] = True
            out["residual_settled"] = None
        else:
            residual = _num(strikes, "residual_max_rad")
            out["residual_signed"] = False
            out["residual_settled"] = None
    else:
        residual = signed
        out["residual_signed"] = True
        out["residual_settled"] = bool(settled)
    if residual is None or residual.size < 3:
        out["missing"].append("residual trend (need at least 3 strikes)")
        return out
    n = residual.size
    idx = np.arange(1, n + 1, dtype=float)
    fit = linear_drift_per(idx, np.cumsum(residual), per=float(n))
    if fit:
        out["cumulative_drift_rad"] = fit["drift_per"]
        out["cumulative_drift_ci95_rad"] = fit["ci95_per"]
        out["cumulative_drift_mm"] = fit["drift_per"] * arm_mm
        out["cumulative_drift_ci95_mm"] = fit["ci95_per"] * arm_mm

    # Detectable floor, SOP_impact section 7: with per-strike residual noise
    # sigma_r, SE(slope) = sigma_r / sqrt(sum (i - ibar)^2) and the detectable
    # total drift over n strikes is t_{0.975,n-2} * SE(slope) * n. At n = 30 the
    # denominator is 47.4, giving 1.30 sigma_r with the t quantile and 1.24 with
    # the normal one; the SOP quotes 1.27, which sits between the two. The t
    # quantile is used here, and the normal one when scipy is missing.
    sigma_r = float(np.nanstd(residual, ddof=1)) if n > 1 else float("nan")
    sxx = float(np.sum((idx - idx.mean()) ** 2))
    stats = _scipy_stats()
    tcrit = float(stats.t.ppf(0.975, n - 2)) if stats is not None and n > 2 else 1.96
    floor_rad = tcrit * sigma_r / np.sqrt(sxx) * n if sxx > 0 else float("nan")
    out["sigma_r_rad"] = sigma_r
    out["detectable_drift_rad"] = float(floor_rad)
    out["detectable_drift_mm"] = float(floor_rad * arm_mm)
    out["sigma_r_source"] = (
        "scatter of the per-strike residuals (no sham block in this run)"
    )
    return out


# --------------------------------------------------------------------------
# report assembly
# --------------------------------------------------------------------------


class Report:
    """A list of lines that knows how to draw a rule."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def add(self, text: str = "") -> None:
        self.lines.append(text)

    def rule(self, title: str = "", char: str = "-") -> None:
        self.add(char * 78)
        if title:
            self.add(title)
            self.add(char * 78)

    def __str__(self) -> str:
        return "\n".join(self.lines) + "\n"


def _repeat_table(report: Report, campaign: Campaign, digit: str) -> None:
    header = (
        f"  {'phase':<15}{'n':>4}{'mean (mm)':>12}{'s (mm)':>10}{'R=3s (mm)':>11}"
        f"{'95% CI on s':>20}{'s (mrad)':>10}{'k (mm/rad)':>12}"
    )
    report.add(header)
    for phase in PHASES:
        point = campaign.point(digit, phase)
        if point is None:
            report.add(f"  {phase:<15}{'-- not run --':>26}")
            continue
        if point.stats is None:
            report.add(f"  {phase:<15}{'-- no usable trials --':>26}")
            continue
        s = point.stats
        ci = (
            f"{s['std_ci95_low']:.4f}-{s['std_ci95_high']:.4f}"
            if "std_ci95_low" in s
            else NA
        )
        report.add(
            f"  {phase:<15}{s['n']:>4}{s['mean']:>12.4f}{s['std']:>10.5f}"
            f"{s['R_3sigma']:>11.5f}{ci:>20}"
            f"{_fmt(point.sigma_mrad, '.3f'):>10}"
            f"{_fmt(point.scale_mm_per_rad, '.2f'):>12}"
        )
    for phase in PHASES:
        point = campaign.point(digit, phase)
        for note in point.notes if point else []:
            for i, chunk in enumerate(_wrap(f"{phase}: {note}", 70)):
                report.add(("    ! " if i == 0 else "        ") + chunk)


def section_repeatability(report: Report, campaign: Campaign, alpha: float) -> Dict[str, Any]:
    report.rule("1. REPEATABILITY ACROSS TIME POINTS", "=")
    report.add()
    report.add("R = 3s, where s is the sample standard deviation of n unidirectional")
    report.add("approaches to one commanded pose, read along one fixed axis on a rigid tab.")
    report.add("The MEAN column is fixture-dependent and is printed for the record only:")
    report.add("the indicator is re-mounted between time points, so means must NOT be")
    report.add("differenced across phases. Only spreads, and differences taken inside one")
    report.add("session, are comparable. Spreads are compared in joint space (mm / k) so")
    report.add("that two mountings at different radii are not read as two different hands.")
    report.add()
    if not campaign.repeatability:
        report.add("  no repeatability runs in this campaign")
        report.add()
        return {}

    results: Dict[str, Any] = {}
    for digit in campaign.digits:
        report.add(f"[{digit}]")
        _repeat_table(report, campaign, digit)
        report.add()
        per_digit = {}
        for after_phase, before_phase in COMPARISONS:
            after, before = campaign.point(digit, after_phase), campaign.point(digit, before_phase)
            label = f"{after_phase} vs {before_phase}"
            if after is None or before is None:
                report.add(f"  {label}: not available (phase missing)")
                continue
            cmp = sigma_comparison(after, before, alpha=alpha)
            per_digit[label] = cmp
            report.add(f"  {label}")
            if "unavailable" in cmp:
                for chunk in _wrap(cmp["unavailable"], 72):
                    report.add(f"    {chunk}")
                continue
            report.add(
                f"    sigma  {cmp['s_before']:.4f} -> {cmp['s_after']:.4f} {cmp['units']}"
                f"   ratio {cmp['sigma_ratio']:.3f}"
            )
            if "F" in cmp:
                report.add(
                    f"    F({cmp['df_num']},{cmp['df_den']}) = {cmp['F']:.3f}"
                    f"   p = {_p_value(cmp['p'])}  (two-sided)"
                )
                report.add(
                    f"    {_conf(cmp)} one-sided upper bound on the sigma ratio: "
                    f"{cmp['sigma_ratio_upper']:.3f}"
                )
            report.add(
                f"    minimum detectable ratio at this n: "
                f"{_fmt(cmp.get('min_detectable_ratio'), '.3f')}"
            )
            for i, chunk in enumerate(_wrap(cmp.get("note", ""), 70)):
                report.add(("    ! " if i == 0 else "      ") + chunk)
            report.add(f"    -> {sigma_verdict(cmp, alpha)}")
        report.add()
        results[digit] = per_digit

    # -- pooled across the identical finger modules ------------------------
    #
    # A comparison must pool over the SAME digits on both sides: index+middle at
    # one phase against index+middle+ring at another would shift the pooled
    # spread purely by changing membership, not because the hand changed. So the
    # display pools whatever each phase has, but every comparison is recomputed
    # over the intersection of that pair.
    def pool_for(phase, digits=IDENTICAL_MODULES):
        pts = [campaign.point(d, phase) for d in digits]
        return pooled_sigma([q for q in pts if q is not None])

    def compare_pair(after_phase, before_phase):
        shared = [
            d for d in IDENTICAL_MODULES
            if campaign.point(d, after_phase) is not None
            and campaign.point(d, before_phase) is not None
        ]
        if len(shared) < 2:
            return None, shared
        return (
            pooled_comparison(
                pool_for(after_phase, shared), pool_for(before_phase, shared), alpha=alpha
            ),
            shared,
        )

    pooled = {}
    for phase in PHASES:
        got = pool_for(phase)
        if got:
            pooled[phase] = got
    if len(pooled) >= 2:
        report.add("[index + middle + ring, pooled]")
        report.add("  Index, middle and ring are the same finger module, so their spreads")
        report.add("  estimate one quantity. Pooling triples the degrees of freedom and is")
        report.add("  what makes the equivalence bound tight enough to be worth stating.")
        report.add()
        report.add(f"  {'phase':<17}{'pooled s (mm)':>15}{'df':>6}{'largest/smallest s':>22}")
        for phase in PHASES:
            g = pooled.get(phase)
            if g:
                report.add(f"  {phase:<17}{g['std']:>15.5f}{g['df']:>6d}"
                           f"{g['spread_ratio']:>22.2f}")
        report.add()
        for phase in ("post_endurance", "post_impact"):
            cmp, shared = compare_pair(phase, "baseline")
            if not cmp:
                if campaign.point("index", phase) is not None:
                    report.add(f"  {phase} vs baseline: too few shared identical fingers "
                               f"to pool ({', '.join(shared) or 'none'});")
                    report.add("    use the per-digit comparison above.")
                    report.add()
                continue
            report.add(f"  {phase} vs baseline  (pooled over {', '.join(shared)})")
            report.add(f"    sigma  {cmp['sigma_before']:.5f} -> {cmp['sigma_after']:.5f} mm"
                       f"   ratio {cmp['sigma_ratio']:.3f}")
            if "f_stat" in cmp:
                report.add(f"    F({cmp['df_after']},{cmp['df_before']}) = {cmp['f_stat']:.3f}"
                           f"   p = {cmp['p_value']:.3f}  (two-sided)")
                report.add(f"    {cmp['confidence_pct']:.0f}% one-sided upper bound on the "
                           f"sigma ratio: {cmp['sigma_ratio_upper']:.3f}")
                report.add(f"    minimum detectable ratio at this df: "
                           f"{cmp['min_detectable_ratio']:.3f}")
            report.add()
        results[POOLED_KEY] = {
            "per_phase": pooled,
            "post_endurance_vs_baseline": compare_pair("post_endurance", "baseline")[0],
            "post_impact_vs_baseline": compare_pair("post_impact", "baseline")[0],
        }
        if any(g["spread_ratio"] > 2.0 for g in pooled.values()):
            report.add("  ! the per-finger spreads differ by more than 2x, so they may not")
            report.add("    estimate a common quantity; report them separately instead.")
            report.add()
    return results


def section_backlash(report: Report, campaign: Campaign) -> Dict[str, Any]:
    report.rule("2. BACKLASH ACROSS TIME POINTS  (the sensitive metric)", "=")
    report.add()
    report.add("B = mean(approached from flexion) - mean(approached from extension), both")
    report.add("inside one session, so the fixture zero cancels exactly. This is roughly")
    report.add("three times more sensitive than the SD comparison, and backlash growth is")
    report.add("the wear mode a printed linkage hand is expected to show first: lead with")
    report.add("it rather than with R.")
    report.add()
    if not campaign.repeatability:
        report.add("  no repeatability runs in this campaign")
        report.add()
        return {}

    results: Dict[str, Any] = {}
    for digit in campaign.digits:
        report.add(f"[{digit}]")
        report.add(f"  {'phase':<15}{'B (mm)':>10}{'95% CI':>12}{'n/dir':>8}{'B (mrad)':>11}")
        for phase in PHASES:
            point = campaign.point(digit, phase)
            if point is None or point.backlash is None:
                report.add(f"  {phase:<15}{'-- not available --':>22}")
                continue
            b = point.backlash
            mrad = (
                1000.0 * b["backlash_mm"] / point.scale_mm_per_rad
                if point.scale_mm_per_rad
                else None
            )
            report.add(
                f"  {phase:<15}{b['backlash_mm']:>+10.4f}{b['ci95_mm']:>12.4f}"
                f"{b['n_per_direction']:>8}{_fmt(mrad, '+.3f'):>11}"
            )
        report.add()
        per_digit = {}
        for after_phase, before_phase in COMPARISONS:
            after, before = campaign.point(digit, after_phase), campaign.point(digit, before_phase)
            label = f"{after_phase} vs {before_phase}"
            if after is None or before is None:
                report.add(f"  {label}: not available (phase missing)")
                continue
            cmp = backlash_comparison(after, before)
            per_digit[label] = cmp
            if "unavailable" in cmp:
                report.add(f"  {label}: {cmp['unavailable']}")
                continue
            report.add(
                f"  {label}: dB = {cmp['delta_mm']:+.4f} +/- {cmp['ci95_mm']:.4f} mm (95% CI)"
            )
            report.add(
                f"    protocol resolves a change of +/-{cmp['resolvable_mm']:.4f} mm "
                f"(baseline CI x sqrt(2))"
            )
            report.add(
                "    -> " + ("resolved: backlash changed" if cmp["resolved"] else
                             "not resolved: the change is inside the resolution")
            )
        report.add()
        results[digit] = per_digit
    return results


def section_endurance(report: Report, campaign: Campaign) -> List[Dict[str, Any]]:
    report.rule("3. ENDURANCE", "=")
    report.add()
    if not campaign.endurance:
        report.add("  no endurance runs in this campaign")
        report.add()
        return []
    summaries = [endurance_summary(run) for run in campaign.endurance]
    for s in summaries:
        report.add(f"[{Path(s['path']).name}]{'   (SIMULATED)' if s['simulated'] else ''}")
        report.add(f"  status                {s['status']}")
        report.add(
            f"  cycles completed      {s['cycles_completed']:,}"
            + (f" at {s['cycles_per_min']:.1f} cycles/min" if s["cycles_per_min"] else "")
        )
        report.add(f"  elapsed               {_fmt(s['elapsed_h'], '.2f')} h")
        report.add(
            f"  interventions         {s['interventions_total']} incident(s)"
            + (
                "  (" + ", ".join(f"{k}x{v}" for k, v in sorted(s["interventions"].items())) + ")"
                if s["interventions"]
                else ""
            )
        )
        if s.get("intervention_events_total", 0) != s["interventions_total"]:
            report.add(
                f"                        from {s['intervention_events_total']} log "
                "entries: COOLDOWN_DONE closes its own PAUSE_COOL, and a tactile"
            )
            report.add(
                "                        retry repeats once per cycle while the sensor"
                " is out"
            )
        report.add(
            f"  temperature           steady {_fmt(s['temp_steady_c'], '.1f')} C, "
            f"max {_fmt(s['temp_max_c'], '.1f')} C"
        )
        report.add(
            f"  open-pose error       median {_fmt(s['open_err_median_mrad'], '.2f')} mrad, "
            f"p95 {_fmt(s['open_err_p95_mrad'], '.2f')} mrad   <- the clean wear indicator"
        )
        report.add(
            f"  closed-pose error     median {_fmt(s['closed_err_median_mrad'], '.2f')} mrad, "
            f"p95 {_fmt(s['closed_err_p95_mrad'], '.2f')} mrad   (moves if the object softens)"
        )
        if s["grasp_force_drift"]:
            report.add("  grasp-force drift     (normalised to the run's own baseline)")
            for finger, d in s["grasp_force_drift"].items():
                report.add(
                    f"      {finger:<8}{d['pct_per_10h']:+8.2f} %/10 h "
                    f"+/-{d['ci95_pct_per_10h']:.2f}  (baseline {d['baseline_n']:.2f} N)"
                )
        else:
            report.add("  grasp-force drift     n/a")
        report.add(
            f"  comm failure rate     {_pct(s['comm_fail_rate'], '.4f')}"
            + (f" of {s['comm_reads']:,} reads" if s["comm_reads"] else "")
        )
        report.add(f"  stale reads           {s['comm_stale'] if s['comm_stale'] is not None else NA}")
        wrapped = _pct(s["wrapped_fz_cycle_fraction"], ".2f")
        if wrapped != NA:
            wrapped += " of cycles" + (
                f", {s['wrapped_fz_total']:,} taxel samples" if s["wrapped_fz_total"] else ""
            )
        report.add(f"  wrapped Fz            {wrapped}")
        report.add(f"  unsettled cycles      {_pct(s['unsettled_fraction'], '.2f')}")
        report.add(f"  tactile reconnects    {s['tactile_reconnects']}")
        if s["missing"]:
            report.add(f"  ! unavailable: {', '.join(s['missing'])}")
        report.add()
    return summaries


def section_impact(
    report: Report,
    campaign: Campaign,
    arm_mm: Optional[float],
    exclusions: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    report.rule("4. IMPACT", "=")
    report.add()
    if not campaign.impact:
        report.add("  no impact runs in this campaign")
        report.add()
        return []
    summaries = [impact_summary(run, arm_mm=arm_mm, exclusions=exclusions) for run in campaign.impact]
    for s in summaries:
        report.add(f"[{Path(s['path']).name}]{'   (SIMULATED)' if s['simulated'] else ''}")
        report.add(
            f"  strikes               {s['n_strikes']} usable of {s.get('n_completed', s['n_strikes'])} "
            f"on the {s.get('digit') or '?'} digit"
            + (f", {s['no_trigger_events']} no-trigger arm-outs" if s["no_trigger_events"] else "")
        )
        if s.get("n_excluded"):
            report.add(
                f"      excluded {s['n_excluded']}: strikes "
                f"{', '.join(str(i) for i in s['excluded_strikes'])} ({s.get('exclusion_rule')})"
            )
        if s.get("hold_pose_source"):
            travel = s.get("free_travel_deg")
            report.add(
                f"  hold pose             {s['hold_pose_source']}"
                + (f", {travel:.1f} deg of free travel to the extension stop" if travel is not None else "")
                + f"; arms {s['torque_arm_mm']:.0f} mm (torque), {s['arm_mm']:.0f} mm/rad (fingertip)"
                + f" from the {s['arm_source']}"
            )
        report.add(
            f"  pendulum              E = {_fmt(s['energy_j'], '.1f', scale=1000)} mJ, "
            f"v = {_fmt(s['impact_speed_m_s'], '.2f')} m/s"
            + (f", theta = {s['angle_deg']:.0f} deg" if s.get("angle_deg") else "")
            + (
                f", m_eff = {s['effective_mass_kg'] * 1000:.0f} g ({s.get('striker_type') or 'rod'})"
                if s.get("effective_mass_kg")
                else ""
            )
        )
        report.add(
            f"  peak deflection       mean {_fmt(s.get('deflection_mean_deg'), '.2f')} deg, "
            f"max {_fmt(s.get('deflection_max_deg'), '.2f')} deg"
        )
        report.add(
            f"  peak current          mean {_fmt(s.get('peak_current_mean_ma'), '.0f')} mA, "
            f"max {_fmt(s.get('peak_current_max_ma'), '.0f')} mA"
            + (
                f"   (goal-current limit {s['current_limit_ma']:.0f} mA)"
                if s.get("current_limit_ma")
                else ""
            )
        )
        if s.get("saturated"):
            report.add(
                f"      saturated on {_pct(s['saturated_fraction'], '.0f')} of strikes."
                " That is the result, not a defect: at the"
            )
            report.add(
                "      goal-current limit the joint is torque-limited and can only give"
            )
            report.add(
                "      way, which is what the 0.02 N.m breakaway torque predicts."
            )
        report.add(f"  mean recovery         {_fmt(s.get('recovery_mean_s'), '.3f')} s")
        errors = s.get("hw_error_strikes")
        report.add(
            f"  hardware errors       {NA if errors is None else errors}"
            f"   operator notes logged: {s.get('notes_logged', 0)}"
        )
        if s.get("tactile_recorded"):
            report.add(
                f"  tactile               raw frames at {_fmt(s.get('tactile_frame_hz'), '.0f')} Hz; "
                f"contact confirmed on {s.get('tactile_contact_strikes')}/{s['n_strikes']} strikes "
                f"(summed Fz rose {_fmt(s.get('tactile_rise_mean_n'), '.2f')} N on average, aliased)"
            )
            report.add(
                f"                        pad baseline after vs before: "
                f"{_fmt(s.get('tactile_shift_mean_n'), '+.3f')} N mean, "
                f"{_fmt(s.get('tactile_shift_max_n'), '.3f')} N worst; "
                f"wrapped taxel samples {s.get('tactile_wrapped', 0)}"
            )
        else:
            report.add("  tactile               not recorded")
        if s.get("stop_margin_deg") is not None:
            flag = "   ! within 1 deg of the extension stop" if s["stop_margin_deg"] < 1.0 else ""
            report.add(
                f"  stop margin           peak {s['deflection_max_deg']:.1f} deg of "
                f"{s['free_travel_deg']:.1f} deg free travel -> {s['stop_margin_deg']:.1f} deg spare{flag}"
            )
        if "hold_drift_rad" in s:
            report.add(
                f"  settled hold pose     drift {_adaptive(s['hold_drift_rad'], 5, sign=True)} +/- "
                f"{_adaptive(s['hold_drift_ci95_rad'], 5)} rad at the {s['hold_drift_joint']} over "
                f"{s['n_strikes']} usable strikes"
            )
            report.add(
                f"                        = {_adaptive(s['hold_drift_mm'], sign=True)} +/- "
                f"{_adaptive(s['hold_drift_ci95_mm'])} mm at the fingertip; per-strike scatter "
                f"{_adaptive(s['hold_sd_rad'] * 1000.0, 2)} mrad; detectable drift "
                f"{_adaptive(s['hold_detectable_mm'], 3)} mm"
            )
            report.add(
                "      This is the damage indicator: the hold is re-commanded before every"
            )
            report.add(
                "      strike, so a trend here is the joint settling somewhere new."
            )
        if "cumulative_drift_rad" in s:
            report.add(
                f"  post-strike offset    {_adaptive(s['cumulative_drift_rad'], 5, sign=True)} "
                f"+/- {_adaptive(s['cumulative_drift_ci95_rad'], 5)} rad "
                f"over {s['n_strikes']} strikes"
            )
            report.add(
                f"                        = {_adaptive(s['cumulative_drift_mm'], sign=True)} "
                f"+/- {_adaptive(s['cumulative_drift_ci95_mm'])} mm "
                f"at the {s['arm_mm']:.0f} mm fingertip"
            )
            report.add(
                f"  detectable drift      {_adaptive(s.get('detectable_drift_mm'))} mm "
                f"(sigma_r = {_adaptive(s.get('sigma_r_rad'), 6)} rad)"
            )
            report.add(f"      sigma_r from: {s['sigma_r_source']}")
            if not s.get("residual_signed"):
                report.add(
                    "      ! residuals are the UNSIGNED column from strikes.csv, so their"
                )
                report.add(
                    "        cumulative sum rises by construction and the trend below is"
                )
                report.add(
                    "        not evidence of drift. Keep the npz windows to recover the sign."
                )
            else:
                report.add(
                    "      residuals are signed, recovered from the captured windows. The"
                )
                report.add(
                    "      OLS interval on a cumulative sum is optimistic because the points"
                )
                report.add("      are correlated by construction; treat it as indicative.")
            if s.get("residual_settled") is False:
                report.add(
                    "      ! the capture windows are shorter than the 1.5 s settle time, so"
                )
                report.add(
                    "        the residual is read while the joint is still recovering. This"
                )
                report.add(
                    "        is rehearsal data: raise --post-s before claiming anything."
                )
        if s["missing"]:
            report.add(f"  ! unavailable: {', '.join(s['missing'])}")
        report.add()
    return summaries


def section_validity(report: Report, campaign: Campaign) -> Dict[str, Any]:
    """Checks that decide whether the comparisons above mean anything at all."""

    report.rule("0. CAMPAIGN VALIDITY", "=")
    report.add()
    out: Dict[str, Any] = {}

    if campaign.problems:
        report.add("  ! run metadata that could not be read:")
        for problem in campaign.problems:
            report.add(f"      {problem}")
    duplicates = campaign.duplicate_points()
    if duplicates:
        report.add("  ! a time point was measured more than once. Only the first")
        report.add("    session of each is analysed; decide which one you mean:")
        for digit, phase, ignored in duplicates:
            report.add(
                f"      {phase}/{digit}: ignoring "
                + ", ".join(path.name for path in ignored)
            )
    out["duplicate_time_points"] = [
        {"digit": d, "phase": ph, "ignored": [str(x) for x in ig]}
        for d, ph, ig in duplicates
    ]
    out["unreadable_metadata"] = list(campaign.problems)

    hashes = {}
    for run in campaign.health:
        man, problem = read_manifest(run)
        if problem:
            report.add(f"  ! {run.path.name}: {problem}")
        hashes.setdefault(str(man.get("calibration_sha256")), []).append(
            str(man.get("phase", run.path.name))
        )
    if hashes:
        out["calibration_hashes"] = {k: v for k, v in hashes.items()}
        if len(hashes) == 1:
            digest = next(iter(hashes))
            report.add(f"  calibration sha256 identical across health checks ({digest[:12]}...)")
        else:
            report.add("  ! CALIBRATION CHANGED between health checks:")
            for digest, phases in hashes.items():
                report.add(f"      {str(digest)[:12]}...  {', '.join(phases)}")
            report.add("    The hand was re-homed, so the software zero moved and every")
            report.add("    across-phase comparison below is confounded. Say so, or drop it.")
    else:
        report.add("  no health-check runs supplied: calibration hash unverified")

    # The repeatability manifests carry the home offsets, so the same check is
    # possible even when the health checks were not handed to this script.
    offsets = {}
    for point in campaign.repeatability:
        if point.home_offsets:
            key = tuple(round(float(v), 6) for v in point.home_offsets)
            offsets.setdefault(key, []).append(f"{point.phase}/{point.digit}")
    out["distinct_home_offsets"] = len(offsets)
    if len(offsets) > 1:
        report.add("  ! home offsets differ between repeatability sessions:")
        for sessions in offsets.values():
            report.add(f"      {', '.join(sessions)}")
    elif offsets:
        report.add("  home offsets identical across repeatability sessions")

    simulated = [
        point.path.name for point in campaign.repeatability if point.simulated
    ]
    for run in list(campaign.endurance) + list(campaign.impact) + list(campaign.health):
        if read_manifest(run)[0].get("simulated"):
            simulated.append(run.path.name)
    if simulated:
        report.add(f"  ! {len(simulated)} run(s) are SIMULATED; these numbers are not data:")
        for name in simulated:
            report.add(f"      {name}")
    out["simulated_runs"] = simulated
    report.add()
    return out


# --------------------------------------------------------------------------
# 5. generated prose
# --------------------------------------------------------------------------


def claim_sentences(
    campaign: Campaign,
    sigma: Dict[str, Any],
    backlash: Dict[str, Any],
    endurance: List[Dict[str, Any]],
    impact: List[Dict[str, Any]],
    *,
    arm_mm: float = FINGERTIP_ARM_MM,
) -> List[Tuple[str, str]]:
    """The paper's sentences with this campaign's numbers already in them.

    The structures are fixed by SOP_health_check section 5 and SOP_impact
    sections 6 and 7. In particular the equivalence sentence states the bound
    that was not ruled out; it never says "no degradation".
    """

    total_cycles = sum(s["cycles_completed"] for s in endurance)
    total_hours = sum(s["elapsed_h"] or 0.0 for s in endurance)
    out: List[Tuple[str, str]] = []

    n_trials = next(
        (p.stats["n"] for p in campaign.repeatability if p.stats), None
    )
    if n_trials:
        out.append((
            "definition",
            f"We define R = 3s, where s is the sample standard deviation of n = {n_trials} "
            "unidirectional repetitions of a single commanded pose, measured as displacement "
            "along one fixed axis with a dial test indicator contacting a rigid tab bonded to "
            "the distal phalanx. ISO 9283 defines RP = l_bar + 3 S_l, which reduced to one axis "
            "is about 2.61 s, so R = 3s is the more conservative statistic by 15%.",
        ))

    for digit, comparisons in per_digit_items(sigma):
        for label, cmp in comparisons.items():
            if "unavailable" in cmp or "sigma_ratio_upper" not in cmp:
                continue
            after = campaign.point(digit, cmp["after_phase"])
            before = campaign.point(digit, cmp["before_phase"])
            if after is None or before is None or after.stats is None or before.stats is None:
                continue
            stressor = (
                f"{total_cycles:,} grasp cycles"
                if cmp["after_phase"] == "post_endurance" and total_cycles
                else "the endurance and impact blocks"
            )
            if cmp["after_phase"] == "post_impact":
                n_strikes = sum(s["n_strikes"] for s in impact)
                stressor = (
                    f"{total_cycles:,} grasp cycles and {n_strikes} impacts"
                    if total_cycles or n_strikes
                    else "the campaign"
                )
            upper = cmp["sigma_ratio_upper"]
            detect = cmp.get("min_detectable_ratio")
            claim = (
                f"For the {digit}, repeatability (3 sigma) was "
                f"{before.stats['R_3sigma']:.3f} mm before and "
                f"{after.stats['R_3sigma']:.3f} mm after {stressor}."
            )
            n_text = (
                f"{cmp['n_before']} trials per condition"
                if cmp["n_before"] == cmp["n_after"]
                else f"{cmp['n_before']} trials before and {cmp['n_after']} after"
            )
            if detect is not None and np.isfinite(detect):
                claim += (
                    f" With {n_text} this protocol resolves "
                    f"changes in sigma of {100 * (detect - 1):.0f}% or more, and the"
                )
            else:
                claim += " The"
            claim += (
                f" {_conf(cmp)} one-sided upper bound on the post/pre sigma ratio is "
                f"{upper:.2f}. We therefore claim repeatability did not degrade by more "
                f"than about {100 * (upper - 1):.0f}%, not that it is unchanged."
            )
            out.append((f"repeatability {digit} {label}", claim))

    for digit, comparisons in backlash.items():
        for label, cmp in comparisons.items():
            if "unavailable" in cmp:
                continue
            verdict = (
                "a change resolved by this measurement"
                if cmp["resolved"]
                else "within the resolution of the measurement"
            )
            # The resolution quoted is the one this pair of sessions actually
            # achieved (1.96 x the SE of the difference), not the design figure
            # from the baseline session alone: the later session is usually the
            # noisier of the two, so the design figure is optimistic and
            # quoting it alone would claim a sensitivity the data do not have.
            out.append((
                f"backlash {digit} {label}",
                f"Backlash at the {digit} changed by {cmp['delta_mm']:+.4f} mm "
                f"(95% CI +/-{cmp['ci95_mm']:.4f} mm) between {cmp['before_phase']} and "
                f"{cmp['after_phase']}, {verdict}: this pair of sessions resolves a change "
                f"of {cmp['ci95_mm']:.4f} mm, against the {cmp['resolvable_mm']:.4f} mm the "
                "protocol was designed to. Backlash is a difference of two means taken "
                "inside one session, so the fixture zero cancels exactly and it is the more "
                "sensitive of the two wear metrics.",
            ))

    if campaign.repeatability:
        out.append((
            "one-axis limitation",
            "The indicator measures displacement along a single fixed axis, so it reports the "
            "projection of the three-dimensional fingertip deviation onto that axis and is blind "
            "to abduction and to out-of-plane rotation of the distal phalanx. The reported "
            "R = 3s is therefore a lower bound on full 3-D pose repeatability.",
        ))

    if endurance:
        s = endurance[0]
        drift = s["grasp_force_drift"]
        worst = (
            max(drift.items(), key=lambda kv: abs(kv[1]["pct_per_10h"]))
            if drift
            else None
        )
        sentence = (
            f"The hand completed {total_cycles:,} grasp cycles over {total_hours:.1f} h with "
            f"{sum(x['interventions_total'] for x in endurance)} interventions, reaching a "
            f"steady-state actuator temperature of {_fmt(s['temp_steady_c'], '.0f')} C "
            f"(maximum {_fmt(s['temp_max_c'], '.0f')} C). Free-pose tracking error held at a "
            f"median of {_fmt(s['open_err_median_mrad'], '.2f')} mrad "
            f"(95th percentile {_fmt(s['open_err_p95_mrad'], '.2f')} mrad), and the bus read "
            f"failure rate was {_pct(s['comm_fail_rate'], '.4f')}."
        )
        if worst:
            # "at most" is a bound claim, so it takes the bound |slope| + CI:
            # a point estimate whose interval straddles zero bounds nothing.
            sentence += (
                f" Normalised grasp force drifted by at most "
                f"{worst[1]['bound_pct_per_10h']:.1f} %/10 h ({worst[0]}: fitted "
                f"{worst[1]['pct_per_10h']:+.1f} +/- {worst[1]['ci95_pct_per_10h']:.1f}); "
                "grasp force is reported as "
                "a normalised drift rather than in newtons because each taxel's Fz is a local "
                "normal on a curved pad, so a sum over taxels adds vectors that do not share a "
                "direction."
            )
            factor = s.get("drift_extrapolation")
            if factor is not None and factor > 1.5:
                sentence += (
                    f" That rate is an extrapolation: this run covered "
                    f"{s['elapsed_h']:.2f} h, so the 10 h figure is the fitted slope "
                    f"projected {factor:.0f}x beyond the measured span."
                )
        out.append(("endurance", sentence))

    for s in impact:
        if s.get("deflection_mean_deg") is not None:
            if s.get("saturated"):
                current_clause = (
                    f"while the actuator current sat at its {s['current_limit_ma']:.0f} mA "
                    f"goal-current limit on {_pct(s['saturated_fraction'], '.0f')} of strikes: the "
                    "joint is torque-limited during the event rather than rigidly resisting it"
                )
            elif s.get("current_limit_ma"):
                current_clause = (
                    f"and returned, with a peak actuator current of "
                    f"{_fmt(s.get('peak_current_max_ma'), '.0f')} mA "
                    f"({_pct(s.get('peak_current_fraction'), '.0f')} of the "
                    f"{s['current_limit_ma']:.0f} mA goal-current limit)"
                )
            else:
                current_clause = (
                    f"and returned, with a peak actuator current of "
                    f"{_fmt(s.get('peak_current_max_ma'), '.0f')} mA"
                )
            # Table III bridge, at the arm a pad-normal force has in the hold pose
            # actually struck (from the manifest), else the 30/30 deg constant.
            torque_arm_mm = float(s.get("torque_arm_mm") or TORQUE_ARM_MM)
            breakaway_n = BREAKAWAY_TORQUE_NM / (torque_arm_mm / 1000.0)
            if s.get("momentum_ns"):
                # Half-sine contact of 10 ms with no rebound: the low end of the
                # SOP_impact section 2 estimate.
                peak_force_n = (np.pi / 2.0) * float(s["momentum_ns"]) / 0.010
                strike_clause = (
                    f"while a {_fmt(s['energy_j'], '.2f')} J strike peaks at roughly "
                    f"{peak_force_n * torque_arm_mm / 1000.0:.1f} N.m (half-sine, 10 ms, no rebound)"
                )
            else:
                strike_clause = f"while a {_fmt(s['energy_j'], '.2f')} J strike peaks at over 1 N.m"
            out.append((
                "yield",
                f"During each strike the joint deflected by {_fmt(s.get('deflection_mean_deg'), '.1f')} deg "
                f"on average (maximum {_fmt(s.get('deflection_max_deg'), '.1f')} deg) {current_clause}. "
                f"A force normal to the fingertip pad acts on a {torque_arm_mm:.0f} mm arm about the MCP "
                f"and PIP in the hold pose, so the {BREAKAWAY_TORQUE_NM:.2f} N.m breakaway torque is only "
                f"{breakaway_n:.2f} N at the pad, {strike_clause}: roughly two orders of magnitude more, "
                "so the joint cannot do anything but give way.",
            ))
        if "hold_drift_rad" in s:
            scatter = ""
            if s.get("sigma_r_rad") is not None and np.isfinite(s.get("sigma_r_rad", float("nan"))):
                scatter = (
                    f" The immediate post-strike settling offset scattered with sigma = "
                    f"{_adaptive(s['sigma_r_rad'] * 1000.0, 2)} mrad per strike and is erased when "
                    "the hold is re-commanded."
                )
            out.append((
                "no damage",
                f"Over {s['n_strikes']} usable impacts at {_fmt(s['energy_j'], '.3f')} J the settled "
                "hold pose, re-commanded before every strike, drifted by "
                f"{_adaptive(s['hold_drift_rad'], sign=True)} +/- {_adaptive(s['hold_drift_ci95_rad'])} rad "
                f"at the {s['hold_drift_joint']} (fitted slope x N, 95% CI), i.e. below "
                f"{_adaptive(abs(s['hold_drift_mm']) + s['hold_drift_ci95_mm'], 2)} mm at the fingertip; "
                f"the experiment resolves a drift of {_adaptive(s.get('hold_detectable_mm'), 3)} mm."
                + scatter,
            ))
        elif "cumulative_drift_rad" in s:
            out.append((
                "cumulative offset",
                f"Cumulative joint offset over {s['n_strikes']} impacts at "
                f"{_fmt(s['energy_j'], '.3f')} J was "
                f"{_adaptive(s['cumulative_drift_rad'], sign=True)} +/- "
                f"{_adaptive(s['cumulative_drift_ci95_rad'])} rad (fitted slope x N, 95% CI), "
                f"i.e. below "
                f"{_adaptive(abs(s['cumulative_drift_mm']) + s['cumulative_drift_ci95_mm'], 2)}"
                f" mm at the fingertip; the experiment resolves a cumulative drift of "
                f"{_adaptive(s.get('detectable_drift_mm'), 3)} mm.",
            ))
        if s.get("tactile_recorded"):
            out.append((
                "tactile honesty",
                "The tactile sensor's 83.3 Hz frame rate cannot resolve the impact transient; tactile "
                "data are used only to confirm contact and to check sensor baseline integrity before "
                "and after each strike. Impact energy is determined geometrically from the pendulum "
                "and cross-checked against high-speed video."
                f" Raw frames at {_fmt(s.get('tactile_frame_hz'), '.0f')} Hz confirmed contact on "
                f"{s.get('tactile_contact_strikes')} of {s['n_strikes']} strikes, and the pad's summed "
                f"normal force differed by {_fmt(s.get('tactile_shift_mean_n'), '+.3f')} N on average "
                f"({_fmt(s.get('tactile_shift_max_n'), '.3f')} N at worst) between the 0.5 s before "
                "each strike and the settled window after it.",
            ))
        else:
            out.append((
                "tactile honesty",
                "Tactile data were not recorded during the impact test: the sensor's 83.3 Hz frame "
                "rate cannot resolve a 10 ms transient, so the joint response was characterised from "
                "the actuator encoders and current alone, with contact confirmed on high-speed video. "
                "Impact energy is determined geometrically from the pendulum and cross-checked "
                "against the video.",
            ))
    return out


def _tex(text: str) -> str:
    """Escape what bites, and spell the two symbols the prose needs.

    Escaping runs first: the replacements it inserts contain no characters that
    the symbol substitution would then mangle.
    """

    for old, new in (("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(old, new)
    for old, new in (("+/-", r"$\pm$"), ("sigma", r"$\sigma$")):
        text = text.replace(old, new)
    return text


def latex_blocks(
    campaign: Campaign,
    sigma: Dict[str, Any],
    impact: List[Dict[str, Any]],
    sentences: Sequence[Tuple[str, str]],
) -> str:
    """LaTeX tabular rows plus the claim sentences, ready to paste."""

    lines: List[str] = []
    lines.append("% ---- reliability summary -------------------------------------------")
    lines.append("% digit & phase & n & s (mm) & R=3s (mm) & 95% CI on s (mm) & B (mm)")
    lines.append(r"% \begin{tabular}{llrrrcr}")
    for digit in campaign.digits:
        for phase in PHASES:
            point = campaign.point(digit, phase)
            if point is None or point.stats is None:
                continue
            s = point.stats
            ci = (
                f"{s['std_ci95_low']:.4f}--{s['std_ci95_high']:.4f}"
                if "std_ci95_low" in s
                else "--"
            )
            back = (
                f"${point.backlash['backlash_mm']:+.4f} \\pm {point.backlash['ci95_mm']:.4f}$"
                if point.backlash
                else "--"
            )
            lines.append(
                f"{digit} & {_tex(phase)} & {s['n']} & {s['std']:.4f} & "
                f"{s['R_3sigma']:.4f} & {ci} & {back} \\\\"
            )
    lines.append("")
    lines.append("% ---- sigma-ratio bounds --------------------------------------------")
    conf = next(
        (
            _conf(cmp)
            for comparisons in sigma.values()
            for cmp in comparisons.values()
            if "unavailable" not in cmp
        ),
        "95%",
    )
    lines.append(
        f"% digit & comparison & sigma ratio & F & p & {conf} upper bound & min detectable"
    )
    for digit, comparisons in per_digit_items(sigma):
        for label, cmp in comparisons.items():
            if not cmp or "unavailable" in cmp:
                continue
            p = "--" if cmp.get("p") is None else f"{cmp['p']:.3f}"
            f_stat = "--" if cmp.get("F") is None else f"{cmp['F']:.3f}"
            upper = "--" if cmp.get("sigma_ratio_upper") is None else f"{cmp['sigma_ratio_upper']:.2f}"
            detect = cmp.get("min_detectable_ratio")
            detect_s = "--" if detect is None or not np.isfinite(detect) else f"{detect:.2f}"
            lines.append(
                f"{digit} & {_tex(label)} & {cmp['sigma_ratio']:.3f} & {f_stat} & {p} & "
                f"{upper} & {detect_s} \\\\"
            )
    lines.append("")
    lines.append("% ---- impact summary ------------------------------------------------")
    for s in impact:
        rows = [
            ("Strikes (usable / completed)", f"{s['n_strikes']} / {s.get('n_completed', s['n_strikes'])}"),
            ("Energy (mJ)", _fmt(s["energy_j"], ".1f", scale=1000.0)),
            ("Impact speed (m/s)", _fmt(s["impact_speed_m_s"], ".2f")),
            *(
                [("Effective striker mass (g)", _fmt(s["effective_mass_kg"], ".0f", scale=1000.0))]
                if s.get("effective_mass_kg")
                else []
            ),
            ("Peak deflection, mean (deg)", _fmt(s.get("deflection_mean_deg"), ".2f")),
            ("Peak deflection, max (deg)", _fmt(s.get("deflection_max_deg"), ".2f")),
            (
                "Peak current (mA)",
                _fmt(s.get("peak_current_max_ma"), ".0f")
                + (
                    f" (at the {s['current_limit_ma']:.0f} mA limit)"
                    if s.get("saturated")
                    else ""
                ),
            ),
            ("Mean recovery (s)", _fmt(s.get("recovery_mean_s"), ".3f")),
            (
                "Settled hold-pose drift (mm)",
                f"${_adaptive(s['hold_drift_mm'], sign=True)} \\pm {_adaptive(s['hold_drift_ci95_mm'])}$"
                if "hold_drift_mm" in s
                else "--",
            ),
            ("Detectable hold-pose drift (mm)", _adaptive(s.get("hold_detectable_mm"))),
            (
                "Post-strike settling offset, cumulative (mm)",
                f"${_adaptive(s['cumulative_drift_mm'], sign=True)} \\pm "
                f"{_adaptive(s['cumulative_drift_ci95_mm'])}$"
                if "cumulative_drift_mm" in s
                else "--",
            ),
            ("Detectable settling drift (mm)", _adaptive(s.get("detectable_drift_mm"))),
            *(
                [
                    ("Tactile contact confirmed", f"{s.get('tactile_contact_strikes')}/{s['n_strikes']}"),
                    (
                        "Tactile baseline shift, mean / worst (N)",
                        f"{_fmt(s.get('tactile_shift_mean_n'), '+.3f')} / "
                        f"{_fmt(s.get('tactile_shift_max_n'), '.3f')}",
                    ),
                ]
                if s.get("tactile_recorded")
                else []
            ),
        ]
        for name, value in rows:
            lines.append(f"{_tex(name)} & {value} \\\\")
        lines.append("")
    lines.append("% ---- claim sentences -----------------------------------------------")
    for title, text in sentences:
        lines.append(f"% [{_tex(title)}]")
        for chunk in _wrap(_tex(text), 78):
            lines.append(chunk)
        lines.append("")
    return "\n".join(lines)


def _wrap(text: str, width: int) -> List[str]:
    words, out, line = text.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def build_report(
    campaign: Campaign,
    *,
    alpha: float = 0.05,
    arm_mm: Optional[float] = None,
    impact_exclusions: Optional[Dict[str, Any]] = None,
) -> Tuple[Report, Dict[str, Any], List[Tuple[str, str]]]:
    report = Report()
    report.rule("MIDAS RELIABILITY CAMPAIGN", "=")
    report.add()
    report.add(f"  repeatability sessions : {len(campaign.repeatability)}")
    report.add(f"  endurance runs         : {len(campaign.endurance)}")
    report.add(f"  impact runs            : {len(campaign.impact)}")
    report.add(f"  health checks          : {len(campaign.health)}")
    for point in campaign.repeatability:
        report.add(f"    repeatability  {point.phase:<15}{point.digit:<8}{point.path.name}")
    for run in campaign.endurance:
        report.add(f"    endurance      {'':<23}{run.path.name}")
    for run in campaign.impact:
        report.add(f"    impact         {'':<23}{run.path.name}")
    for run in campaign.health:
        report.add(
            f"    health         {str(run.manifest.get('phase', '')):<23}{run.path.name}"
        )
    for path in campaign.unknown:
        report.add(f"    ! not a recognised run directory: {path}")
    for problem in campaign.problems:
        report.add(f"    ! {problem}")
    report.add()

    validity = section_validity(report, campaign)
    sigma = section_repeatability(report, campaign, alpha)
    backlash = section_backlash(report, campaign)
    endurance = section_endurance(report, campaign)
    impact = section_impact(report, campaign, arm_mm, exclusions=impact_exclusions)
    sentences = claim_sentences(
        campaign, sigma, backlash, endurance, impact, arm_mm=arm_mm
    )

    report.rule("5. CLAIM SENTENCES", "=")
    report.add()
    if not sentences:
        report.add("  nothing to claim yet: no comparable pair of time points")
        report.add()
    unbounded = [
        f"{digit} {label}"
        for digit, comparisons in per_digit_items(sigma)
        for label, cmp in comparisons.items()
        if cmp and "unavailable" not in cmp and "sigma_ratio_upper" not in cmp
    ]
    if unbounded:
        # A repeatability claim without its bound is the overclaim this module
        # exists to prevent, so the sentence is withheld rather than softened.
        text = (
            f"! no sentence written for {len(unbounded)} comparison(s): "
            + "; ".join(unbounded)
        )
        for i, chunk in enumerate(_wrap(text, 74)):
            report.add(("  " if i == 0 else "    ") + chunk)
        report.add("    the sigma-ratio upper bound is unavailable, and a repeatability")
        report.add("    claim without its bound is exactly the overclaim to avoid.")
        report.add()
    for title, text in sentences:
        report.add(f"[{title}]")
        for chunk in _wrap(text, 78):
            report.add(f"  {chunk}")
        report.add()

    payload = {
        "problems": list(campaign.problems),
        "unknown_paths": [str(x) for x in campaign.unknown],
        "validity": validity,
        "repeatability": {
            digit: {
                phase: {
                    "stats": p.stats,
                    "backlash": p.backlash,
                    "scale_mm_per_rad": p.scale_mm_per_rad,
                    "scale_r2": p.scale_r2,
                    "path": str(p.path),
                    "notes": p.notes,
                }
                for phase in PHASES
                for p in [campaign.point(digit, phase)]
                if p is not None
            }
            for digit in campaign.digits
        },
        "sigma_comparisons": sigma,
        "backlash_comparisons": backlash,
        "endurance": endurance,
        "impact": impact,
        "claims": [{"title": t, "text": x} for t, x in sentences],
    }
    return report, payload, sentences


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dirs", nargs="+", help="Run directories, or a directory of them.")
    parser.add_argument("--out", default=None,
                        help="Write the report, the machine-readable JSON and (with "
                             "--latex) the tables into this directory.")
    parser.add_argument("--latex", action="store_true",
                        help="Also emit LaTeX tabular rows and the claim sentences.")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Two-sided significance level, and 1-alpha for the "
                             "one-sided sigma-ratio bound.")
    parser.add_argument("--moment-arm-mm", type=float, default=None,
                        help="Fingertip displacement per joint radian, for expressing drift in mm. "
                             "Default: each impact run's own strike_geometry from its manifest, "
                             f"else {FINGERTIP_ARM_MM:.0f} mm/rad (the 30/30 deg hold pose).")
    parser.add_argument("--impact-reject-notes", default=None,
                        help="Comma-separated operator notes that mark a missed or double strike, "
                             "e.g. '0,1,miss'. Overrides the run's exclusions.yaml.")
    parser.add_argument("--impact-min-peak-deg", type=float, default=None,
                        help="Exclude strikes whose peak deflection is below this (glancing contact). "
                             "Overrides the run's exclusions.yaml.")
    args = parser.parse_args(argv)
    # Out-of-range values do not fail loudly downstream, they quietly produce a
    # NaN bound or a sign-flipped millimetre; and an alpha other than 0.05 is a
    # legitimate thing to ask for, so the labels follow it rather than the
    # value being rejected.
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be strictly between 0 and 1")
    if args.moment_arm_mm is not None and not args.moment_arm_mm > 0.0:
        parser.error("--moment-arm-mm must be positive (it is a lever length)")

    campaign = discover([Path(p) for p in args.run_dirs])
    if not (campaign.repeatability or campaign.endurance or campaign.impact or campaign.health):
        # Say why before giving up: "no recognisable run directories" on its own
        # sends the operator looking for a typo when the real answer is that a
        # manifest is half-written.
        for problem in campaign.problems:
            print(f"  ! {problem}", file=sys.stderr)
        for path in campaign.unknown:
            print(f"  ! not a recognised run directory: {path}", file=sys.stderr)
        parser.error("no recognisable run directories among the arguments")

    impact_exclusions = {
        "reject_notes": (
            [v.strip() for v in args.impact_reject_notes.split(",") if v.strip()]
            if args.impact_reject_notes
            else None
        ),
        "min_peak_deflection_deg": args.impact_min_peak_deg,
    }
    report, payload, sentences = build_report(
        campaign, alpha=args.alpha, arm_mm=args.moment_arm_mm, impact_exclusions=impact_exclusions
    )
    text = str(report)
    tex = (
        latex_blocks(campaign, payload["sigma_comparisons"], payload["impact"], sentences)
        if args.latex
        else ""
    )
    sys.stdout.write(text)
    if tex:
        sys.stdout.write("\n" + tex + "\n")

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "campaign_report.txt").write_text(text, encoding="utf-8")
        write_atomic_json(out_dir / "campaign_summary.json", payload)
        written = ["campaign_report.txt", "campaign_summary.json"]
        if tex:
            (out_dir / "campaign_tables.tex").write_text(tex + "\n", encoding="utf-8")
            written.append("campaign_tables.tex")
        print(f"wrote {', '.join(written)} to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

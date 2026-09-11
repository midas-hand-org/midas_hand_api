"""Pool impact runs that struck the same digit at the same pose and angle.

A block that lost strikes to misses is topped up with a second run rather than
re-done, and ``campaign.py`` summarises one run directory at a time. This writes
a new run directory whose ``strikes.csv`` and ``impact_events/`` are the
concatenation of the inputs, renumbered in order, so every existing tool works
on it unchanged. The manifest is the first run's, with ``pooled_from`` added;
``exclusions.yaml`` is copied from the first run that has one.

Usage::

    python -m experiments.analysis.pool_impact_runs \
        ~/midas_experiments/20260907-173702_impact ~/midas_experiments/<top-up run> \
        --out ~/midas_experiments/20260907-173702_impact_pooled
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml

from experiments.common.telemetry import read_csv_rows


def _manifest(run: Path, name: str = "run.yaml") -> dict:
    p = run / name
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def _same_condition(a: dict, b: dict) -> List[str]:
    """Return the settings that differ and would make pooling wrong."""

    problems = []
    sa, sb = a.get("settings") or {}, b.get("settings") or {}
    for key in ("digit", "angle_deg", "striker", "mass_kg", "length_m", "pivot_offset_m", "tip_mass_kg"):
        if sa.get(key) != sb.get(key):
            problems.append(f"{key}: {sa.get(key)!r} vs {sb.get(key)!r}")
    ha, hb = a.get("hold_pose_rad"), b.get("hold_pose_rad")
    if ha is not None and hb is not None and not np.allclose(ha, hb, atol=1e-3):
        problems.append("hold_pose_rad differs")
    ca, cb = a.get("config") or {}, b.get("config") or {}
    for key in ("goal_current_limit", "position_p_gain", "position_d_gain"):
        if ca.get(key) != cb.get(key):
            problems.append(f"{key}: {ca.get(key)!r} vs {cb.get(key)!r}")
    return problems


def pool(runs: List[Path], out: Path, *, force: bool = False) -> Path:
    if out.exists():
        raise FileExistsError(f"{out} exists; choose another --out")
    manifests = [_manifest(r) for r in runs]
    for r, m in zip(runs[1:], manifests[1:]):
        problems = _same_condition(manifests[0], m)
        if problems and not force:
            raise SystemExit(f"{r.name} differs from {runs[0].name} in: " + "; ".join(problems)
                             + "\n(pass --force to pool anyway)")
    out.mkdir(parents=True)
    (out / "impact_events").mkdir()

    header: Optional[List[str]] = None
    rows_out: List[dict] = []
    k = 0
    for run in runs:
        rows = read_csv_rows(run / "strikes.csv")
        if header is None and rows:
            header = list(rows[0].keys())
        for row in rows:
            old = int(row["strike"])
            k += 1
            row = dict(row)
            row["strike"] = str(k)
            row["source_run"] = run.name
            row["source_strike"] = str(old)
            rows_out.append(row)
            for ext in ("npz", "yaml"):
                src = run / "impact_events" / f"strike_{old:04d}.{ext}"
                if src.exists():
                    shutil.copy2(src, out / "impact_events" / f"strike_{k:04d}.{ext}")
    if header is None:
        raise SystemExit("no strikes to pool")
    header = header + ["source_run", "source_strike"]
    with (out / "strikes.csv").open("w", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for row in rows_out:
            fh.write(",".join(str(row.get(c, "")) for c in header) + "\n")

    manifest = dict(manifests[0])
    manifest["pooled_from"] = [str(r) for r in runs]
    manifest["experiment"] = "impact"
    (out / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    ends = [_manifest(r, "run_end.yaml") for r in runs]
    end = dict(ends[0]) if ends and ends[0] else {}
    end["strikes_completed"] = int(sum(int(e.get("strikes_completed") or 0) for e in ends))
    end["pooled_from"] = [str(r) for r in runs]
    (out / "run_end.yaml").write_text(yaml.safe_dump(end, sort_keys=False))
    for run in runs:
        if (run / "exclusions.yaml").exists():
            shutil.copy2(run / "exclusions.yaml", out / "exclusions.yaml")
            break
    with (out / "events.jsonl").open("w") as fh:
        for run in runs:
            src = run / "events.jsonl"
            if src.exists():
                fh.write(src.read_text())
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--force", action="store_true", help="Pool even if the conditions differ.")
    args = parser.parse_args(argv)
    out = pool([Path(r) for r in args.runs], Path(args.out), force=args.force)
    n = len(read_csv_rows(out / "strikes.csv"))
    print(f"pooled {len(args.runs)} runs, {n} strikes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

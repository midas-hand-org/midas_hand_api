"""Loading run outputs. numpy only, so this is safe to import anywhere."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from experiments.common.telemetry import read_csv_parts, read_csv_rows


def _to_float(values) -> np.ndarray:
    out = np.empty(len(values), dtype=float)
    for i, v in enumerate(values):
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            out[i] = np.nan
    return out


class Run:
    """One experiment run directory."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)

    @property
    def manifest(self) -> Dict[str, Any]:
        p = self.path / "run.yaml"
        return yaml.safe_load(p.read_text()) if p.exists() else {}

    @property
    def manifest_end(self) -> Dict[str, Any]:
        p = self.path / "run_end.yaml"
        return yaml.safe_load(p.read_text()) if p.exists() else {}

    def table(self, name: str) -> Dict[str, np.ndarray]:
        """Read a CSV into ``{column: array}``, floats where possible."""

        rows = read_csv_rows(self.path / name)
        return self._columns(rows)

    def stream(self) -> Dict[str, np.ndarray]:
        return self._columns(read_csv_parts(self.path / "stream", "stream"))

    @staticmethod
    def _columns(rows: List[Dict[str, str]]) -> Dict[str, np.ndarray]:
        if not rows:
            return {}
        out: Dict[str, np.ndarray] = {}
        for key in rows[0]:
            raw = [r.get(key, "") for r in rows]
            arr = _to_float(raw)
            out[key] = np.array(raw, dtype=object) if np.all(np.isnan(arr)) else arr
        return out

    def events(self) -> List[Dict[str, Any]]:
        import json

        p = self.path / "events.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

    def impact_events(self) -> List[Dict[str, np.ndarray]]:
        out = []
        for npz in sorted((self.path / "impact_events").glob("strike_*.npz")):
            with np.load(npz) as data:
                out.append({k: data[k] for k in data.files} | {"_path": npz})
        return out


def rolling(x: np.ndarray, window: int, fn=np.median) -> np.ndarray:
    """Centred rolling statistic, NaN-safe at the edges."""

    n = len(x)
    if window <= 1 or n == 0:
        return np.asarray(x, dtype=float)
    half = window // 2
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        chunk = x[lo:hi]
        chunk = chunk[~np.isnan(chunk)]
        if chunk.size:
            out[i] = fn(chunk)
    return out


def rolling_band(x: np.ndarray, window: int):
    """Rolling median with an interquartile band."""

    return (
        rolling(x, window, np.median),
        rolling(x, window, lambda c: np.percentile(c, 25)),
        rolling(x, window, lambda c: np.percentile(c, 75)),
    )


def linear_drift_per(x: np.ndarray, y: np.ndarray, per: float) -> Optional[Dict[str, float]]:
    """Least-squares slope, expressed per ``per`` units of x."""

    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return None
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    resid = y[ok] - (slope * x[ok] + intercept)
    n = int(ok.sum())
    se = float(np.sqrt(np.sum(resid**2) / (n - 2) / np.sum((x[ok] - x[ok].mean()) ** 2)))
    return {
        "slope_per_unit": float(slope),
        "drift_per": float(slope * per),
        "se_per": float(se * per),
        "ci95_per": float(1.96 * se * per),
        "n": n,
    }

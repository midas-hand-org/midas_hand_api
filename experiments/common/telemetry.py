"""Durable, resumable log writers for long unattended runs.

Design constraints that shaped this:

* A 12 h run must survive a power cut with everything up to the last cycle
  intact, so the low-rate table fsyncs every row.
* A crash mid-write leaves a torn final line. :meth:`CsvTableWriter.open` repairs
  that on resume instead of leaving a ragged file for the analysis code.
* The tactile Qt recorder's format (one row per taxel per frame, buffered in RAM
  until stop) would be ~7e8 rows over 12 h. Nothing here buffers.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


class CsvTableWriter:
    """Append-only CSV with a fixed, declared column set.

    Rows are dicts; missing keys are written empty and unknown keys raise, so a
    schema drift shows up immediately rather than as a silently shifted column.
    """

    def __init__(
        self,
        path: Path | str,
        columns: Sequence[str],
        *,
        fsync_every: int = 1,
    ) -> None:
        self.path = Path(path)
        self.columns = list(columns)
        self.fsync_every = int(fsync_every)
        self._fh = None
        self._writer: Optional[csv.DictWriter] = None
        self._since_sync = 0
        self.rows_written = 0
        self.rows_repaired = 0

    def open(self, *, resume: bool = False) -> "CsvTableWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.path.exists() and self.path.stat().st_size > 0
        if existing and resume:
            self.rows_repaired = self._repair_tail()
        elif existing and not resume:
            raise FileExistsError(
                f"{self.path} already exists; pass resume=True to append to it"
            )
        self._fh = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._fh, fieldnames=self.columns, extrasaction="raise", restval=""
        )
        if not existing:
            self._writer.writeheader()
            self._flush(force=True)
        return self

    def _repair_tail(self) -> int:
        """Drop a trailing partial row left by a crash. Returns rows dropped."""
        raw = self.path.read_bytes()
        if not raw:
            return 0
        if raw.endswith(b"\n"):
            # Still validate the last complete row's field count.
            lines = raw.splitlines()
            if len(lines) <= 1:
                return 0
            if len(next(csv.reader([lines[-1].decode("utf-8", "replace")]))) == len(
                self.columns
            ):
                return 0
            keep = b"\n".join(lines[:-1]) + b"\n"
            self.path.write_bytes(keep)
            return 1
        cut = raw.rfind(b"\n")
        self.path.write_bytes(raw[: cut + 1] if cut >= 0 else b"")
        return 1

    def write(self, row: Mapping[str, Any]) -> None:
        if self._writer is None:
            raise RuntimeError("CsvTableWriter.open() must be called first")
        self._writer.writerow(dict(row))
        self.rows_written += 1
        self._since_sync += 1
        self._flush()

    def _flush(self, *, force: bool = False) -> None:
        if self._fh is None:
            return
        self._fh.flush()
        if force or (self.fsync_every and self._since_sync >= self.fsync_every):
            os.fsync(self._fh.fileno())
            self._since_sync = 0

    def close(self) -> None:
        if self._fh is not None:
            self._flush(force=True)
            self._fh.close()
            self._fh = None
            self._writer = None

    def __enter__(self) -> "CsvTableWriter":
        if self._fh is None:
            self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RotatingCsvWriter:
    """A :class:`CsvTableWriter` that starts a new part past a size limit.

    Parts are ``<stem>_0000.csv``, ``<stem>_0001.csv``, ... each with its own
    header, so any part is independently readable. Resuming always opens a fresh
    part rather than appending into a possibly-torn one.
    """

    def __init__(
        self,
        directory: Path | str,
        stem: str,
        columns: Sequence[str],
        *,
        max_bytes: int = 128 * 1024 * 1024,
        fsync_every: int = 200,
    ) -> None:
        self.directory = Path(directory)
        self.stem = stem
        self.columns = list(columns)
        self.max_bytes = int(max_bytes)
        self.fsync_every = int(fsync_every)
        self._part = -1
        self._writer: Optional[CsvTableWriter] = None
        self.rows_written = 0

    def open(self) -> "RotatingCsvWriter":
        self.directory.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.directory.glob(f"{self.stem}_*.csv"))
        self._part = int(existing[-1].stem.split("_")[-1]) if existing else -1
        self._rotate()
        return self

    def _rotate(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self._part += 1
        path = self.directory / f"{self.stem}_{self._part:04d}.csv"
        self._writer = CsvTableWriter(
            path, self.columns, fsync_every=self.fsync_every
        ).open()

    def write(self, row: Mapping[str, Any]) -> None:
        if self._writer is None:
            raise RuntimeError("RotatingCsvWriter.open() must be called first")
        self._writer.write(row)
        self.rows_written += 1
        if self._writer.path.stat().st_size >= self.max_bytes:
            self._rotate()

    @property
    def parts(self) -> List[Path]:
        return sorted(self.directory.glob(f"{self.stem}_*.csv"))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self) -> "RotatingCsvWriter":
        if self._writer is None:
            self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class JsonlWriter:
    """Append-only JSON Lines, fsynced per record. For sparse events."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._fh = None
        self.records_written = 0

    def open(self) -> "JsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        return self

    def write(self, record: Mapping[str, Any]) -> None:
        if self._fh is None:
            raise RuntimeError("JsonlWriter.open() must be called first")
        self._fh.write(json.dumps(dict(record), default=str, sort_keys=True) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.records_written += 1

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "JsonlWriter":
        if self._fh is None:
            self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_atomic_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    """Replace ``path`` with ``payload`` atomically.

    Written to a sibling temp file, fsynced, then renamed, so a reader polling
    this file never sees a half-written document.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(dict(payload), fh, default=str, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_csv_rows(path: Path | str) -> List[Dict[str, str]]:
    """Read a CSV written by :class:`CsvTableWriter` back into dicts."""

    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_csv_parts(directory: Path | str, stem: str) -> List[Dict[str, str]]:
    """Read every part of a :class:`RotatingCsvWriter` stream, in order."""

    rows: List[Dict[str, str]] = []
    for part in sorted(Path(directory).glob(f"{stem}_*.csv")):
        rows.extend(read_csv_rows(part))
    return rows


def wide_columns(prefix: str, count: int, *, width: int = 2) -> List[str]:
    """Return ``prefix_m00 .. prefix_mNN``, zero-padded so lexical sort works."""

    return [f"{prefix}_m{i:0{width}d}" for i in range(count)]


def wide_row(prefix: str, values: Iterable[float], *, width: int = 2) -> Dict[str, float]:
    """Expand an array into the columns produced by :func:`wide_columns`."""

    return {f"{prefix}_m{i:0{width}d}": v for i, v in enumerate(values)}

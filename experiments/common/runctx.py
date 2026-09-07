"""Run directories, manifests, heartbeats and shutdown handling."""

from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .telemetry import JsonlWriter, write_atomic_json

DEFAULT_ROOT = Path.home() / "midas_experiments"


def git_state(repo: Optional[Path] = None) -> Dict[str, Any]:
    """Return the commit and dirty flag, failing soft outside a checkout."""

    cwd = str(repo or Path.cwd())
    def run(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                args, cwd=cwd, capture_output=True, text=True, timeout=5, check=False
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain")
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def config_snapshot(config) -> Dict[str, Any]:
    """Everything about the hand configuration that defines the condition.

    Gains and current limits are not incidental: they *are* the experimental
    condition, so they belong in the manifest rather than only in the code.
    """

    return {
        "motor_ids": list(config.motor_ids),
        "port": config.port,
        "baudrate": config.baudrate,
        "operating_mode": config.operating_mode,
        "position_p_gain": config.position_p_gain,
        "position_i_gain": config.position_i_gain,
        "position_d_gain": config.position_d_gain,
        "goal_current_limit": config.goal_current_limit,
        "home_offsets": [float(v) for v in config.home_offsets],
        "joint_signs": [float(v) for v in config.joint_signs],
        "joint_lower_limits": [float(v) for v in config.joint_lower_limits],
        "joint_upper_limits": [float(v) for v in config.joint_upper_limits],
        "passive_joint_indices": list(config.passive_joint_indices),
        "pip_motor_indices": list(config.pip_motor_indices),
    }


@dataclass
class RunContext:
    """Owns the run directory, manifest, event log and heartbeat."""

    experiment: str
    root: Path = DEFAULT_ROOT
    tag: str = ""
    run_dir: Path = field(init=False)
    events: JsonlWriter = field(init=False)
    _stop_requested: bool = field(default=False, init=False)
    _resumed: bool = field(default=False, init=False)

    def __init__(
        self,
        experiment: str,
        *,
        root: Path | str = DEFAULT_ROOT,
        tag: str = "",
        run_dir: Optional[Path | str] = None,
        started_at: Optional[str] = None,
    ) -> None:
        self.experiment = experiment
        self.root = Path(root)
        self.tag = tag
        self._stop_requested = False
        self._resumed = run_dir is not None
        if run_dir is not None:
            self.run_dir = Path(run_dir)
            if not self.run_dir.exists():
                raise FileNotFoundError(f"Cannot resume: {self.run_dir} does not exist")
        else:
            stamp = started_at or datetime.now().strftime("%Y%m%d-%H%M%S")
            suffix = f"_{tag}" if tag else ""
            base = self.root / f"{stamp}_{experiment}{suffix}"
            # The stamp has one-second resolution, and these tools get re-run
            # immediately after an operator fixes something. Disambiguate rather
            # than aborting on a collision.
            candidate = base
            for attempt in range(1, 100):
                try:
                    candidate.mkdir(parents=True, exist_ok=False)
                    break
                except FileExistsError:
                    candidate = base.with_name(f"{base.name}-{attempt}")
            else:
                raise FileExistsError(f"Could not find a free run directory near {base}")
            self.run_dir = candidate
        self.events = JsonlWriter(self.run_dir / "events.jsonl").open()

    # -- properties --------------------------------------------------------

    @property
    def resumed(self) -> bool:
        return self._resumed

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    @property
    def heartbeat_path(self) -> Path:
        return self.run_dir / "progress.json"

    # -- manifest ----------------------------------------------------------

    def write_manifest(self, payload: Dict[str, Any], *, name: str = "run.yaml") -> Path:
        """Write a manifest, never overwriting an earlier one on resume."""

        path = self.run_dir / name
        if path.exists():
            n = 1
            while (self.run_dir / f"{path.stem}_resume{n}{path.suffix}").exists():
                n += 1
            path = self.run_dir / f"{path.stem}_resume{n}{path.suffix}"
        base = {
            "experiment": self.experiment,
            "tag": self.tag,
            "written_at": datetime.now().isoformat(timespec="seconds"),
            "argv": list(sys.argv),
            "hostname": platform.node(),
            "python": sys.version.split()[0],
            "git": git_state(),
        }
        base.update(payload)
        path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        return path

    # -- events and heartbeat ---------------------------------------------

    def event(self, kind: str, **fields: Any) -> None:
        self.events.write({"kind": kind, "at": datetime.now().isoformat(timespec="seconds"), **fields})

    def heartbeat(self, **fields: Any) -> None:
        write_atomic_json(self.heartbeat_path, fields)

    def free_gb(self) -> float:
        return shutil.disk_usage(self.run_dir).free / 1e9

    # -- shutdown ----------------------------------------------------------

    def install_signal_handlers(self) -> None:
        """Request a clean stop on SIGINT/SIGTERM, and escalate on a second one.

        The first signal only sets a flag, because doing serial I/O from a
        signal handler is how a shutdown ends up leaving a motor torqued on.

        The second signal raises immediately. Installing a flag-only handler
        replaces Python's default SIGINT behaviour, so without this escalation
        Ctrl-C becomes inert whenever the loop is somewhere that does not check
        the flag -- inside a long move, or blocked on input() at a prompt. The
        raise still unwinds through the caller's finally, so teardown runs.
        """

        def handler(signum, _frame):
            if self._stop_requested:
                # Second time: the operator means it.
                signal.signal(signum, signal.SIG_DFL)
                print(f"\n[{self.experiment}] second interrupt -- stopping now")
                raise KeyboardInterrupt
            self._stop_requested = True
            print(
                f"\n[{self.experiment}] signal {signum} received; stopping at the "
                f"next safe point. Press Ctrl-C again to stop immediately."
            )

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # not on the main thread
                pass

    def close(self) -> None:
        self.events.close()

    def __enter__(self) -> "RunContext":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

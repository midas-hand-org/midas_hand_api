# ICRA characterisation experiments

Test harness for the MIDAS Hand ICRA submission, covering paper sections IV-A
(compliance and impact robustness) and IV-C (reliability and repeatability).

Not part of the installed `midas_hand_api` package — these are paper-specific
procedures, not library API. Run them from the repository root.

```
experiments/
  common/      clock, telemetry writers, safety monitor, poses, metrics, capture, rig
  sim/         hardware doubles, so a 12 h runner can be validated in ~2 minutes
  bench/       check_fk.py, measure_read_rate.py
  docs/        SOP_repeatability.md, SOP_endurance.md, SOP_impact.md
  analysis/    log loading, figures, and the campaign report
  repeatability.py  endurance_run.py  impact_test.py
```

Integrity checking is **not** a script here: `examples/smoke_test.py` already
covers ping, model check and hardware error status, and the one thing that
matters beyond it is recording the calibration hash per time point.

## Campaign order

```bash
# 0. once, before anything: make the USB latency timer persistent.
#    At the 16 ms default the read rate silently caps near 62.5 Hz.
./setup_dynamixel_latency.sh

# 1. confirm the kinematics on this hand (~15 min, once)
python -m experiments.bench.check_fk --against-pinocchio --check-signs --poses

# 2. baseline
python examples/smoke_test.py
sha256sum ~/.midas_hand/config.yaml | tee -a ~/midas_experiments/calibration_log.txt
python -m experiments.repeatability --phase baseline --digit index
python -m experiments.repeatability --phase baseline --digit thumb

# 3. the 12 h run (rehearse in dry-run first -- always)
python -m experiments.endurance_run --dry-run --duration-h 12
python -m experiments.endurance_run --duration-h 12 --operator <initials> \
    --object "silicone 45A sleeve over 36 mm alu core"

# 4. post-endurance (cool 30-45 min first)
python examples/smoke_test.py
sha256sum ~/.midas_hand/config.yaml   # must match the baseline hash
python -m experiments.repeatability --phase post_endurance --digit index
python -m experiments.repeatability --phase post_endurance --digit thumb

# 5. impact -- size the capture rate first, it is not guessable
python -m experiments.bench.measure_read_rate --samples 2000
python -m experiments.impact_test --strikes 30 --angle-deg 45 --capture-hz <measured>

# 6. post-impact
sha256sum ~/.midas_hand/config.yaml   # must still match
python -m experiments.repeatability --phase post_impact --digit index
python -m experiments.repeatability --phase post_impact --digit thumb

# 7. the paper's numbers, tables and figures
python -m experiments.analysis.campaign ~/midas_experiments/* --out figures/ --latex
python -m experiments.analysis.figures --endurance <run> --impact <run> \
    --repeatability <baseline> <post_endurance> <post_impact> --out figures/
```

Read the SOP in `docs/` before each experiment. The measurement-validity
decisions live there, and several of them — indicator measuring force, object
material, never re-homing mid-campaign — will silently invalidate results if
ignored.

## Dry-run mode

Every runner takes `--dry-run`, which swaps in a simulated bus and tactile
sensor with first-order tracking, a lumped thermal model that settles near the
49 °C v1 observed, current saturation at the goal-current limit, and injectable
faults. A full 12 h / 30,857-cycle endurance run validates in about two minutes.

```bash
python -m experiments.endurance_run --dry-run --duration-h 12
python -m experiments.endurance_run --dry-run --max-cycles 3000 --sim-overheat-after-s 600
python -m experiments.endurance_run --dry-run --max-cycles 2000 --sim-tactile-drop-after-s 300
```

**Do not go to the bench until a simulated 12 h run completes and survives a
mid-run `SIGKILL` followed by `--resume`.**

## Output

Runs land in `~/midas_experiments/<timestamp>_<experiment>[_<tag>]/`, outside the
repository. A 12 h endurance run produces about 18 MB.

| File | Contents |
|---|---|
| `run.yaml` / `run_end.yaml` | git commit, argv, full hand config, gains, current limit, final status |
| `cycles.csv` | one row per grasp cycle, 96 columns — the file the figures come from |
| `stream/stream_NNNN.csv` | full telemetry for one cycle in every 100, rotated by size |
| `impact_events/strike_NNNN.npz` | ring-buffer capture, ±2 s around a strike, with a `.yaml` sidecar |
| `events.jsonl` | thermal pauses, aborts, tactile reconnects, resumes |
| `progress.json` | heartbeat — `watch -n5 cat progress.json` |

## Monitoring a live run

```bash
watch -n5 cat ~/midas_experiments/<run>/progress.json
```

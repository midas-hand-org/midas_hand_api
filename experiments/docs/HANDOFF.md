# Handoff — ICRA reliability campaign

State as of **7 Sep 2026**. Branch `ICRA_test`, 24 commits ahead of `main`.

Covers the repeatability → endurance → repeatability arc for paper section IV-C.
The impact experiment (section IV-A) is built but **not yet run**.

---

## 1. What exists

```
midas_hand_api/          three shipped-API defects fixed, plus FK (see §2)
experiments/
  common/                clock, telemetry, safety, poses, metrics, capture, rig
  sim/                   simulated bus + tactile, for rehearsing without hardware
  bench/                 check_fk.py, measure_read_rate.py
  analysis/              load, figures, campaign report, publication figure
  docs/                  SOP_repeatability.md, SOP_endurance.md, SOP_impact.md
  repeatability.py  endurance_run.py  impact_test.py
```

Run everything from the repo root with the venv python
(`/home/dyna/midas/midas_env/bin/python`); plain `python3` has no numpy.

---

## 2. Defects found in the shipped API

Each of these silently corrupted a measurement. All are fixed and covered by tests.

| Defect | Consequence |
|---|---|
| **Coupled DIP was identically zero** over the whole working range. The lookup table spans positive PIP angles; motor-space flexion is negative, so `clamp=True` pinned every real pose to 0. | `read_joint_pos()` reported all three DIP joints rigid however flexed the finger was. Any FK-derived fingertip position was wrong. |
| **Tactile Fz parsed unsigned.** One LSB of negative baseline drift transmits `0xFF`, decoding as **+25.5 N**. | A full-scale spike from a near-zero contact. Guarded by an opt-in `fz_wrap_threshold_n`. |
| **Failed sync reads returned stale data silently.** | A comms fault was indistinguishable from "nothing moved". `CommStats` now counts reads, failures and stale returns. |

Also added: the temperature/voltage reader (registers were defined but never read),
and a pure-numpy URDF forward-kinematics module validated against pinocchio to
9e-17 m across all 21 links.

**Paper-text corrections found along the way:**

- Measured taxel pitch is **2.82 mm** (52-point fingertip) and 2.52 mm (thumb),
  not the 1 mm in arXiv v1 §III-D — that is a vendor figure for a different
  configuration.
- Measured tactile frame rate is **90.7 Hz**, above the 83.3 Hz quoted.
- The URDF joint limits match Table II exactly on all 13 joints, which also
  confirms the thumb mapping (motor 2 = CMC side, motor 3 = CMC roll —
  `kinematics.py`'s docstring has these the other way round).

---

## 3. Defects found on hardware

These only appeared on the real hand; the simulator has no encoder quantisation
and no acceleration ramp, so dry runs passed throughout.

| Defect | How it presented |
|---|---|
| **Settle gate never closed.** 0.05 rad/s across 13 motors, against a quantisation floor peaking at 0.048. | Every move ran to timeout; every sample was taken mid-motion while `settled` read 0. Gate now 0.10 rad/s on the moving digit only. |
| **Position D gain of 500 self-oscillates.** Measured 90 mrad peak-to-peak at the PIP (~4.8 mm at the fingertip), 60 mA chatter. | Would have blurred the dial needle and corrupted the free-pose wear metric. Both runners now set **D = 200** and read it back from all 13 motors. |
| **Velocity-only gate returned `settled` on the first poll**, before the joint began accelerating. | Reported arrival with the hand still at the open pose. Stillness now has to be *sustained* (`--settle-dwell-s`) and motion must have been *observed* first. |
| **Travel budget starved.** The close move got `hold_s − sampling` ≈ 0.30 s for ~1.4 rad of travel needing ~0.5 s. | Fingers were told to open before arriving — "brush the box and retreat". `--hold-s` now bounds only the press; travel has its own timeout. |
| **Tracking-error abort at 0.6 rad.** | A current-limited grasp *is* the finger stopping short; killed a run at cycle 10. Tracking error is now recorded but never aborts. |
| **Homing motor 9 without its pre-move.** The middle MCP abduct stop is only reachable with motor 8 at −90°. | Produced a spurious 4.3° "drift" while every other motor stayed under 0.7°. |
| **Signal handlers absent, then wrong.** | Killing a runner left all 13 motors energised; then a flag-only SIGINT handler made Ctrl-C inert at prompts. Now escalates on a second signal. |

---

## 4. Campaign data

All runs are in `~/midas_experiments/`. Calibration pinned at
`sha256 8d35675d…`, **unchanged across the whole campaign** — the before/after
comparison is valid.

### Baseline repeatability (6–7 Sep, 23:46 – 00:26)

100 trials per digit, camera mode, pure position control (mode 3).

| digit | target (rad) | D gain | run |
|---|---|---|---|
| index | −0.170 | *not recorded* (pre-fix, D=500) | `20260906-234607` |
| middle | −0.190 | 200 | `20260907-000438` |
| ring | −0.210 | 200 | `20260907-001922` |
| thumb | −0.350 | 200 | `20260907-002627` |

### Endurance — `20260907-021852`

**17,028 cycles in 12.00 h. Completed, zero interventions, zero thermal pauses,
zero hardware errors.** 3.3× arXiv v1's 5,143 cycles.

| Result | Value |
|---|---|
| Steady-state temperature | **48 °C** (v1: 49 °C) |
| Free-pose tracking error | **21.5 → 21.5 mrad**, total excursion **2 encoder counts** |
| Loaded tracking error | 75.5 → 69.3 mrad (**−7.7 mrad/12 h**) |
| Grasp force drift | thumb −33%, middle −39%, ring −11%, index −2% per 12 h |
| Bus integrity | **749,261 reads, 0 failures, 0 stale** |
| Tactile availability | 1 lost cycle in 17,028 (**0.01%**), 9 board dropouts auto-recovered |
| Wrapped Fz samples | 0 |

Conditions: taught grasp on a cardboard box, −0.10 rad preload, 0.20 s press,
24 cycles/min, mode 5 at 600 mA (hold current ~74 mA, so **position-limited, not
force-limited**), P=800 D=200.

**Interpretation.** The free-pose error is the wear indicator and it did not
move — the excursion is two encoder counts, i.e. at the measurement floor. The
grasp-force decline is *not* hand degradation: the loaded error fell in step,
meaning the fingers reached progressively deeper, and middle's contact centroid
migrated 1.65 mm while every other finger stayed within 0.07 mm. **The box
crushed.** Report grasp-force drift as an upper bound on hand-side drift,
attributed to the object.

Figure: `figures/fig_endurance_paper.pdf` (single ICRA column, four panels).

### Post-endurance repeatability (7 Sep, 14:48 – 15:10)

100 trials per digit, targets 0.02 rad deeper than baseline in every case.

| digit | target (rad) | run |
|---|---|---|
| index | −0.190 | `20260907-144802` |
| middle | −0.210 | `20260907-145518` |
| ring | −0.230 | `20260907-150313` |
| thumb | −0.370 | `20260907-151006` |

---

## 5. Open items

**1. The post-endurance runs are labelled `phase: baseline`.** They started
14:48–15:10; the endurance run ended ~14:19, so they are physically
post-endurance. As labelled, `campaign.py` sees eight baseline runs, no
post-endurance, and cannot produce a single before/after comparison. Fix by
setting `phase: post_endurance` in each `run.yaml` and `run_end.yaml` for the
four runs listed above.

**2. `dial_mm` is empty in every repeatability run.** The battery films the
needle rather than prompting, so the column is filled in afterwards from the
video, using the `t_read_wall` timestamp and the on-screen `TRIAL n` marker. **No
repeatability statistics exist until this is done.**

**3. Pose mismatch between time points.** Every post-endurance target is exactly
0.02 rad deeper than its baseline (the `--preload-rad` default applied on a fresh
jog). Small — 0.02 rad is ~1.1 mm at the fingertip — but it means the two spreads
were measured at slightly different configurations. Use `--target-rad <baseline
value>` at the next time point to reproduce the pose exactly.

**4. Index baseline ran at D=500**, where the joint self-oscillates; the other
three and all post-endurance runs are D=200. Either exclude index from the pooled
comparison or note it explicitly. Middle/ring/thumb are clean and are the three
that pool.

**5. Duplicate and stub runs.** `ring` has two 100-trial baselines (−0.19 and
−0.21); several n<10 aborted runs remain. `campaign.py` flags duplicates rather
than averaging them, but deleting the stubs is cleaner.

**6. Object not characterised.** The SOP's pre/post indentation measurement on
the box was not done, so the crushing is inferred from the loaded-error trend and
the centroid migration rather than measured directly. If the box still exists in
its fixture, measuring it now would convert a caveat into a number.

**7. Impact experiment not started.** `impact_test.py` and `SOP_impact.md` are
written and dry-run tested; nothing has been run on hardware. `--capture-hz` must
be set from `measure_read_rate.py` first — the default 500 is a placeholder.

---

## 6. Reproducing the analysis

```bash
PY=/home/dyna/midas/midas_env/bin/python

# acceptance check on any endurance run
$PY -m experiments.analysis.plot_rehearsal ~/midas_experiments/20260907-021852_endurance

# the publication figure
$PY -m experiments.analysis.fig_endurance_paper \
    ~/midas_experiments/20260907-021852_endurance \
    ~/midas_experiments/20260907-021852_endurance/figures/fig_endurance_paper

# full campaign report, once dial_mm is populated and phases are relabelled
$PY -m experiments.analysis.campaign ~/midas_experiments/*_repeatability_* \
    ~/midas_experiments/20260907-021852_endurance --latex
```

`campaign.py` produces the per-digit and pooled σ comparisons, the F-tests, the
95% one-sided bound on the σ ratio, LaTeX table rows, and the claim sentences.
Pooling index/middle/ring (same module) gives df = 297, which resolves a change
in σ of **12%**, against 22% for any single digit.

---

## 7. Statistics the paper must state

Verified by Monte Carlo (coverage 0.946–0.957 against a nominal 0.95):

- **Define the statistic.** `R = 3s`, single-axis, ISO 9283-flavoured. v1's
  undefined "0.051 mm" was this, and it was never explained.
- **Never claim an unqualified null.** With n = 100 per digit the protocol
  resolves a σ change of 22%; pooled across the three identical fingers, 12%. The
  claim is *"repeatability did not degrade by more than X%"*, not *"is
  unchanged"*.
- **Only spreads compare across time points.** The indicator is re-mounted, so
  the absolute mean is fixture-dependent — v1's "average 0.207 mm" is that number
  and should not be differenced.
- **Free-pose tracking error is FK-from-encoders**, not externally tracked. It
  measures servo tracking through nominal kinematics and is blind to everything
  distal to the actuator output.

# Handoff — ICRA reliability campaign

State as of **9 Sep 2026**. Branch `ICRA_test`; the impact work is uncommitted.

Covers the repeatability → endurance → repeatability arc for paper section IV-C
and the impact block for section IV-A (run 7 Sep; see §5 item 7). Still open:
the post-impact dial battery and every `dial_mm` transcription.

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

**1. Done (10 Sep): the four post-endurance runs are relabelled `phase: post_endurance`**
(`run.yaml` and `run_end.yaml`, originals kept as `*.orig`, audit entry under
`corrections`).

**2. Done (10 Sep): `dial_mm` is filled for all nine batteries** from
`~/midas_experiments/Repeatability_Data.xlsx` (sheet per digit and time point,
100 rows in trial order; the dial counts 0.0005 in, read to 0.1 count = 1.27 µm).
`trials.csv.orig` keeps the empty originals. The ring post-impact battery is
`20260907-175701` (the 17:56 run is a 2-trial abort). Results, R = 3σ:

| digit | baseline | post_endurance | post_impact |
|---|---|---|---|
| ring | **unusable: σ = 357 µm, range 3.6 mm** — indicator not engaged or wrong run | σ 6.2 µm, R 18 µm | σ 7.4 µm, R 22 µm |
| middle | σ 10.1 µm | σ 6.7 µm | — |
| thumb | σ 16.2 µm | σ 6.8 µm | — |
| index | see report | see report | — |

Ring post_impact vs post_endurance: σ ratio 1.20, F(99,99) = 1.44, p = 0.074;
95 % one-sided bound: σ grew by no more than 41 %. Not resolved at n = 100
(minimum detectable ratio 1.22). `campaign.py` now runs this pair directly
(`COMPARISONS` gained `post_impact vs post_endurance`; the ring baseline makes
`post_impact vs baseline` meaningless). **Pass the nine run directories
explicitly** — a glob sweeps in the aborted stubs and the duplicate-run guard
then drops the whole time point.

**2b. Ring baseline battery (`20260907-001922`) needs a decision.** σ = 357 µm
is 50× every other battery; either the indicator was not engaged or the wrong
run was transcribed (`20260907-001114` is the other 100-trial ring baseline).
Until resolved, the ring's endurance comparison is not reportable; the middle
and thumb carry it.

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

**7. Impact block done (7 Sep 2026), post-impact dial battery pending.**
Ring finger, 60° release (manifests corrected from the 45° typed on the command
line; originals kept as `*.orig`): 373 mJ, 2.80 m/s, 95 g effective mass. Two
runs, `20260907-173702_impact` (30) and `20260907-175210_impact` (8), merged
into `20260907-173702_impact_pooled`: **30 usable of 38** after `exclusions.yaml`
(notes 0/1 = miss, peak < 5° = glancing, then the first 30 usable kept because the
block was planned as N = 30; the 31st usable strike is set aside, not deleted). PIP deflected 6.3 ± 0.6° (max 7.5° of
12.1° free travel) and returned in ~80 ms; peak current 262 mA mean / 318 max,
never at the 600 mA clip; no hardware errors. Settled hold pose over the block:
MCP +0.04 ± 0.07°, PIP +0.27 ± 0.21°, ABD +0.29 ± 0.45°. Condition: P = 800,
D = 500 (the impact runner does not lower D as the other runners do), mode 5,
600 mA. Figure: `python -m experiments.analysis.fig_impact_paper <pooled dir>`,
panel (d) is a placeholder until the dial readings exist. Still to do:
`repeatability --phase post_impact --digit ring --target-rad -0.230` and
`--digit middle --target-rad -0.210`, then transcribe the needle from video.
The original planning note follows. The striker is the
285 g / 533 mm rigid stick swung about the hole at one end (`--striker rod`, the
default, modelled as a uniform rod): 45° gives **218 mJ at 2.14 m/s with a 95 g
effective mass**, 2.5× the original 100 g bob's energy. Two things the SOP now
insists on: calibrate the stick (weigh after capping, measure the hole offset,
balance it, time 20 swings against the predicted 1.196 s period), and mount the
hand **palm-up, nose-down ≈ 32°** — in the hold pose the pad normal is 58° off
the palm normal, so an upright hand is not struck squarely. `--capture-hz` must
be set from `measure_read_rate.py` first — the default 500 is a placeholder.
The struck finger is the **ring** (`--digit ring`, now the default); post-impact
battery: ring plus middle as the unstruck control, at the post_endurance targets
(−0.230 / −0.210). The hold pose is the operator's:
`--teach` (torque off on the struck finger, pose by hand, ENTER) or `--hold-rad`;
the runner prints and stores free travel, pad-facing tilt and lever arms for
that pose, and `campaign.py` uses them. Tactile is off by default — the encoder
deflection and current spike are the evidence; `--tactile` would add raw frames
(`tac_*` columns and the npz).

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

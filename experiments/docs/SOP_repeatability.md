# SOP — Repeatability and backlash battery

Run at three time points: `baseline`, `post_endurance`, `post_impact`. The
**protocol** is identical every time — changing it invalidates the comparison —
but the **digit set narrows** at the last one.

| time point | digits | why |
|---|---|---|
| `baseline` | index, middle, ring, thumb | the single pre-test reference for everything |
| `post_endurance` | index, middle, ring, thumb | pooled endurance claim; also serves as the pre-impact reference |
| `post_impact` | index **+ one unstruck finger** | only the index is struck; the second finger is a control |

There is **one baseline only**. `post_endurance` doubles as the pre-impact
reference, so no second pre-test is needed: `baseline → post_endurance` gives the
endurance claim and `post_endurance → post_impact` gives the impact claim.

**Why a control finger at post_impact.** Comparing the index against itself
across two sessions is confounded by anything that changed between them —
temperature, operator, indicator re-mount. A finger measured in the *same*
session that was never struck absorbs all of that: if the index moves and the
control does not, the impact did it. Index alone is still defensible, because the
primary impact evidence is the cumulative-residual trend from the capture data
rather than the dial, but the control costs 20 minutes and removes the argument.

`campaign.py` pools comparisons over the digits present in **both** phases, so a
narrowed post-impact set is handled correctly rather than being compared against
a differently-composed pool. With index only it says so and points at the
per-digit comparison instead.

Operator time: about **1.5–2 h** per time point — essentially all of it hands-on
dial reading, ~25 min per digit for four digits. The integrity check takes
seconds. Budget for it: this is the campaign's main manual cost, ~5 h in total.

---

## 0. One-time setup, before `baseline`

**Baseplate.** 6 mm ground aluminium or 10 mm steel, **bolted** (not clamped) to
the bench. The hand's wrist adapter bolts through the same holes every time.
Scribe and photograph the positions. The plate carries dowel-pin bushings for
(a) the dial-indicator holder and (b) the endurance object post. **Never remove
the baseplate for the duration of the campaign.**

**Indicator.** A **lever-type test indicator, 0.002 mm graduation, measuring
force ≤ 0.3 N**. Not a plunger indicator: a typical plunger applies 0.6–1.5 N,
which at the ~25 mm moment arm is up to 0.0375 N·m — **nearly twice this hand's
0.02 N·m breakaway torque**. The instrument would backdrive the thing it is
measuring. At 0.3 N the applied torque is 0.0075 N·m, safely below breakaway.

**Target surface.** Bond a **10 × 10 × 1.5 mm flat aluminium tab to the dorsal
face of the distal phalanx**. Do *not* ride the indicator on the Paxini
elastomer: it deflects and creeps under load, and that creep would be read as
mechanical degradation. Install the tab once, before baseline, and leave it on.

**Calibration.** The hand must be homed **once**, before baseline, and then left
alone. If `~/.midas_hand/config.yaml` already exists and the hand has not been
rebuilt since, **it is already done — do not run `--home` again.** Just pin it:

```bash
sha256sum ~/.midas_hand/config.yaml | tee ~/.midas_hand/config.baseline.sha256
cp ~/.midas_hand/config.yaml ~/.midas_hand/config.baseline.yaml
chmod 444 ~/.midas_hand/config.baseline.yaml
```

Only if there is no saved calibration, or the hand has been reassembled:

```bash
python -m midas_hand_api --home        # then pin, as above
```

**Never re-home during the campaign.** Homing redefines the software zero, so
every commanded pose moves in absolute terms and the before/after comparison is
confounded. It also drives 13 joints into their hard stops, adding wear to an
experiment whose purpose is to measure wear.

---

## 1. Integrity check

Three lines, at **every** time point. The hash is the load-bearing part: it is
what lets you prove nobody re-homed between baseline and post-endurance, which
is the assumption the whole before/after comparison rests on.

```bash
python examples/smoke_test.py
sha256sum ~/.midas_hand/config.yaml | tee -a ~/midas_experiments/calibration_log.txt
date >> ~/midas_experiments/calibration_log.txt
```

`smoke_test.py` already covers ping, `verify_models()` and hardware error
status. If the hash is identical across all three time points, the comparison is
valid; if it changed, the hand was re-homed and the campaign restarts.

## 2. Thermal conditioning

Actuator friction, controller behaviour and encoder offset all move with
temperature, so a cold baseline compared against a hot post-endurance check is
confounded before the first reading is taken.

Aim to take every battery from a **similar** thermal state. From cold, cycle the
hand for ~10 minutes first; after the endurance run, allow **30–45 minutes** of
passive cooling from ~49 °C. Record the temperatures either way and report them
in the caption — matching the two conditions matters far more than hitting any
particular number, and temperature resolution is only 1 °C.

> **Dry homing is not part of this battery.** Re-deriving the hard stops sounds
> like a wear metric, but its repeat spread is ~0.5 deg (about 7 encoder
> counts), larger than any wear plausible over 31k cycles. It detects a stop by
> a current threshold, so any incidental contact between fingers reads as a
> stop: in practice that produced two spurious multi-degree "drifts" in two
> consecutive runs. And it costs 39 hard-stop impacts per time point in an
> experiment whose subject is wear. A slipped horn or a worn stop appears as a
> step in open-pose tracking error in `cycles.csv` — continuously, at encoder
> resolution, for free.

## 3. Dial battery — all four digits

```bash
# baseline and post_endurance: all four
for d in index middle ring thumb; do
    python -m experiments.repeatability --phase baseline --digit $d
done

# post_impact: the struck digit plus one unstruck control
for d in index middle; do
    python -m experiments.repeatability --phase post_impact --digit $d
done
```

100 unidirectional trials per digit. Two blocks only — a 3-point scale check,
then the trials. Backlash and the indicator-force check are **not** run: they
measure a different claim (linkage play) and a non-issue in position mode
respectively, and the trials are better spent on the one number the paper needs.

**Why all four, and why 100.** Index, middle and ring are the same module, so
their spreads estimate one quantity and can be pooled to df = 297. That is the
whole point of measuring them:

| design | detectable σ change | 95% upper bound |
|---|---|---|
| 50 trials, 1 digit | +33 % | 1.27 |
| 100 trials, 1 digit | +22 % | 1.18 |
| **100 × 3 identical fingers, pooled** | **+12 %** | **1.10** |

`campaign.py` does the pooling and prints the per-finger spreads beside it so a
reader can see they are consistent. The **thumb is a different mechanism and is
never pooled in** — report it on its own at n = 100.

**Control mode: pure position (Dynamixel mode 3), not the hand's usual mode 5.**
Under current-based position control the 600 mA goal current can leave the servo
short of target by a variable amount, and that variance would be reported as
mechanical repeatability when it is really the current limiter. Mode 3 gives the
position loop full torque, so settling is governed by the mechanism. The runner
sets this and prints it in the banner.

Endurance and impact deliberately stay in mode 5, where the current limit is the
whole point: a force-limited grasp and a joint that yields under impact are the
results those experiments exist to produce.

Motion profile is fixed at `profile_velocity_rad_s=1.5,
profile_acceleration_rad_s2=20.0`, and the settle gate is 0.01 rad plus
0.05 rad/s plus a 0.60 s dwell.

**A. Scale check (3 points, ~1 min).** Sweeps ±0.15 rad and regresses dial
reading against encoder angle. Keep this block: its **R² is what catches a
sticking indicator**, which would otherwise report an artificially small spread
as excellent repeatability and sail straight into the paper. **Expect R² >
0.999**; anything lower means the fixture or the indicator is not sound — stop
and fix it before spending an hour on trials.

**B. Unidirectional repeatability (100 trials, ~20 min).** Every trial stages
through an overshoot pose on the **flexion** side, so backlash is not folded into
the spread. Read the dial when prompted; `s` skips a bad trial, `q` aborts.

> **Indicator choice is less critical than it looks in position mode.** A
> constant measuring force produces a constant *offset*, and since only the
> spread is reported, it cancels. A plunger indicator is acceptable; a lever type
> is still preferable for access. The ≤ 0.3 N requirement applies to the
> torque-off backdrive measurement, not to this one.

## 4. What is and is not comparable across time points

| Quantity | Comparable? |
|---|---|
| Raw mean dial reading | **No.** Fixture-dependent. v1's "average 0.207 mm" is this. Report it as session-local or not at all. |
| `s` (standard deviation) | **Yes**, after dividing by the in-situ `k`. |
| `Δx̄ = x̄(target) − x̄(reference)` | **Yes**, after `/k`. Zero cancels within a session. |
| Backlash `B` | **Yes.** A difference of two means inside one session, so the fixture zero cancels exactly. |

---

## 5. Reporting

Define the statistic explicitly — v1 never did:

> **R ≡ 3s**, where `s` is the sample standard deviation of `n = 50`
> unidirectional repetitions of a single commanded pose, measured as
> displacement along one fixed axis with a dial test indicator contacting a
> rigid tab on the distal phalanx.

Anchor it to ISO 9283, which defines `RP = l̄ + 3S_l`; reduced to one axis that
is ≈ `2.61 s`, so **`R = 3s` is the more conservative choice** (15 % larger).
This also retro-explains v1's undefined 0.051 mm: with `s = 0.016 mm`,
`3s = 0.048 mm`.

**State the sensitivity, and never claim an unqualified null.** With n = 50 per
condition a two-sided F-test resolves a change in σ of **≥ 33 %**, and 80 %
power only against a **≥ 50 %** increase. Write the bound:

> Repeatability (3σ) was X before and Y after 30,857 cycles. With 50 trials per
> condition this protocol resolves changes in σ of 33 % or more, and the 95 %
> one-sided upper bound on the post/pre σ ratio is 1.27. **We therefore claim
> repeatability did not degrade by more than ≈ 27 %, not that it is unchanged.**

Lead with **backlash** where you can: it is a within-session difference of means,
resolvable to about ±0.015 mm, roughly three times more sensitive than the SD
comparison, and backlash growth is the physically expected wear mode of a
printed linkage hand.

**State the one-axis limitation:**

> The indicator measures displacement along a single fixed axis, so it reports
> the projection of the three-dimensional fingertip deviation onto that axis and
> is blind to abduction and to out-of-plane rotation of the distal phalanx. The
> reported `R = 3s` is a **lower bound** on full 3-D pose repeatability.

# SOP — Health-check battery

Run **unchanged** at three time points: `baseline`, `post_endurance`, `post_impact`.
Using one battery at three times is what makes the endurance and impact results
comparable; changing anything between time points invalidates the comparison.

Operator time: about **2 h** per time point, of which ~55 min is hands-on dial work.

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

**Calibration.** Home the hand **once**:

```bash
python -m midas_hand_api --home
sha256sum ~/.midas_hand/config.yaml   # record this
```

Archive the file read-only. **Never re-home during the campaign** — homing
redefines the software zero, so every commanded pose moves in absolute terms and
the before/after comparison is confounded. It also drives 13 joints into their
hard stops, adding wear to an experiment whose purpose is to measure wear.

---

## 1. Thermal conditioning (mandatory)

Actuator friction, controller behaviour and encoder offset all move with
temperature. A cold baseline compared against a hot post-endurance check is
confounded before the first reading.

> **Every health check begins with all 13 motors at 32 ± 2 °C.**

- From cold: a 10-minute no-object cycling warm-up.
- From hot (after the endurance run): **30–45 min of passive cooling**.

Temperature resolution is 1 °C, so ±2 °C is the tightest defensible band.
`health_check.py` refuses to proceed outside it unless you pass
`--skip-thermal-gate`, in which case report the temperatures in the paper.

---

## 2. Integrity and hard-stop drift

```bash
python -m experiments.health_check --phase baseline --operator <initials>
```

> **The dry-homing battery is off by default and should stay off.** Its repeat
> spread is about 0.5 deg (~7 encoder counts), larger than any wear plausible
> over 31k cycles, so it cannot resolve what it exists to measure. It detects a
> hard stop by a current threshold, so any incidental contact between fingers
> reads as a stop -- in practice this produced two spurious multi-degree "drifts"
> in two consecutive runs. And it costs 39 deliberate hard-stop impacts per time
> point, 117 across the campaign, in an experiment whose subject is wear. A
> slipped horn or a worn stop shows up as a step in open-pose tracking error in
> `cycles.csv`: continuously, at encoder resolution, at no cost.

This records ping/model/hardware-error/torque state, bus voltage and
temperature, checks the calibration SHA-256, gates on temperature, then runs the
**dry-homing battery**: each hard stop is re-found and compared against the
pinned offset *without* applying or saving it.

The drift `Δᵢ` is the one metric in this battery that sees wear **distal to the
encoder** — hard-stop wear, horn slip on the spline, creep of the printed stop.
Expect a noise floor of a few encoder counts (0.09°–0.29°); the 3 repeats
measure that floor rather than assuming it.

Notes:
- Motor 9 (middle MCP abduct) requires motor 8 at −90° first; the homing module
  handles this.
- Motor 3 (thumb CMC roll) has `cad_offset = 0.0`. **Verify it has a real hard
  stop** before including it, or the routine will run its full timeout.
- The battery applies **39 controlled hard-stop contacts per time point**.
  Disclose this in the paper; it is applied identically at all three points.
- Fixture the hand in the **same orientation** every time: mode switching briefly
  disables torque, so gravity must not move the joints during the transition.

---

## 3. Dial battery — index, then thumb

```bash
python -m experiments.repeatability --phase baseline --digit index
python -m experiments.repeatability --phase baseline --digit thumb
```

Index stands in for index/middle/ring, which are identical modules; the thumb is
the distinct one. Each digit runs three blocks.

**A. Scale calibration (7 points, ~5 min).** Sweeps ±0.15 rad about the target
and regresses dial reading against encoder angle. The slope `k` [mm/rad] is this
session's sensitivity. **Expect R² > 0.999**; anything lower means the fixture is
not solid — stop and fix it. This block is what makes spreads comparable across
re-fixturing.

**B. Unidirectional repeatability (50 trials, ~9 min).** Every trial stages
through an overshoot pose on the **flexion** side, so backlash is not folded
into the spread. Read the dial when prompted; enter `s` to skip a bad trial and
`q` to stop.

**C. Backlash (20 + 20 trials, ~7 min).** Alternates approach direction.
`B = mean(from flexion) − mean(from extension)`.

**D. Indicator-force check (10 repeats, 2 min — do this manually once per
session).** With the hand settled at the target, retract and re-engage the
indicator 10 times, recording the settled encoder position each time. If the
mean shift exceeds **2 encoder counts (0.0031 rad)** the indicator is too stiff:
switch to a lighter one and repeat the battery. **Report this number** — it is
the first question a careful reviewer will ask about a 0.02 N·m hand measured
with a mechanical indicator.

---

## 4. What is and is not comparable across time points

| Quantity | Comparable? |
|---|---|
| Raw mean dial reading | **No.** Fixture-dependent. v1's "average 0.207 mm" is this. Report it as session-local or not at all. |
| `s` (standard deviation) | **Yes**, after dividing by the in-situ `k`. |
| `Δx̄ = x̄(target) − x̄(reference)` | **Yes**, after `/k`. Zero cancels within a session. |
| Backlash `B` | **Yes.** A difference of two means inside one session, so the fixture zero cancels exactly. |
| Hard-stop drift `Δᵢ` | **Yes.** Referenced to the pinned calibration. |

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

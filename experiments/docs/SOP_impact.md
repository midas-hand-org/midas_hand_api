# SOP — Pendulum impact test (paper section IV-A)

Substantiates the claim arXiv v1 asserts without data: that backdrivable joints
**yield** under sudden loads rather than resisting them.

Two results are required:

- **Yield.** During the strike the joint deflects while actuator current sits at
  the goal-current limit — torque-limited, not rigidly resisting.
- **No damage.** The residual offset does not accumulate over 30 strikes, and
  the `post_impact` health check shows no degradation beyond its resolvable bound.

**The quantitative bridge from Table III:** 0.02 N·m of breakaway torque is only
**0.38 N at the 53 mm fingertip moment arm**, while a 0.086 J strike delivers of
order 1 N·m — roughly **70×** more. At any plausible collision energy this joint
*cannot* resist; it necessarily gives way. Table III and the impact result
together make a claim neither makes alone.

---

## 1. Rig (buildable in under an hour)

| Part | Spec |
|---|---|
| Pivot bar | 20 mm steel bar or 40 mm extrusion, clamped across two heavy stands or bolted to the bench, braced against tipping |
| Suspension | **Bifilar** — two parallel Kevlar/Dyneema lines 40–60 mm apart. Keeps the swing planar and the striker orientation fixed. Not a single line. |
| Bob | Ø25 mm brass or steel, **m = 0.100 kg** (weigh it, ±0.5 g) |
| Striker face | Ø20 mm **POM/Delrin hemisphere**. Rigid enough to represent a hard object, large enough radius not to cut the elastomer. |
| Length | **L = 0.300 m**, pivot axis to bob centre of mass. Measure it: ±2 mm is ±0.7 % in E. |
| Angle gate | Printed protractor arc on the pivot bar, hard pins at 20° and 45° |
| Release | Magnet on a stick, withdrawn **radially** so the bob leaves with zero tangential velocity |

---

## 2. Energy

**Working point: m = 0.100 kg, L = 0.300 m, θ = 45° → E = 86 mJ, v = 1.31 m/s,
p = 0.131 N·s.**

| θ | E | v |
|---|---|---|
| 20° | 18 mJ | 0.60 m/s |
| 30° | 39 mJ | 0.89 m/s |
| **45°** | **86 mJ** | **1.31 m/s** |
| 60° | 147 mJ | 1.72 m/s |

Why 86 mJ is representative — give the reader all four equivalences:

| Scenario | Equivalent |
|---|---|
| 0.5 kg hand assembly striking a fixed obstacle | **0.59 m/s** — inside the 0.25–1.0 m/s of shared workspaces |
| 0.3 kg distal hand mass | 0.76 m/s |
| A 250 g tool dropped on the fingertip | from **35 mm** |
| A 100 g object dropped on the fingertip | from 88 mm |

Estimated peak contact force is **21–34 N** (half-sine, 10 ms, e = 0–0.6), well
under the ISO/TS 15066 transient limit of 140 N for the hand region — a good
citable framing for "defensible but non-destructive". Note 27 N also brushes the
Paxini 25 N per-point range, so expect saturation on loaded taxels.

**Choose 45°, not a smaller angle with a heavier bob.** Energy sensitivity to
release angle is `dE/E = [sinθ/(1−cosθ)]·dθ`: ±0.5° gives **±2.1 %** at 45° but
±4.9 % at 20°. Pick the angle for repeatability, then the mass for magnitude.

**Escalation:** 3 warm-up strikes at 20° (18 mJ), inspect, then the N = 30 block
at 45°.

---

## 3. Alignment and hold pose

**Target: the palmar (sensing) face of the index distal phalanx**, marked with a
5 mm dot. Palmar rather than dorsal because that is the surface that meets the
world in a grasp, and because a palmar strike drives the finger into
**extension** — the direction the servo is holding against, which is the yield
the claim is about.

**Hold pose: ~30° MCP and ~30° PIP flexion, torque enabled, mode 5, 600 mA.**
**Never strike at full extension**: at the hard stop the joint cannot yield and
you would be characterising the stop. Verify ≥ 0.4 rad of free travel in the
yield direction before starting.

Alignment steps:
1. Hang a plumb line from the pivot; mark the bottom-of-swing point.
2. Position the baseplate so the fingertip dot sits there, pad normal parallel to
   the swing direction.
3. Set pivot height so the bob's CoM is at the dot's height at the bottom.
4. Verify the swing plane contains the finger's flexion plane (±3°).

Tolerance is forgiving in velocity (contacting 5° early loses 0.7 % of v) but
**tight in contact point**: ±3 mm on a 53 mm arm is ±6 % in torque. Verify the
contact point on video for every strike and report the measured scatter.

**Mount rigidity — verify, don't assume.** Put an ArUco marker on the palm and
one on the bench in the 240 fps frame and measure the palm's peak displacement;
report it as a fraction of the fingertip deflection. Then repeat 3 warm-up
strikes against a steel bolt of similar length in the same mount to separate
mount compliance from finger compliance.

---

## 4. Running it

Size the capture rate first:

```bash
python -m experiments.bench.measure_read_rate --samples 2000
# then, if Return Delay Time is still at its 250-count default (500 us):
python -m experiments.bench.measure_read_rate --set-return-delay-us 0 --samples 2000
```

Set `--capture-hz` to about `1/p99_period`, not `1/mean`. Then:

```bash
python -m experiments.impact_test --dry-run --strikes 5        # rehearse
python -m experiments.impact_test --strikes 30 \
    --mass-kg 0.100 --length-m 0.300 --angle-deg 45 \
    --capture-hz <measured> --operator <initials>
```

The runner arms a ring buffer, triggers on a velocity excursion (velocity, not
absolute current: during a torqued hold the velocity baseline is ~0 while
current is pose-dependent), then dumps ±2 s to `impact_events/strike_NNNN.npz`
with a readable `.yaml` sidecar. It prompts for a note after each strike.

**If present-current saturates at 600 mA** — which it will — either raise the
limit toward 910 with `--current-limit-ma` for the impact trials, or state the
saturation explicitly. Record the gains and current limit: they *are* the
experimental condition.

---

## 5. Safety and strike hygiene

- Eye protection for everyone in the room. **Nobody's hand in the swing plane**:
  the bob carries 0.131 N·s.
- **Every strike must be a single contact.** The rebounding bob will swing back
  and hit again, and that is the number-one repeatability killer. The operator
  catches the bob on the return swing. Verify single contact on video for
  **every** strike; reject and repeat doubles, and **log the rejection count** —
  it belongs in the paper.
- Check the pivot clamp every 10 strikes.
- Macro photo of the pad every 10 strikes.
- **Stop rule:** any visible crack, delamination, permanent set, or any hardware
  error bit → stop, photograph, report.

---

## 6. Tactile honesty statement (mandatory)

The Paxini stream ceiling is 83.3 Hz (12 ms) and the default reader applies a
3-frame rolling median, so a 5–10 ms contact transient is **aliased, not
measured**. Write:

> The tactile sensor's 83.3 Hz frame rate cannot resolve the impact transient;
> tactile data are used only to confirm contact and to check sensor baseline
> integrity before and after each strike. Impact energy is determined
> geometrically from the pendulum and cross-checked against high-speed video.

Set `median_window=1` for this run so at least the raw frames exist.

**Video energy cross-check:** for 10 of the 30 strikes, measure the bob's
inter-frame displacement in the two frames before contact at 240 fps and compute
v directly. Report `v_video / v_geometric`; 2–5 % agreement is a strong, free
validation.

---

## 7. What N = 30 buys, and how to phrase a null

Fit a linear trend to cumulative residual vs strike index. `SE(slope) = σ_r/47.4`
for n = 30, so the detectable total drift is `1.27 σ_r`:

| Per-strike residual noise σ_r | Detectable 30-strike drift |
|---|---|
| 0.0005 rad | 0.034 mm at the fingertip |
| 0.001 rad | 0.067 mm |
| 0.002 rad | 0.134 mm |

**σ_r is measured for you:** `campaign.py` derives it from the scatter of the
per-strike residuals themselves, so no separate sham block is needed. Then the
claim is bounded rather than bare:

> Cumulative joint offset over 30 impacts at 0.086 J was −0.0004 ± 0.0013 rad
> (fitted slope × N, 95 % CI), i.e. below 0.07 mm at the fingertip; the
> experiment resolves a cumulative drift of 0.067 mm.

Do **not** re-home between strikes — the residual is only meaningful against a
fixed software zero.

---

## 8. Afterwards

```bash
python examples/smoke_test.py
sha256sum ~/.midas_hand/config.yaml   # must still match the baseline hash
python -m experiments.repeatability --phase post_impact --digit index
python -m experiments.repeatability --phase post_impact --digit thumb
```

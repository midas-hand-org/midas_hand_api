# Cyclic grasping endurance and fingertip repeatability

## Experimental setup

We evaluated a single MIDAS hand using a baseline fingertip repeatability
measurement, a 12 h grasp–release endurance run, and a post-endurance
repeatability measurement. The hand repeatedly grasped a closed cardboard
box across a corner using fixed joint targets. The taught grasp was augmented
by 0.10 rad of flexion at each digit's two flexion actuators. The nominal
cycle period was 2.5 s, including a 0.20 s hold after settling. Endurance used
current-based position control with $P=800$, $D=200$, a 600 mA goal-current
limit per actuator, and configured motion-profile velocity and acceleration
of 5 rad/s and 60 rad/s². The protocol exercised repeated loaded contact
and release. The settled-hold windows totalled 56.8 min;
additional contact during approach and settling was not separately timed.

Five joint position and current samples were collected at each settled
loaded and open pose. Per-digit tracking error was computed as the RMS
command–measurement difference across the digit's actuators (four for the
thumb, three for each other digit); Fig. 1c shows five-minute medians of
these per-cycle errors. The open command was zero. Individual position,
velocity, and current samples were also saved every 100 cycles. These samples
were acquired after settling, so the configured profile speed is not a
measurement of contact velocity and this protocol does not quantify impact
transients. Temperatures, hardware-error flags, and communication counters
were recorded each cycle.

For repeatability, each digit approached its target from the open configuration
100 times under position control, at a nominal 3 s interval. Single-axis
dial-indicator readings were transcribed from video in 1.27 µm increments.
We report repeatability as $3\sigma$, three times the sample standard
deviation of the 100 fingertip positions, following the pose-repeatability
convention of ISO 9283. It is the width of the band that contains about 99.7%
of arrivals at the commanded pose, so a smaller value means the fingertip
returns more consistently to the same place; it says nothing about accuracy,
i.e. how far that place is from the commanded one. Within-session drift was retained; one operator-confirmed decimal
transcription error in the ring baseline was corrected in the derived data.
Saved joint calibration offsets were unchanged. The post-test battery began
approximately 30 min after endurance; maximum actuator temperatures during
the baseline and post-test measurements were 37–39 °C and 39–40 °C.
Post-test targets were 0.02 rad more flexed for every digit. The index baseline
preceded the change from nominal $D=500$ to $D=200$, with no baseline gain
readback available. These differences are retained when interpreting the
observed spreads.

For each digit and cycle, tactile response $S$ was the sum of positive
taxel normal-channel differences between the loaded reading and the subsequent
open reading. We treated $S$ as a relative response because the absolute force
scale was unverified. Local consistency was quantified in non-overlapping
five-minute windows as $V=100s_S/\bar{S}$, using the sample standard deviation
and mean of all valid cycle responses. Each window contained 117–120 valid
readings. Figure 1d shows the original estimates and a centered 25-min moving
mean for display, using available windows at the endpoints. All reported
values use the unsmoothed estimates. No amplitude outliers were rejected and
no trend was subtracted. Missing tactile measurements were counted as
unavailable and omitted only from tactile-value statistics.

## Results

MIDAS completed **17,028 cycles over 12 h**, averaging
23.6 cycles/min, without operator intervention, recorded
hardware-error flags, or thermal pauses. The hottest actuator reached
48 °C and plateaued after approximately one hour
(Fig. 1a). All 749,261 motor-bus read transactions completed
without exhausted-retry failures or stale returns, despite 16 lower-level
communication errors. Nine tactile interruptions recovered automatically;
complete derived measurements from all four digits were available in
17,019/17,028 cycles
(99.947%). This is cycle-level measurement availability.

Per-digit open-pose RMS tracking error remained below **0.83° in every cycle**
(Fig. 1c). First-to-last-hour median open errors ranged from 0.32–0.67°
initially to 0.24–0.71° at the end. Loaded errors were larger: first-hour
per-digit medians ranged from 1.74–3.19°, compared with 1.25–3.00° in the
last hour. In the final hour, the index, middle, and ring flexion joints
remained 2.8–4.0° short of the grasp command. Across the 171 cycles with
individual samples saved, per-digit median flexion-motor current magnitudes
were 45.5–130.5 mA while loaded and 12.6–16.5 mA while open, using the
average over each digit's two flexion motors.
Together with the tactile responses, these observations support repeated
resistive contact. The largest recorded hold-phase current sample was
183 mA; neither this measurement nor the
profile setting establishes a collision peak or absolute contact force.

Post-endurance repeatability ($3\sigma$) was **12.3, 20.1, 18.5, 20.3 µm** for the index, middle,
ring, and thumb, respectively, compared with 20.1, 30.3, 19.4, 25.6 µm before endurance
(Fig. 1b). All post-test spreads were below 21 µm with drift retained.
The thumb and middle baselines exhibited first-to-last 20-trial mean changes
of 41.1 and 25.0 µm in magnitude, compared with 1.0 and 5.8 µm afterward.
This nonstationarity contributes to the baseline spreads. Together with
the target and gain differences, it prevents attributing the smaller
post-test spreads to a mechanical improvement. The measurements document
retained single-axis precision at the tested post-endurance configurations.

Tactile response magnitude evolved: first-to-last-hour median decreases
ranged from 1.5% to 39.3% across digits. Loaded tracking residuals and motor
current also decreased. This behavior is consistent with changing resistance
or contact geometry during repeated grasping of a compliant object; the
measurements do not isolate box deformation from sensor or mechanical changes.
Nevertheless, every digit produced a positive response in every complete
cycle. Median five-minute relative SD values in the final hour were
**6.1, 3.7, 3.6, 8.1%** for the thumb, index, middle, and ring, compared with
33.1, 23.1, 6.5, 5.7% in the first hour (Fig. 1d). Early thumb variation included
intermittent high responses accompanied by more active taxels; these cycles
remain in the analysis. This metric describes local consistency of the
grasp response, rather than intrinsic sensor noise or unchanged calibration.
The sustained cycling, retained post-test precision, and continued tactile
responsiveness support operational reliability for extended robot-data
collection at the tested load and duty cycle.

## Figure caption

**Fig. 1.** MIDAS reliability during 17,028 grasp–release cycles over
12 h. **(a)** Hottest actuator and temperature range across all 13 actuators;
ticks mark nine tactile frame drops, each re-established automatically. **(b)** Single-axis
fingertip repeatability, expressed as $3\sigma$ of 100 dial-indicator readings
per digit and condition (three standard deviations of the fingertip position;
a smaller bar means the fingertip returned more consistently to the same
place), with all within-session drift retained. The index baseline (*) preceded the
gain change; all post-test targets were 0.02 rad more flexed. **(c)** Per-digit
RMS joint tracking error at the loaded (solid, filled markers) and open
(dotted, hollow markers) poses, shown as five-minute medians. Loaded residuals
reflect contact-constrained equilibrium. **(d)** Local tactile relative SD,
$100s_S/\bar{S}$, within five-minute windows: faint points are the original
estimates and lines their centered 25-min moving mean, using available windows
at the endpoints. All numerical results use the unsmoothed estimates; no
amplitude outliers are rejected. Complete derived tactile measurements were
available in 99.947% of cycles.

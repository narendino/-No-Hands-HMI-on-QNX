# Touchless In-Cabin Gesture Control on QNX
### A thermal-sensor HMI built on a parallel-FFT QNX foundation — submitted to the QNX Global Hackathon

## 1. What this is

A touchless gesture control system for automotive in-cabin HMI (think: skip a song, adjust climate,
zoom a nav map — without touching a screen), running entirely on **QNX Neutrino RTOS (SDP 8.0,
aarch64) on a Raspberry Pi 4**, using only an **AMG8833 8x8 thermal sensor** (no camera, no mmWave,
no privacy concerns). It started life as a parallel-FFT hackathon project; this submission extends
that same codebase — its real FFT kernel, its real QNX native-IPC pattern — into a working embedded
perception pipeline, and is honest, with real numbers, about where machine learning did and did not
help.

**Live demo**: a car-dashboard-style UI (Music / Nav / Climate / Phone) driven in real time by hand
swipes in front of the sensor — swipe left/right to switch apps, swipe up/down to adjust
volume/fan/zoom/contact — plus a live thermal heatmap viewer alongside it so judges can see the raw
8x8 sensor feed driving the UI.

## 2. Why this problem

In-cabin touch controls are a known distraction risk; camera-based gesture systems raise privacy
concerns and need real compute. A thermal array sensor is cheap (~$10-20), tiny, has no imaging
privacy issue (8x8 pixels of temperature, not a picture of anyone), and is a legitimately
under-explored input modality for automotive HMI. The question we set out to honestly answer:
**is a trained ML classifier worth it here, or does a simple deterministic rule do just as well?**
We did not assume the answer — we measured it, repeatedly, as the data grew.

## 3. System architecture

```
                    ┌─────────────────────────────┐
  AMG8833 (I2C) ──▶ │   sensor_svc (QNX process)   │   owns /dev/i2c1 exclusively
                    │   background sampler thread   │   samples at 10 Hz
                    └───────────────┬───────────────┘
                                    │ QNX native IPC (name_attach/MsgSend/MsgReceive/MsgReply —
                                    │ the same pattern this project's own fft_server/fft_client use)
                    ┌───────────────▼───────────────┐
                    │  gesture_engine (QNX process)  │   no hardware access
                    │  bg-subtract → filter → window  │
                    │  → rule classify → hysteresis   │
                    └───────────────┬───────────────┘
                                    │ stdout trigger events
                    ┌───────────────▼───────────────┐
                    │   dashboard_server.py (SSE)    │   bridges gesture events to the browser
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │  dashboard.html (live UI)       │   Music/Nav/Climate/Phone, swipe-driven
                    └─────────────────────────────────┘
```

A second, monolithic binary (`gesture_live`) implements the same pipeline in a single process and is
what most of the ML/rule evaluation below was measured on; the `sensor_svc` + `gesture_engine` split
is a separate, additional architecture demonstrating real QNX inter-process design (sensor ownership
isolated from decision logic, exactly the kind of separation a production automotive system would
want) — built deliberately as a second, independent implementation so it couldn't regress the
already-validated monolithic path.

## 4. The honest ML-vs-rule story (the actual engineering content)

The project's own task brief said: *"do not ML-wash — if the rule baseline is as good, say so."*
We took that seriously. Over 8 independent recording sessions (72 files, 1261 labeled 1.6s windows),
we repeatedly re-ran the same leave-one-session-out (LOFO) evaluation as data grew:

| sessions | rule baseline (fixed, zero training) | ML (LOFO, honest cross-session) |
|---|---|---|
| 2 | 63-67% | 47.2% |
| 4 | 63.8% | 61.6% (rough tie) |
| 5 | 64.8% | **71.9%** (first real win) |
| 6 | 65.5% | 76.1% |
| 7 | 65.8% | 81.0% |
| 8 | 66.1% | **84.4%** |

With enough independent sessions, the ML model clearly and increasingly beat a zero-training rule
baseline on honest, cross-session, never-trained-on-this-file evaluation — a genuine, earned
positive result, built up through multiple earlier negative/tied findings that we reported rather
than hid (single-session file-identity shortcut learning at 100% "accuracy" that was pure
memorization; a near-tie at 4 sessions; a stalled weak class that needed real investigation, not
just more data).

**Then we deployed it live, and found a second, different problem**: the offline/LOFO numbers above
are measured on clean, cued, isolated 1.6s windows. In continuous live operation, the same model
fired overwhelmingly on `swipe_up` (11/17 triggers in one test) regardless of what gesture was
actually performed. We ruled out the obvious suspects (causal vs. batch filtering — tested directly,
identical predictions) and diagnosed the real cause with raw sensor-trajectory analysis: **the model
was trained only on isolated swipes with full rest before and after, and it cannot tell a real swipe
from a hand drifting/retracting between swipes** — a gap between the offline evaluation protocol and
real continuous use, not a flaw in the model's accuracy on the task it was actually trained for.

**The honest, final call we shipped on**: live, continuous, real-cabin use is exactly where the
fixed rule-based classifier (simple centroid displacement, zero training, zero overfitting risk by
construction) is the reliable choice today, and that is what the demo runs (`--trigger rule`). The
ML pipeline is fully built, fully evaluated, and the LOFO numbers above are real and worth reporting
— but we are not going to claim it works live when our own testing shows it doesn't yet. That is the
actual point of this submission: a rigorous methodology that reports a negative deployment result
honestly, rather than cherry-picking the favorable offline number.

A real, concrete bug we also found and fixed along the way: the rule classifier's up/down sign
convention was inverted (confirmed via a direct confusion-matrix check: 0.05 raw accuracy on
up/down before the fix, 0.42 after) — a reminder that "simple deterministic baseline" still needs
real verification, not just assumed correctness.

## 5. Where FFT (the project's original core) actually earns its place

The project's original deliverable was a parallel FFT client/server over QNX IPC — still present and
untouched (`fft_kernel.c`, `server.c`, `client.c`). In this submission, that same, real
`fft_1d_inplace()` kernel does two additional jobs in the gesture pipeline:

- **Low-pass denoising filter** (`fft_filter.c`): a 16-sample per-pixel FFT, zeroing high-frequency
  bins, inverse-FFT — a genuine alternative to the original moving-average filter (`--filter fft` vs
  `--filter movavg`), swappable at runtime.
- **Swipe-cadence feature**: FFT of the window's motion-energy trace, reported live as a real
  measured frequency (`cadence=X.XHz`) alongside every trigger — descriptive, not used in the
  decision, and reported with its real limitation (the 16-frame window mostly resolves to the lowest
  available bin) rather than oversold as more informative than it is.

## 6. What's built and working today

- **QNX C** (`src/`): sensor driver, 10Hz sampler with absolute-deadline timing, rolling 16-frame
  window, rule + ML classifiers with runtime-selectable `--trigger ml|rule|ensemble`, FFT-based
  filter option, replay mode for offline testing, latency instrumentation (mean/p99), and the
  `sensor_svc`/`gesture_engine` QNX-IPC process split.
- **Training pipeline** (Windows, PyTorch, `gesture_kit/tools/`): recording tool, preprocessing
  ablation (P0-P3), LOFO-aware training/export, C-vs-PyTorch parity checking (max abs error ~1e-5,
  well under the 1e-4 target), all with full result tables in `RESULTS.md`.
- **Live demo stack**: `dashboard_server.py` (SSE bridge) + `dashboard.html` (styled 4-panel
  infotainment UI, swipe-left/right switches panels, swipe-up/down adjusts volume/fan/zoom/contact
  per panel) + `live_follow.py`/`live_gesture_view.py` (live thermal heatmap viewers for the demo).

## 7. What we'd do with more time

- Record "transition" data (hand retracting/repositioning between swipes) so the ML model can learn
  to reject it, directly targeting the live-deployment gap found above, rather than only adding more
  clean-swipe sessions.
- A binary ML "real motion vs. noise/drift" gate ahead of the rule classifier — an easier, more
  robust ML role than 4-way direction classification on an 8x8 sensor, and a more defensible use of
  ML given what we measured about this sensor's precision limits.
- Finish wiring `sensor_svc`/`gesture_engine`'s IPC-split architecture as the demo's primary path
  (currently validated working, run alongside the monolithic `gesture_live` for the live dashboard).

## 8. Evidence, as actual files in this repo

- `media/dashboard_screenshot.png` — the live dashboard UI, connected to the real gesture pipeline.
- `media/live_heatmap_screenshot.png` — the live AMG8833 thermal feed, mid-session, timestamped.
- `paths.png` — Phase 1 feasibility plot: real hand-centroid paths per gesture class, proving the
  raw signal is physically separable before any model existed.
- `gesture_kit/tools/fft_usage_report.png` — generated from an actual recorded swipe file: per-frame
  motion energy against real GO cues, raw-vs-FFT-filtered pixel signal, the live cadence value over
  time, and the frequency spectrum with the filter cutoff marked.
- `results/ml_vs_rule_progression.png` — the accuracy-vs-sessions graph for the table in section 4,
  showing the crossover at session 5 and the ML model's lead growing to session 8.

## 9. Why this should count as a QNX project, not just an ML demo

Every piece of this runs as real QNX processes on real QNX SDP 8.0 aarch64 hardware: absolute-
deadline sampling (`clock_nanosleep(TIMER_ABSTIME)`), a measured sensor-to-decision latency pipeline,
and a genuine native-IPC client/server split using this same codebase's own `name_attach`/
`MsgSend`/`MsgReceive`/`MsgReply` pattern — not a Python prototype with QNX bolted on. The dashboard
and training tooling run on the laptop because that's where a driver demo and offline training
belong; the actual sensing, filtering, FFT, and decision-making that matters for a real vehicle all
run on the Pi, under QNX, today.

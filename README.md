# Touchless In-Cabin Gesture Control on QNX

Touchless automotive HMI control using an 8x8 thermal array sensor (Panasonic AMG8833)
on a Raspberry Pi 4 running QNX Neutrino RTOS (SDP 8.0, aarch64). Swipe gestures
(left, right, up, down) are classified from the sensor's 1.6-second motion window
and used to drive an in-cabin dashboard UI (music, navigation, climate, phone). No
camera and no mmWave radar are used anywhere in the pipeline.

This repository also documents an extended comparison between a trained ML classifier
and a fixed rule-based classifier, evaluated honestly across multiple independent
recording sessions, including negative results. See [RESULTS.md](RESULTS.md).

## System overview

```
AMG8833 (I2C, /dev/i2c1) -> QNX sampler (10 Hz, absolute-deadline timing)
    -> background subtraction -> temporal filter (moving-average or causal block-FFT)
    -> rolling 16-frame window -> classifier (rule-based centroid displacement,
       or ML, selectable at runtime) -> hysteresis + lockout -> trigger event
    -> dashboard bridge (SSE) -> browser UI
```

Two process architectures implement this pipeline:

- `gesture_live` - a single QNX process performing sampling, filtering, and
  classification, with `--replay` support for running recorded files offline.
- `sensor_svc` + `gesture_engine` - a two-process split using QNX native IPC
  (`name_attach` / `MsgSend` / `MsgReceive` / `MsgReply`, the same pattern this
  project's original `fft_server` / `fft_client` use). `sensor_svc` owns the I2C
  device exclusively; `gesture_engine` has no hardware access and pulls frames
  over a channel.

## Repository layout

```
src/                 QNX C sources (sensor driver, gesture pipeline, FFT kernel,
                     ML inference, IPC services, original FFT server/client)
gesture_kit/
  src/               Recording binary (amg_record) and shared record format
  tools/             Training pipeline (PyTorch), preprocessing, export,
                     live dashboard server and UI, live heatmap viewer
  tests/             Host-side round-trip test
rec/                 Labeled recording sessions (.amg), 8 independent sessions
results/             Training/evaluation output (CSV, markdown, LOFO results)
RESULTS.md           Full experimental log, phase by phase, honest about
                     negative results
SUBMISSION.md        Project summary written for hackathon submission
Makefile             Build rules for all QNX targets
```

## Building

Requires the QNX SDP 8.0 toolchain (`qcc`, aarch64le target) on the host.

```
export QNX_HOST=/path/to/qnx800/host/win64/x86_64
export QNX_TARGET=/path/to/qnx800/target/qnx
make all
```

Targets: `fft_server`, `fft_client`, `amg_record`, `gesture_live`, `sensor_svc`,
`gesture_engine`.

## Running the live demo

On the Pi (QNX, user `qnxuser`), after setting I2C permissions for the current boot
(`su`, `chmod 666 /dev/i2c1`, `exit` — required once per boot, not automated):

```
scp build/aarch64le-debug/gesture_live qnxuser@<pi-host>:/tmp/
ssh qnxuser@<pi-host> "/tmp/gesture_live --i2c /dev/i2c1 --addr 0x69 \
    --lockout-ms 1800 --duration-s 0 --dump /tmp/dash_live.amg --trigger rule"
```

On the laptop, to run the dashboard bridge and UI:

```
.venv/Scripts/python.exe gesture_kit/tools/dashboard_server.py
```

This starts `gesture_live` on the Pi via SSH, bridges its gesture events to the
browser over Server-Sent Events, and opens the dashboard at `http://127.0.0.1:8765/`.

For a live raw-sensor heatmap view alongside the dashboard:

```
.venv/Scripts/python.exe gesture_kit/tools/live_follow.py \
    --remote qnxuser@<pi-host>:/tmp/dash_live.amg
```

## ML vs. rule baseline: the honest result

The project's task brief required reporting, without bias toward either outcome,
whether a trained ML classifier outperforms a zero-training rule baseline. The
short answer, reached over 8 independent recording sessions and cross-session
(leave-one-session-out) evaluation:

- **Offline, cross-session accuracy**: the ML classifier ends at 84.4% versus the
  rule baseline's 66.1%, a real and repeatable improvement that only became visible
  once multiple independent sessions were used to rule out memorization shortcuts.
- **Live, continuous operation**: the same ML model fires inconsistently and shows
  a directional bias, traced to training data consisting only of isolated,
  cued swipes with full rest before and after — a pattern that does not match
  continuous live use. The rule-based classifier does not have this failure mode.
- **Deployed configuration**: the dashboard and demo run with `--trigger rule`.
  The ML pipeline, its training code, and its evaluation results are preserved
  in this repository as a complete, honestly-reported negative deployment
  result, not removed or hidden.

Full phase-by-phase detail, including every intermediate negative result, is in
[RESULTS.md](RESULTS.md).

## Signal processing: FFT usage

The project's original deliverable, a parallel FFT client/server over QNX IPC
(`fft_kernel.c`, `server.c`, `client.c`), is unmodified and still present. The same
FFT kernel is additionally used in the gesture pipeline for:

- An alternative low-pass temporal filter (`fft_filter.c`): a 16-sample per-pixel
  sliding-window FFT with high-frequency bins zeroed, selectable with
  `--filter fft` in place of the default moving-average filter.
- A descriptive swipe-cadence measurement, logged alongside each trigger but not
  used in the classification decision.

## Design decisions: what was and wasn't used, and why

Every significant "why this and not that" decision made during the project,
stated explicitly so none of it is left to be inferred:

- **Thermal array (AMG8833), not a camera or mmWave radar.** A camera raises
  imaging privacy concerns for an always-on in-cabin sensor and needs real
  compute for vision processing; mmWave needs different hardware entirely.
  An 8x8 thermal array sees heat, not a picture of anyone, is inexpensive,
  and was sufficient to separate the four swipe directions (see
  [paths.png](paths.png), Phase 1). This was a project requirement
  (`gesture_kit/TASK.md`), not discovered after the fact.

- **Both a rule-based classifier and a trained ML classifier, not just one.**
  The project's brief explicitly required testing whether ML beats a
  zero-training baseline rather than assuming it. Both were built, evaluated
  honestly side by side across 8 independent recording sessions, and the
  result changed direction more than once as more data was collected (see
  [RESULTS.md](RESULTS.md) and `results/ml_vs_rule_progression.png`).

- **The rule-based classifier ships in the live demo (`--trigger rule`), not
  the ML model**, despite the ML model's better offline (LOFO) accuracy
  (84.4% vs 66.1%). Deployed live, the ML model developed a directional bias
  the offline evaluation never predicted, traced to training data that only
  ever showed isolated, cued swipes with full rest before and after — a
  pattern continuous live use doesn't match. The rule classifier does not
  have this failure mode. The ML pipeline, its training code, and its
  results are kept in the repository as a complete, honestly-reported
  negative deployment result, not removed.

- **The FFT-based filter (`--filter fft`) is an optional alternative, not the
  default** — the original 3-tap moving-average filter still is. Replaying
  the same real recording through the actual compiled binary with each
  filter gave 71 triggers (60 correct) with the moving-average filter versus
  66 triggers (51 correct) with the FFT filter — no measured improvement on
  this test, so there was no basis to make it the default. It is kept and
  exposed as a runtime option because it is a real, working alternative
  signal path built on the project's own FFT kernel, not because it
  outperforms the simpler filter.

- **The live gesture pipeline calls `fft_1d_inplace()` directly, in-process —
  it does not route through the original `fft_server`/`fft_client` message-
  passing IPC.** That server/client pair is designed to amortize IPC
  overhead over one large batch job (a 128x128 grid; a real run of it took
  2.27ms end-to-end). The gesture filter needs a 16-point FFT, 64 times,
  every 100ms — routing each of those through a multi-millisecond IPC round
  trip would make real-time 10Hz sampling impossible. The server/client pair
  is kept, unmodified, and still fully working as its own standalone
  deliverable; it is not wired into the gesture pipeline because doing so
  would be the wrong architecture for that workload.

- **`sensor_svc` + `gesture_engine` is a second, additional architecture, not
  a replacement for `gesture_live`.** It was built to demonstrate a genuine
  QNX native-IPC use case (one process exclusively owning the I2C sensor,
  a second process with no hardware access at all pulling frames from it),
  using the same `name_attach`/`MsgSend`/`MsgReceive`/`MsgReply` pattern as
  the original `server.c`/`client.c`. It was kept separate from
  `gesture_live` specifically so it could not regress the already-validated,
  working single-process pipeline.

- **No QNX flight controller / quadcopter control was built**, despite being
  explored as an idea. A real flight controller needs an IMU, ESCs, motors,
  and a physical airframe, none of which exist in this project's hardware
  (only an AMG8833 sensor and a Raspberry Pi over Ethernet). A Python
  simulation of a quadcopter's control loop plus an FFT-based vibration
  filter was prototyped separately (`gesture_kit/tools/quad_fft_*`) to
  explore whether this project's FFT work generalizes to a different domain,
  but it runs entirely on the host laptop, not QNX, and is not presented as
  part of this project's QNX deliverable for that reason.

## Hardware

- Raspberry Pi 4, QNX Neutrino RTOS SDP 8.0 (aarch64le)
- Panasonic AMG8833 8x8 thermal array sensor, I2C address `0x69`

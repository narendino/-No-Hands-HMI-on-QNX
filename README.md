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

## Hardware

- Raspberry Pi 4, QNX Neutrino RTOS SDP 8.0 (aarch64le)
- Panasonic AMG8833 8x8 thermal array sensor, I2C address `0x69`

# Study Guide: Touchless Thermal Gesture Control on QNX

A quick-reference for explaining this project out loud — what it is, what each
piece does, how the ML side was built, and exactly why it did (and didn't)
work. For full detail and real numbers, see `README.md`, `SUBMISSION.md`, and
`RESULTS.md`.

---

## 1. One-sentence summary

An 8x8 thermal sensor on a Raspberry Pi 4 running QNX reads hand swipes
(left/right/up/down) and drives a car dashboard UI, built on top of an
existing QNX parallel-FFT project; we tested whether a trained ML classifier
beats a simple rule-based one, and shipped the one the evidence supported.

---

## 2. What's used, and why

| Piece | What it is | Why |
|---|---|---|
| **AMG8833** | 8x8 pixel thermal array, I2C | Sees heat, not images — no camera privacy issue, cheap, required by the task brief |
| **QNX Neutrino RTOS (SDP 8.0)** | RTOS on Raspberry Pi 4, aarch64 | The hackathon's required OS; real-time scheduling for 10Hz sampling with hard deadlines |
| **Original fft_server / fft_client** | Prior course project: 2D FFT over QNX native IPC (4 worker threads, barrier, pulse) | Reused unmodified; still runs and was re-verified live (2.27ms round trip) |
| **fft_1d_inplace()** | The original FFT kernel's core function | Reused directly in-process (not through IPC) inside the gesture pipeline — see §4 |
| **sensor_svc + gesture_engine** | A second, separate QNX process pair | Demonstrates the IPC *pattern* from the original server/client applied to a real need: exclusive sensor ownership, separate decision logic |
| **Rule-based classifier** | Fixed centroid-displacement threshold, zero training | The classifier that actually ships in the live demo |
| **ML classifier** | Small MLP, trained in PyTorch, exported to plain C | Built and evaluated in parallel, to honestly test if it beats the rule |

---

## 3. The pipeline, step by step

```
AMG8833 (I2C, 10Hz) → background subtraction → temporal filter
   → rolling 1.6s window (16 frames) → [rule classifier] + [ML classifier]
   → hysteresis / lockout → trigger event → dashboard UI
```

- **Sampling**: `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, ...)` — an
  absolute deadline, not a plain sleep, so timing doesn't drift.
- **Background subtraction**: removes the static cabin/ambient temperature so
  only the hand's heat signature remains.
- **Temporal filter**: either a 3-tap moving average (default) or an FFT-based
  low-pass (`--filter fft`, built from the original `fft_1d_inplace()` kernel).
- **Window**: 16 frames (1.6 seconds) of motion is enough to contain one swipe.
- **Classify**: two independent paths compute an answer every window — see §4
  and §5.
- **Hysteresis/lockout**: prevents one noisy frame, or two triggers too close
  together, from firing a false/duplicate gesture.
- **Trigger → UI**: the decision is sent as an SSE event to a browser
  dashboard that actually changes state (switches panel, changes volume).

---

## 4. Where FFT is actually used (two places, neither is the classifier)

1. **Optional denoising filter** (`fft_filter.c`): a 16-sample sliding-window
   FFT per pixel → zero the high-frequency bins → inverse FFT. Swappable at
   runtime with `--filter fft` vs the default `--filter movavg`.
2. **Descriptive cadence measurement**: FFT of the window's motion-energy
   trace, logged as `cadence=X.XHz` with every trigger — informative for
   humans watching the log, **not used in the classification decision**.

**FFT is never what decides left/right/up/down.** The rule classifier reads
raw centroid displacement; the ML classifier reads raw pixel values. FFT only
touches the signal *before* classification (filtering) or describes it *after*
a decision is already made (cadence).

The original `fft_server`/`fft_client` IPC pair is **not** on this path — a
16-point FFT running 64 times every 100ms cannot afford a multi-millisecond
IPC round trip designed for one large batch job.

---

## 5. How the ML side was built

- **Model**: a small multi-layer perceptron (MLP), trained in PyTorch on
  Windows, taking the 1.6s window of pixel data (with the same preprocessing
  as the rule path: background-subtracted, filtered) and outputting one of
  4 gesture classes.
- **Export**: trained weights exported to a dependency-free, plain-C forward
  pass so it can run on QNX with no PyTorch/Python runtime on the target.
  Verified numerically to match the PyTorch model (~1e-5 max error).
- **Evaluation method**: **leave-one-session-out (LOFO)** — train on every
  recording session except one, test only on the held-out session. This is
  the honest test for "does this generalize to a new person/sitting/time,"
  not just "does it memorize this data."
- **Data**: grown from 2 to 8 independent recording sessions over the
  project, specifically because early results were not trustworthy (see §6).

---

## 6. How it worked — and how it didn't

### Offline (LOFO) results, as data grew

| sessions | rule baseline | ML (LOFO) |
|---|---|---|
| 1 (single session) | — | **100% in-sample / 0% LOFO** — pure memorization, not a real result |
| 2 | ~60% | 47.2% |
| 4 | 63.8% | 61.6% (near tie) |
| 5 | 64.8% | **71.9%** (first real win) |
| 6 | 65.5% | 76.1% |
| 7 | 65.8% | 81.0% |
| 8 | 66.1% | **84.4%** |

See `results/ml_vs_rule_progression.png` for this as a graph.

**Lesson from this table**: a single recording session is not enough data to
trust *any* result from — the first "100% accurate" model was measuring
nothing but which file it had memorized. It took 5 independent sessions
before ML's advantage became real and repeatable, and 8 before the margin was
large and consistent.

### The live deployment problem (why ML isn't what ships)

Offline, LOFO evaluation uses **clean, isolated, cued windows**: rest → one
swipe → rest. Deployed live, with continuous hand motion, the ML model
developed a strong bias toward firing `swipe_up` regardless of the actual
gesture performed.

**Root cause, confirmed by directly inspecting training data**: every
training example was an isolated swipe with full rest on both sides. The
model never saw a hand drifting, repositioning, or retracting *between*
gestures — a pattern that is completely normal in continuous real use — and
had no way to tell that apart from a real gesture.

**Decision**: ship the rule-based classifier (`--trigger rule`) in the live
demo. It has no learned parameters and therefore no way to pick up this kind
of spurious pattern — it just measures where the hand's heat centroid moved.
The ML pipeline, its training code, and its honestly-measured 84.4% LOFO
result are kept in the repository as a complete, reported result — including
the negative deployment finding — not deleted or hidden.

### A separate bug, also worth knowing about

The rule classifier itself had a real bug at one point: its up/down sign
convention was inverted, measured directly via a confusion matrix (0.05 raw
accuracy on up/down before the fix, 0.42 after). This was unrelated to the
ML-vs-rule question — it's a reminder that "simple" code still needs to be
verified, not assumed correct.

---

## 7. The one-line takeaways

- **FFT**: reused in two deliberate, distinct ways (direct in-process math,
  and an IPC pattern elsewhere) — never forced into a role it's wrong for.
- **ML**: honestly beats the baseline offline (84.4% vs 66.1%), but fails
  live for a specific, diagnosed reason (training data never showed
  transition motion) — so it does not ship.
- **Rule-based classifier**: what actually drives the live demo, specifically
  because it is robust to the exact failure mode that broke the ML model.

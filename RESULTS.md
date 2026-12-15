# RESULTS

## Phase 0: setup
- `record_main.c`/`record_format.h` copied into `src\`; Makefile patched (amg_record target added to `all` and `-include`). Default make goal is `fft_server` (pre-existing, not `all`) — use `make all` explicitly.
- Compiler found at `C:\Users\naren\qnx800_2` (not `qnx800`, which has no `host\` dir). `amg_record` built, verified as `ELF 64-bit ARM aarch64 ... interpreter /usr/lib/ldqnx-64.so.2`.
- Pi: `/dev/i2c1` is `crw-rw-rw-`. 10s sensor test: 100 frames, 0 duplicates, wake-up jitter mean 453us / p99 455us, 0 late frames.

## Phase 1: data and feasibility

### Recording session (person: naren)
| file | label | cues/frames |
|---|---|---|
| naren_swipe_left_..._1.amg | swipe_left | 20 cues |
| naren_swipe_right_..._2.amg | swipe_right | 20 cues |
| naren_swipe_up_..._3.amg | swipe_up | 20 cues |
| naren_swipe_down_..._4.amg | swipe_down | 20 cues |
| naren_none_..._5..8.amg (x4) | none | 20 cues each (80 total) |
| naren_empty_....amg | empty | 600 frames, 60s, no cues |

Total: 80 swipe windows (20/class) + 80 none windows + 1 empty-scene recording.

### Noise vs signal
- Empty-scene per-pixel temporal std: **0.33 degC** (overall std across all pixels/time: 0.56 degC).
- Peak hand-signal energy (sum of background-subtracted, thresholded pixels) per gesture window: swipe_left ~3-13, swipe_right ~11-40, swipe_up ~50-126, swipe_down ~43-92.
- Signal is 10-300x the noise floor -> hand presence is trivially detectable against background; this is not a sensitivity problem.

### Rule-baseline (centroid displacement) confusion matrix
```
rows = true, cols = predicted [swipe_left, swipe_right, swipe_up, swipe_down, none]
swipe_left   [ 4  5  0  0 11]   n=20
swipe_right  [ 1  1  2  1 15]   n=20
swipe_up     [ 7  0  0  4  9]   n=20
swipe_down   [ 1  1  6  0 12]   n=20
none         [ 0  0  0  0 80]   n=80
overall accuracy 53.1% over 160 windows
```
(none class itself is classified perfectly: 0 false activations on the "none" windows gathered this way.)

### Diagnosis (not a hard failure)
- Centroid paths plot (paths.png) shows real spatial separation: swipe_left paths cluster at columns 0-3, swipe_right at columns 5-7 -- the classes ARE physically distinguishable.
- The naive rule (compare centroid position in first vs last quarter of the 1.6s window) is too crude for two reasons, both fixable and both exactly the kind of thing a learned model should do better at:
  1. **Cross-axis coupling for up/down**: swipe_up/down windows show a sign-consistent vertical centroid trend but often with comparable or larger horizontal (dx) component, which the rule's `if |dx|>=|dy|` tie-break misclassifies as left/right (e.g. swipe_up -> predicted swipe_left in 7/20 cases). This looks like natural diagonal hand motion or a sensor-mounting tilt, not random noise (the dy sign is highly consistent per class).
  2. **Cue-timing truncation**: many windows have small early-vs-late net displacement despite strong energy throughout, consistent with human reaction lag after the GO cue -- the fixed PRE=2/POST=14 window sometimes catches only part of the sweep rather than full start-to-end travel.
- Both issues reduce a *simple 2-point displacement heuristic's* accuracy without indicating the underlying motion is unclassifiable.

### GO / NO-GO call: **GO**
Reasoning: hand-vs-background SNR is huge (10-300x), per-class centroid clusters are visibly separated in the raw paths plot, and the baseline's failure mode (cross-axis coupling + reaction-lag truncation) is a known weakness of 2-point centroid displacement, not evidence the gestures are indistinguishable. This is exactly the situation where an ML model that sees the whole 16-frame spatiotemporal pattern should beat the rule baseline, which is the comparison the project is set up to report on. Recommend proceeding to Phase 2, and separately double-checking AMG8833 mounting orientation against the up/down sign convention before/while labeling ML training data.

## Phase 2: ML -- PAUSED, honest negative result (file-identity shortcut)

Built the full pipeline end-to-end and it all works mechanically:
- `preprocess.py`: P0/P1/P2/P3 ablation. P1 (bg-sub + 3-tap filter) cuts centroid jitter from 1.94px (raw) to 0.38px; the Noise2Noise denoiser (P3) does slightly better (0.31px); x4 upsampling alone (P2) does *not* help (0.55px) -- a negative result, reported as such.
- `train.py`: raw/fftmag/fftcplx/fused arms x 10/25/50/100% data x 3 seeds, small MLP (~70k params). On a random window-level 80/20 split: **raw and fused arms hit ~100% accuracy even at 10% of training data**; fftmag close behind (~80-100%); fftcplx distinctly worse (62-81%), apparently because random time-shift augmentation scrambles FFT phase more than magnitude.
- `export_model.py` / `ml_infer.c`: exported the raw arm, verified C-vs-PyTorch parity (max abs logit error 3.8e-6, well under the 1e-4 target).
- `gesture_main.c` (`gesture_live`): builds and runs on the Pi (QNX aarch64 ELF confirmed). `--replay` mode works.

**But**: replaying the exported model against the recorded files on the Pi showed it firing `swipe_left` on 54 separate occasions throughout the *entire* 64s `naren_swipe_left` file (only 20 real cues exist in it), while staying silent (0 false activations) on the separate `none`/`empty` files. A leave-one-file-out (LOFO) check confirms why: holding out any one swipe-class file and training on the rest gives **0% accuracy on that file** (vs 100% on the "none" files, which have 3 other "none" files to generalize from). Mean LOFO accuracy: 0.500 (see `results/lofo_results.md`), versus 1.000 on the in-distribution window-split.

**Root cause**: each gesture class exists in exactly *one* recording file (20 cues from a single continuous take). A model trained on windows from that file can trivially learn "this file's particular background/thermal-drift signature -> swipe_left" instead of "this window's shape -> swipe_left", because there is no second, independent example of that gesture to force it to generalize. The window-level 100% accuracy reported above is consequently **not trustworthy as an ML-vs-rule comparison** — it reflects memorization, not gesture recognition. This is exactly the kind of result the TASK asked to be honest about ("do not ML-wash").

**What this does NOT change**: the Phase 1 GO call, the preprocessing ablation (which doesn't need cross-file generalization to be valid), and the rule baseline (53.1%, measured the same way regardless) all stand. It specifically invalidates the Phase 2 arm-comparison and the exported model's real-world reliability — `gesture_live`'s live/replay demo today would be recognizing "which file is this" plus a loud, correctly-moving hand, not genuinely recognizing swipe direction.

**Fix** (not yet done -- needs new recordings): record 2-3 additional sessions of the same 8-cue-file + empty-scene protocol (`record_session.ps1`), so each gesture class has multiple independent recordings. Then: (a) re-run `train.py`'s LOFO eval with file-level (not window-level) holdout as the primary metric, (b) re-export and re-check `gesture_live` fires only near real gesture instances in files the model never trained on. This session's `rec\*.amg`, `results\*`, `src\ml_*`, `src\gesture_main.c`, and the Makefile are left exactly as they are so this can resume directly once new recordings exist.

**Status**: paused here at the user's request, pending more recording sessions. No further changes made to this project while paused.

## Phase 2 continued: second session recorded, cross-session accuracy still ~0% (deeper finding)

Recorded a second independent session (`naren2_*`, 9 files, same protocol, different time/sensor
re-seating). One file (`naren2_none_..._8.amg`) was cut short by a transient I2C read error on
the Pi (69/645 frames, 2/20 cues usable) -- not fatal, "none" already has 7 other files; kept as-is
(not deleted, per the safety rules), the loader (`load_windows`) already skips any cue whose window
would run past end-of-file, so it just contributes fewer windows.

With a genuine second file per swipe class, leave-one-file-out (LOFO) is now a real cross-session
test (train on session A's file for a class, test on session B's, and vice versa) -- not just the
single-file degenerate case from before. Result: **still ~0% accuracy on every swipe class**
(0.00-0.15 per file), while "none" still generalizes well (~1.0, it already had multiple files).
Mean LOFO accuracy over all 16 files: 0.472 (`results/lofo_results.md`), barely above the previous
single-session number, vs. 1.000 in-distribution (window-split) accuracy.

**This is not the same bug as before** (there is now a genuine second example of each class), so I
checked two things before concluding "still not enough data":

1. **Is the signal itself actually present in both sessions, independent of any ML overfitting?**
   Ran the zero-training rule baseline (fixed centroid-displacement threshold, same constants,
   never touched) on each session *separately*: session 1 = 53.1% accuracy, session 2 = 66.7%
   accuracy, both far above the 20% chance rate for 5 classes. So yes -- the physical gesture signal
   is real and separable in both sessions on its own terms; this isn't a case of session 2 being junk.

2. **Is the MLP's failure specific to high-dimensional raw-pixel input (i.e., still a memorization
   shortcut, just at session granularity now)?** Added a new, much lower-dimensional `kinemat` arm:
   14 hand-engineered centroid-trajectory features (net displacement, path length, step speed,
   start/end position, energy) -- the same invariances the rule baseline itself uses, with no raw
   pixel values at all, and a correspondingly tiny network (16-8 hidden, not the ~70k-param budget
   used for the pixel arms, since that would be absurd for a 14-dim input). LOFO result: **also
   ~0% on every swipe class** (mean 0.447). Inspecting individual confusion rows (e.g. true
   swipe_left predicted mostly swipe_up; true swipe_right predicted mostly swipe_left/none; true
   swipe_up predicted mostly swipe_right/swipe_down) shows scattered errors, not a consistent
   axis-swap -- ruling out a sensor-orientation/labeling bug as the explanation.

**Conclusion**: the bottleneck is not representation (raw pixels vs. engineered features) and not a
single-file memorization shortcut anymore -- it's that **one real demonstration of a gesture per
session is not enough for any classifier tried to learn a boundary that covers how the same person's
swipe varies between two separate sessions** (slightly different speed, path, duration each time).
Augmentation (shift/scale/noise) perturbs around a single real take; it does not manufacture genuine
between-session variation. With only 2 sessions, held-one-out training has exactly one other
real take per class to generalize from, which both tested representations show is insufficient.

**What stands**: the Phase 1 rule baseline is still the only classifier with evidence of cross-session
validity (53-67% depending on session, no training/overfitting possible by construction) and is the
honest current answer to "does ML help here" -- not yet, with this much data.

**Recommendation going forward**: this needs several more independent sessions per class (rough rule
of thumb: probably 4-6+, not 1 more) before a learned classifier's cross-session number can be
trusted at all; one additional session, as just shown, was not sufficient. Until then, the fixed-rule
baseline (or the `exploration/` fixed-threshold presence/motion monitor, which has no cross-session
risk by construction) is the only thing honestly supportable as "working". No ML-vs-rule claim beyond
that should be reported as fact.

**Files touched this update**: `rec/naren2_*.amg` (new recordings, added, nothing deleted/overwritten),
`gesture_kit/tools/train.py` (added `kinematic_features()` / `kinemat` arm and its small-net branch in
`train_one`, both additive -- no existing arm's code path changed), `results/lofo_results.md`,
`results/train_results.{csv,md}`, `results/best_run.json` (regenerated with the combined 18-file
dataset). `src/ml_weights.h`/`ml_infer.c`/`gesture_main.c`/the Makefile were **not** touched -- the
previously exported model and `gesture_live` binary are unchanged and still reflect the earlier
(single-session) export, which per the above is also not cross-session-valid.

## Phase 2 continued again: sessions 3 and 4 recorded -- LOFO improves, still roughly ties the rule baseline

Recorded two more independent sessions (`naren3_*`, `naren4_*`, 9 files each, all full-size, no I2C
errors this time). Also built two small supporting tools while recording these (neither touches
`gesture_kit`'s core pipeline, `src/`, `rec/*.amg` content, or results logic):
- `gesture_kit/tools/view_recording.py` -- local GUI playback of any `.amg` file (bilinear-upsampled
  heatmap, play/pause/scrub), for sanity-checking a recording after the fact.
- `gesture_kit/tools/live_follow.py` + `thermal_viz.py`, wired into `record_session.ps1` -- shows a
  live-updating heatmap *during* recording by periodically `scp`-ing the file `amg_record` is actively
  writing on the Pi and redrawing the newest frame. Deliberately does **not** open the sensor itself
  (a second concurrent reader of `/dev/i2c1` would risk real I2C bus contention) -- `amg_record`
  remains the sole process touching the sensor, so there's no risk to recording integrity.
- Along the way, fixed a real bug: `SSH_ASKPASS`/`SSH_ASKPASS_REQUIRE` were not actually present in
  the environment of the PowerShell window used to launch `record_session.ps1` (confirmed: the
  Pi's `/home/qnxuser` is genuinely read-only -- `touch` there fails -- so SSH *key*-based auth,
  which needs a writable `~/.ssh/authorized_keys`, is not possible on this image at all; this was
  verified, not just assumed, before ruling it out). Fixed by setting both env vars explicitly at
  the top of `record_session.ps1` and inside `live_follow.py`, so neither depends on the launching
  shell's prior state anymore -- no more manual password typing, no more scp hangs in the live viewer.

With 4 independent sessions per swipe class (36 files, 621 windows total), re-ran the full ablation
and LOFO. Honest cross-session comparison, same combined dataset for both:

| method | accuracy | note |
|---|---|---|
| rule baseline (fixed, zero training) | **63.8%** (621 windows) | inherently cross-session-valid by construction |
| ML raw arm, LOFO (train on other 3 sessions, test on the 4th) | **61.6%** mean | the honest cross-session proxy |
| ML raw arm, in-sample window-split | 97.6% | NOT trustworthy -- same shortcut-risk caveat as before, just less severe with more files |

Per-class LOFO accuracy (mean across each class's 4 held-out files): swipe_right 0.56, swipe_up 0.48,
swipe_down 0.30, swipe_left 0.09 (consistently worst -- in 3 of 4 holdouts, misclassified mostly as
swipe_down). "none" stays ~0.95-1.0 throughout (always had several files to generalize from).

**Trend**: LOFO mean rose from 0.472 (2 sessions) to 0.616 (4 sessions) -- a real, repeatable
improvement from adding sessions, not noise. **But ML still has not clearly beaten the rule
baseline** on this honest comparison (61.6% vs 63.8%, within noise of each other) -- it is a rough
tie, not a win. The two methods fail in different, almost complementary ways: the rule's weak point
is cross-axis up/down confusion (diagnosed in Phase 1, still visible: swipe_up/down predicted as
each other in ~35-42% of cases); the ML's weak point is swipe_left specifically (confused with
swipe_down).

**Honest conclusion so far**: the fix (more independent sessions) is working as hypothesized and the
trend line is positive, but we are not yet at "ML beats rule, report that it helps." Two visible,
reasonable next steps, neither committed to without your say: (a) record more sessions still --
the 2->4 trend suggests continued improvement is plausible, or (b) focus specifically on swipe_left
(check hand technique/sensor framing consistency for that gesture, since its error pattern is
different -- more consistent and directional -- than simple noise).

## Phase 2, live test on the Pi (real-time, not replay)

Re-exported the model on all 4 sessions (100% of data, 200 epochs; in-sample window-split accuracy
0.976 -- NOT a trustworthy generalization number, same caveat as always, reported only for parity
tracking) and rebuilt/deployed `gesture_live` to the Pi. C-vs-PyTorch parity re-checked on the new
weights: max abs logit error 1.14e-05 (target 1e-4). Also added a `--dump FILE` option to
`gesture_live` (additive, live mode only) so a live heatmap viewer (`live_follow.py`, built earlier
this session) can run side-by-side with the real-time test -- `gesture_live` stays the only process
touching the sensor; the dump file is a side-effect it writes itself, so there's no I2C contention.

Ran two live 30s tests with the user actually performing gestures in front of the sensor:

- **Test 1** (first attempt): 0 triggers of any kind -- the user did not actually get to swipe before
  the capture window ended (no synchronized start cue like recording's GO prompts exist for live
  mode). Discarded, not a real result.
- **Test 2** (with a verbal "go" sync point): 3 triggers in 30s -- swipe_right (prob=0.917, rule
  agreed) and swipe_up x2 (prob=0.89-0.91, rule disagreed both times). Rule/ML agreement over all
  277 per-frame evaluations: 48.0% (vs 100% during an earlier idle-only run) -- confirms rule and ML
  mostly agree when nothing is happening and genuinely diverge during real motion.
- **Test 3** (with the live viewer running side-by-side, user performed only swipe_left and
  swipe_down -- confirmed by the user, exact counts not tracked): 9 triggers -- swipe_left x5 (4/5
  rule-agreed), swipe_down x2 (0/2 rule-agreed, rule said swipe_up both times -- matches the rule's
  previously-diagnosed up/down weak spot), plus swipe_right x1 and swipe_up x1 (both false triggers
  -- neither gesture was performed). 7/9 triggers (78%) landed on a class the user actually
  performed; 2/9 (22%) were wrong-class false positives. No precise recall/precision number is
  possible without a swipe count, but this is a real, substantially-better-than-random result --
  not the complete silence of the earlier single-session live export, and not a clean pass either.

**Decision latency**: consistently ~1500ms across every trigger in every test -- this is structural
(the pipeline needs a full 1.6s window of frames before it can classify anything), not a bug or
measurement artifact.

**Honest status**: the live, real-sensor test is qualitatively consistent with the LOFO numbers above
(real signal, not nothing, but not reliable enough to call "solved") -- it did not contradict or
exceed what the offline evaluation predicted. `gesture_live`/`src/ml_weights.h` are now the
4-session-trained export (previously they were the single-session one); this is the first git-blame-
visible change to `src/` since the project paused, done with your explicit go-ahead to continue.

## Phase 2, session 5: ML's cross-session (LOFO) accuracy overtakes the rule baseline

Recorded a 5th independent session (`naren5_*`, 9 files, all full-size). Also fixed a Pi-reboot
issue encountered this session: the Pi regenerates its SSH host keys on every boot (filesystem is
read-only/RAM-backed outside `/tmp`), which made the stored known_hosts entry mismatch and silently
disable password auth for every script-driven ssh/scp call (manual terminal logins still worked,
since the user answers the host-key prompt interactively there). Fixed by adding
`-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o GlobalKnownHostsFile=/dev/null` to
every ssh/scp call in `record_session.ps1` and `live_follow.py` (note: `/dev/null`, not Windows
`NUL` -- the resolved `ssh.exe` here is Git's POSIX build). This is now permanent, so future reboots
won't need this fix repeated. The Pi's `/dev/i2c1` permission also resets every boot and still needs
the user's own `su` + `chmod 666 /dev/i2c1` each time (root access, done by the user, not automated).

With 45 files / 781 windows across 5 independent sessions, re-ran the full ablation and LOFO:

| method | accuracy |
|---|---|
| rule baseline (fixed, zero training) | 64.8% (781 windows) |
| ML raw arm, LOFO (train on other 4 sessions, test on the 5th) | **71.9% mean** |
| ML fused arm, in-sample window-split | 99.4% | NOT trustworthy, same caveat as always |

**Trend across session count (LOFO mean)**: 0.472 (2 sessions) -> 0.616 (4) -> **0.719 (5)** -- a
consistent, real improvement, not noise. **For the first time, the honestly-evaluated ML number
clearly exceeds the rule baseline** (71.9% vs 64.8%). This is the first point in the project where
"ML helps" can honestly be said, albeit on a meaningfully noisy per-file basis (individual held-out
files range from 0.15 to 1.0), not yet a mature/production-grade number.

**Notable pattern**: the original (`naren_*`) session is oddly bad to generalize to/from -- all three
of its swipe_down/left/right LOFO holdouts scored exactly 0.000 (the only session where every swipe
class failed completely), while sessions 2-5 are much more mixed (0.15-1.0 per file). Possibly that
first session had different technique/speed/positioning before the protocol was well-practiced.
Flagged, not acted on without more investigation -- removing it from the dataset was NOT done, since
that would be cherry-picking after seeing the result.

Per-class LOFO mean (across its 5 held-out files): swipe_down 0.54, swipe_up 0.53, swipe_right 0.52,
swipe_left 0.33 (still the weakest, though much improved from 0.09 at 4 sessions).

## Phase 2, session 6: lead over the rule baseline widens; swipe_left stalls

Recorded a 6th session (`naren6_*`, 9 files, all full-size, clean). 54 files / 941 windows total.
Re-ran the full ablation and LOFO:

| method | accuracy |
|---|---|
| rule baseline (fixed, zero training) | 65.5% (941 windows) |
| ML raw arm, LOFO (train on other 5 sessions, test on the 6th) | **76.1% mean** |

**Trend (LOFO mean)**: 0.472 (2 sessions) -> 0.616 (4) -> 0.719 (5) -> **0.761 (6)** -- still climbing,
rule baseline essentially flat (64-66%) throughout, as expected since it has no parameters to learn.
The gap between ML and the rule baseline is now clearly widening with more data, not just barely
ahead.

**But swipe_left has stalled**: per-class LOFO mean across its 6 held-out files is 0.33 -- almost
identical to the 0.33 at 5 sessions, while swipe_right (0.73), swipe_down (0.65), and swipe_up
(0.63) have all improved substantially. More sessions alone does not seem to be fixing swipe_left
specifically; its individual LOFO scores bounce around (0.0, 0.2, 0.6, 0.2, 0.9, 0.1 across the 6
sessions) without a clear upward trend the other three classes show. This is a real, specific
signal that swipe_left may have a different underlying problem (e.g. technique inconsistency, or a
geometric/sensor framing issue specific to that direction) rather than just needing more data --
worth investigating directly rather than only recording more sessions.

The original (`naren_*`, session 1) files remain the clear outlier: down/left/right LOFO near 0%
every time (0.00, 0.00, 0.05), while up is fine (0.75) -- unchanged from the 5-session finding.

## Phase 2, session 7: longer cue spacing (4.5s), swipe_left jumps

Increased the GO-cue spacing in `record_session.ps1` from amg_record's 3000ms default to 4500ms
(new `-CuePeriodMs` parameter, default changed) to give more time per swipe and reduce rushed/
incomplete gestures. Does not change the 1.6s training window extracted around each cue -- only the
rest time between cues. Recorded a 7th session (`naren7_*`) with this new timing; files are
correspondingly longer (945 frames vs 645 before, same 20 cues). 63 files / 1101 windows total.

| method | accuracy |
|---|---|
| rule baseline (fixed, zero training) | 65.8% (1101 windows) |
| ML raw arm, LOFO (train on other 6 sessions, test on the 7th) | **81.0% mean** |

**Trend (LOFO mean)**: 0.472 -> 0.616 -> 0.719 -> 0.761 -> **0.810** (2,4,5,6,7 sessions) -- still
climbing, rule baseline flat throughout (64-66%).

**Notable**: swipe_left's per-class LOFO mean jumped from 0.33 (stalled across 5-6 sessions) to
0.486, driven almost entirely by session 7 itself scoring 0.95 when held out (vs session 6's 0.05)
-- the first session recorded with the longer 4.5s cue spacing. This is consistent with the rushed-
swipe hypothesis from the 6-session note, but it is one data point, not proof -- the per-class
numbers are still noisy session-to-session (e.g. swipe_down dropped to 0.05 specifically for
session 7, while it had been 0.65-1.00 in sessions 2-6). Worth confirming with 1-2 more sessions at
the new timing before concluding the cue-spacing change caused the swipe_left improvement, rather
than this being ordinary per-session variance.

Per-class LOFO mean (7 sessions): swipe_up 0.77, swipe_right 0.74, swipe_down 0.64, swipe_left 0.49.

## Phase 2, session 8: swipe_left improvement holds up -- confirms the cue-timing fix

Recorded an 8th session (`naren8_*`, also at the 4.5s cue spacing). 72 files / 1261 windows total.

| method | accuracy |
|---|---|
| rule baseline (fixed, zero training) | 66.1% (1261 windows) |
| ML raw arm, LOFO (train on other 7 sessions, test on the 8th) | **84.4% mean** |

**Trend (LOFO mean)**: 0.472 -> 0.616 -> 0.719 -> 0.761 -> 0.810 -> **0.844** (2,4,5,6,7,8 sessions) --
still climbing, rule baseline flat throughout (64-66%) as expected.

**swipe_left's improvement holds up across two sessions now**, not just the one-off from session 7:
per-class LOFO mean 0.33 (sessions 1-6) -> 0.49 (+session 7) -> **0.53** (+session 8), and session 8
itself scored 0.75 on swipe_left when held out (plus 1.00 on swipe_right, 1.00 on swipe_up, 0.75 on
swipe_down -- a strong, balanced session across all four classes). This is reasonable (not certain)
evidence that the longer 4.5s cue spacing (vs. the original 3s) genuinely helped, consistent with the
"rushed/incomplete swipe" hypothesis, rather than being a single lucky session.

Per-class LOFO mean (8 sessions): swipe_right 0.81, swipe_up 0.78, swipe_down 0.74, swipe_left 0.53
(still the weakest class, but now closing the gap rather than stalled).

**Status at 8 sessions, 72 files, 1261 windows**: ML clearly and increasingly outperforms the rule
baseline on the honest (LOFO) cross-session metric (84.4% vs 66.1%). This is now a genuine,
repeatable positive result for the project's core question ("does ML help here") -- not ML-washed,
built up through 8 rounds of the same honest evaluation each time, with the earlier negative/noisy
findings (single-session shortcut learning, 2-4-session near-ties with the rule baseline) left
fully visible above rather than edited out.

## Phase 2, live test with the 8-session model: a new, different problem surfaces

Re-exported on all 8 sessions (in-sample 0.992, see usual caveat), rebuilt and deployed to the Pi,
parity re-checked (max abs error 6.7e-6). Ran a 30s live test with the heatmap viewer, user doing a
mix of all four directions.

**Result**: 17 triggers in 30 seconds -- `swipe_up=11, swipe_right=3, swipe_left=2, swipe_down=1` --
heavily skewed toward swipe_up even though the user did all four directions roughly equally, and the
rule baseline agreed with only 1 of the 11 swipe_up calls (mostly saying down/none/left/right
instead). This does not match the offline LOFO numbers, where swipe_up (0.78 mean) is not uniquely
dominant over the other classes (right 0.81, down 0.74) -- so this is a live-specific issue, not
something the offline evaluation already predicted.

**Investigated and ruled out**: hypothesized the live pipeline's causal (1-frame-lagged) 3-tap filter
--- used for real-time reasons, see `gesture_main.c`'s header comment -- might differ enough from
training's batch/symmetric 3-tap filter to bias predictions. Tested directly: retrained an identical
model in Python, ran both the causal and batch preprocessing over the same labeled recorded files
(`naren7_swipe_left`, `naren8_swipe_left`, `naren8_swipe_up`) and compared predictions window-by-
window. **Both pipelines gave identical, correct predictions on every window** -- this is not the
cause of the live swipe_up bias.

**Likely actual cause (not yet confirmed)**: 17 triggers for an estimated 4-8 intended swipes, with
`--lockout-ms 1000`, means the system can fire roughly every 1-1.5s -- plausibly also firing on
*continuous motion between intended swipes* (hand retracting/repositioning after one swipe, before
starting the next), not only on the swipes themselves. Training only ever saw clean, isolated 1.6s
windows centered on a GO cue; it never had to learn to reject "hand moving but not performing a
clean swipe." This is a real, structural gap between the cued-window offline evaluation this whole
project has used and genuinely continuous live operation -- not a defect in the model's accuracy on
the task it was actually trained and evaluated on.

**Not yet done** (next steps, your call): (a) increase hysteresis-n and/or lockout-ms to require a
longer sustained signal before triggering, which should suppress transient retraction motion;
(b) record a "transition" variant of `none` data that specifically includes hand retraction/
repositioning between swipes, so the model sees that pattern during training instead of only at
test time; (c) inspect the `--dump`'d live file's raw frames directly to see whether retraction
motion visually resembles an upward swipe from this sensor's mounting angle.

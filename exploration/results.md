# Occupancy / motion-intensity monitor -- results

Fixed thresholds (not fit per file): `ENERGY_THR=1.5`, `MOTION_THR=0.9 px/frame`.
Same background-subtraction and centroid math as the rule baseline
(`gesture_kit/tools/feasibility.py`) and `gesture_main.c`'s rule classifier,
so this reuses validated code, just at a coarser 3-state granularity
(EMPTY / PRESENT / ACTIVE) instead of 5-way direction classification.

## 1) False positives on the empty scene (ground truth: EMPTY, 600/600 frames)
- **1.33% false-positive rate** (8/600 frames briefly crossed the energy
  threshold from sensor noise) -- no motion ever misclassified as ACTIVE.

## 2) Detection on swipe-file cue windows (ground truth: hand present & swiping)
| file | label | present (any detection) | ACTIVE (motion detected) |
|---|---|---|---|
| swipe_down | swipe_down | 20/20 | 20/20 |
| swipe_left | swipe_left | 20/20 | 18/20 |
| swipe_right | swipe_right | 20/20 | 19/20 |
| swipe_up | swipe_up | 20/20 | 17/20 |

**100% presence detection, ~93% motion (ACTIVE) detection** across all 80
real gesture windows, with a fixed threshold never tuned on these files.

## 3) "none" files: distribution only (no logged ground truth per cue)
The recording hint for "none" files varies per file ("idle / hand resting /
walk past / reach past / wiggle") but which variant was used in which file
wasn't logged, so there's no ground truth to score against. The detector's
ACTIVE-frame counts do vary a lot between the four files (4, 8, 24, 43 out of
645), consistent with some files containing more "walk past / wiggle" motion
than others, which is at least a plausible sanity check (not a validated
accuracy number).

## Why this result is trustworthy where the gesture classifier's wasn't
This threshold is **not learned from any file** -- it's two fixed numbers
applied identically everywhere. There is no file-identity shortcut available
(the detector has no parameters to memorize a file's signature with), so
these numbers reflect the sensor/algorithm's actual behavior across all 9
independently-recorded files, not memorization. Compare to the gesture MLP,
where leave-one-file-out accuracy collapsed to 0% on every swipe class
(RESULTS.md, Phase 2) -- this detector's "cross-file" validity is real
because of how it was built, not because of how it was tested.

## Scope / honesty note
This answers "is someone/something near the sensor and are they moving" --
not "which direction did they swipe". It's a legitimate, independently
useful fallback (an in-cabin presence/attention or walk-by-alert monitor),
and a working one today, but it is not a substitute for the gesture-direction
deliverable, which still needs more recorded sessions per class (see
RESULTS.md's Phase 2 pause note) to be validly trained and evaluated.

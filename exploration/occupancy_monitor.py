"""Thermal presence / motion-intensity monitor -- a side exploration, separate
from the (paused) gesture-direction project. See README.md in this folder.

Three states from a FIXED, not-fit-per-file threshold on the same
background-subtracted signal used by the rule baseline (no training, so no
file-identity shortcut is possible):
  EMPTY   : energy below ENERGY_THR
  PRESENT : energy >= ENERGY_THR, centroid speed < MOTION_THR
  ACTIVE  : energy >= ENERGY_THR, centroid speed >= MOTION_THR

Usage:
  python occupancy_monitor.py ../rec/*.amg
"""
import argparse, glob, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "gesture_kit", "tools"))
import amgio  # noqa: E402  (read-only use of the existing tool)

BG_FRAMES = 8
PIX_THR = 0.7
ENERGY_THR = 1.5       # same MIN_ENERGY as feasibility.py / gesture_main.c
MOTION_THR = 0.9        # px/frame, picked from the calibration printout below
PRE, POST = 2, 14        # matches the recorded cue-window convention


def bg_subtract(px):
    return px - np.median(px[:BG_FRAMES], axis=0)


def per_frame_energy_and_centroid(d):
    """d: (N,8,8) bg-subtracted. Returns energy[N], centroid[N,2] (nan where
    no centroid, i.e. energy below ENERGY_THR)."""
    N = d.shape[0]
    energy = np.zeros(N)
    cx = np.full(N, np.nan); cy = np.full(N, np.nan)
    ys, xs = np.mgrid[0:8, 0:8]
    for t in range(N):
        m = np.clip(d[t] - PIX_THR, 0, None)
        e = m.sum()
        energy[t] = e
        if e >= ENERGY_THR:
            cx[t] = (m * xs).sum() / e
            cy[t] = (m * ys).sum() / e
    return energy, cx, cy


def centroid_speed(cx, cy):
    """px/frame, nan where either endpoint has no centroid."""
    N = len(cx)
    spd = np.full(N, np.nan)
    for t in range(1, N):
        if not (np.isnan(cx[t]) or np.isnan(cx[t - 1])):
            spd[t] = np.hypot(cx[t] - cx[t - 1], cy[t] - cy[t - 1])
    return spd


def classify(energy, speed):
    N = len(energy)
    state = np.full(N, "EMPTY", dtype=object)
    present = energy >= ENERGY_THR
    state[present] = "PRESENT"
    active = present & (speed >= MOTION_THR)
    # treat nan speed (isolated detections) as PRESENT, not ACTIVE
    state[np.where(active == True)] = "ACTIVE"  # noqa: E712
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    files = sorted(set(sum([glob.glob(p) for p in a.files], [])))

    print(f"loaded {len(files)} files\n")

    # ---- calibration printout: energy/speed distributions by file label ---
    print("calibration (median / 90th pct per file):")
    print(f"{'file':<35}{'label':<12}{'n':>6}{'energy_med':>12}{'energy_p90':>12}"
          f"{'speed_med':>11}{'speed_p90':>11}")
    all_rows = []
    for f in files:
        r = amgio.load(f)
        d = bg_subtract(r.px)
        energy, cx, cy = per_frame_energy_and_centroid(d)
        speed = centroid_speed(cx, cy)
        state = classify(energy, speed)
        sp_valid = speed[~np.isnan(speed)]
        print(f"{os.path.basename(f):<35}{r.label:<12}{len(energy):>6}"
              f"{np.median(energy):>12.2f}{np.percentile(energy,90):>12.2f}"
              f"{(np.median(sp_valid) if len(sp_valid) else float('nan')):>11.3f}"
              f"{(np.percentile(sp_valid,90) if len(sp_valid) else float('nan')):>11.3f}")
        all_rows.append((f, r, energy, cx, cy, speed, state))

    # ---- honest, ground-truth-backed checks -------------------------------
    print(f"\nENERGY_THR={ENERGY_THR}  MOTION_THR={MOTION_THR}\n")

    # 1) empty-scene file: ground truth = EMPTY for every frame
    print("1) empty-scene file (ground truth: EMPTY, all frames):")
    for f, r, energy, cx, cy, speed, state in all_rows:
        if r.label != "empty":
            continue
        n = len(state)
        fp = int(np.sum(state != "EMPTY"))
        print(f"   {os.path.basename(f)}: {fp}/{n} frames NOT classified EMPTY "
              f"(false-positive rate {100.0*fp/n:.2f}%)")

    # 2) swipe files' cue windows: ground truth = PRESENT-or-ACTIVE (hand is
    #    there and deliberately swiping)
    print("\n2) swipe-file cue windows (ground truth: PRESENT or ACTIVE):")
    for f, r, energy, cx, cy, speed, state in all_rows:
        if r.label not in ("swipe_left", "swipe_right", "swipe_up", "swipe_down"):
            continue
        hit = total = 0
        active_hit = 0
        for c in r.cue_idx:
            a_, b_ = c - PRE, c + POST
            if a_ < 0 or b_ > len(state):
                continue
            window_states = state[a_:b_]
            total += 1
            if np.any(window_states != "EMPTY"):
                hit += 1
            if np.any(window_states == "ACTIVE"):
                active_hit += 1
        print(f"   {os.path.basename(f):<35} label={r.label:<12} "
              f"detected-present {hit}/{total}  detected-ACTIVE {active_hit}/{total}")

    # 3) "none" files: ground truth is genuinely ambiguous per the recording
    #    hint (idle / hand resting / walk past / reach past / wiggle varies
    #    per file and wasn't logged) -- report the state distribution only,
    #    no accuracy claim.
    print("\n3) 'none' files (ground truth per-cue not logged -- distribution only):")
    for f, r, energy, cx, cy, speed, state in all_rows:
        if r.label != "none":
            continue
        vals, counts = np.unique(state, return_counts=True)
        dist = dict(zip(vals, counts))
        print(f"   {os.path.basename(f):<35} {dist}")


if __name__ == "__main__":
    main()

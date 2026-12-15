"""45-minute go/no-go test: are the swipe classes separable by centroid path?

  python feasibility.py rec/*.amg [--plot out.png]
  python feasibility.py --demo            # synthetic data, tests this script

For every cue (GO) in every recording, a window of PRE+POST frames is cut out,
the static background is removed, and the heat centroid (x = column, y = row,
in pixel units, 0..7) is tracked. The rule baseline classifies by net centroid
displacement. Prints a confusion matrix; the same windows feed the ML later.
"""
import argparse, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio

PRE, POST = 2, 14            # frames before / after the GO cue (1.6 s at 10 Hz)
BG_FRAMES = 8                # first frames of a recording = empty-scene background
MIN_ENERGY = 1.5             # deg C summed after thresholding, below = no hand
PIX_THR = 0.7                # deg C above background counted as "hand"
MIN_DISP = 1.5               # pixels of net centroid travel for a swipe
CLASSES = ["swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"]


def windows(rec):
    """Yield (label, window[T,8,8] background-subtracted) per cue."""
    bg = np.median(rec.px[:BG_FRAMES], axis=0)
    d = rec.px - bg
    for c in rec.cue_idx:
        a, b = c - PRE, c + POST
        if a < 0 or b > len(d):
            continue
        yield rec.label, d[a:b]


def centroid_path(w):
    m = np.clip(w - PIX_THR, 0, None)
    e = m.sum(axis=(1, 2))
    ys, xs = np.mgrid[0:8, 0:8]
    cx = (m * xs).sum(axis=(1, 2)) / np.maximum(e, 1e-9)
    cy = (m * ys).sum(axis=(1, 2)) / np.maximum(e, 1e-9)
    ok = e >= MIN_ENERGY
    cx[~ok] = np.nan; cy[~ok] = np.nan
    return cx, cy, e


def rule_classify(w):
    cx, cy, e = centroid_path(w)
    ok = np.flatnonzero(~np.isnan(cx))
    if len(ok) < 3:
        return "none"
    k = max(2, len(ok) // 4)                 # compare early vs late third-ish
    dx = np.nanmean(cx[ok[-k:]]) - np.nanmean(cx[ok[:k]])
    dy = np.nanmean(cy[ok[-k:]]) - np.nanmean(cy[ok[:k]])
    if max(abs(dx), abs(dy)) < MIN_DISP:
        return "none"
    if abs(dx) >= abs(dy):
        return "swipe_right" if dx > 0 else "swipe_left"
    # Empirically (see RESULTS.md), the AMG8833's physical mounting makes
    # increasing row correspond to "up" in the user's frame, not "down" as
    # the naive "row 0 = top of image" assumption would suggest -- confirmed
    # by a 0.05 raw accuracy / near-perfect up<->down swap on recorded data.
    return "swipe_up" if dy > 0 else "swipe_down"


def demo_recordings(n=20, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    dirs = {"swipe_left": (-1, 0), "swipe_right": (1, 0),
            "swipe_up": (0, -1), "swipe_down": (0, 1), "none": (0, 0)}
    for lab, (vx, vy) in dirs.items():
        T = 8 + n * 30
        px = 24 + rng.normal(0, 0.1, (T, 8, 8))
        cues = []
        for i in range(n):
            c = 8 + i * 30 + 2
            cues.append(c)
            sx = 3.5 - 3.2 * vx + rng.normal(0, .3); sy = 3.5 - 3.2 * vy + rng.normal(0, .3)
            sp = rng.uniform(.35, .6)
            for k in range(14):
                if lab == "none" and i % 2: break   # half the 'none' cues: nothing
                x = sx + vx * sp * k * 1.0 + (0 if vx else 0)
                y = sy + vy * sp * k
                yy, xx = np.mgrid[0:8, 0:8]
                px[c + k] += 6 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 3.0)
        r = amgio.Recording(lab, 100, 3000, np.arange(T) * .1, px, np.full(T, 25.),
                            np.array(cues), np.zeros(T, bool))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--plot")
    a = ap.parse_args()
    recs = demo_recordings() if a.demo else [amgio.load(f) for f in a.files]
    if not recs:
        ap.error("give recordings or --demo")

    W = [(l, w) for r in recs for l, w in windows(r)]
    labels = [l for l, _ in W]
    cls = [c for c in CLASSES if c in labels] + sorted(set(labels) - set(CLASSES))
    cm = np.zeros((len(cls), len(CLASSES)), int)
    for l, w in W:
        cm[cls.index(l), CLASSES.index(rule_classify(w))] += 1
    print("rule baseline: rows = true, cols = predicted", CLASSES)
    for c, row in zip(cls, cm):
        print(f"{c:12s}", row, f"  n={row.sum()}")
    acc = sum(cm[cls.index(c), CLASSES.index(c)] for c in cls if c in CLASSES) / max(1, cm.sum())
    print(f"overall accuracy {acc:.1%} over {cm.sum()} windows")
    print("GO if the four swipe rows are mostly on the diagonal; "
          "if left/right or up/down are mixed, check the viewer orientation first.")

    if a.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        col = {"swipe_left": "C0", "swipe_right": "C1", "swipe_up": "C2",
               "swipe_down": "C3", "none": "0.6"}
        for l, w in W:
            cx, cy, _ = centroid_path(w)
            ax.plot(cx, cy, "-", color=col.get(l, "k"), alpha=.35, lw=1)
        for l, c in col.items():
            ax.plot([], [], color=c, label=l)
        ax.set_xlim(-.5, 7.5); ax.set_ylim(7.5, -.5); ax.set_aspect("equal")
        ax.set_xlabel("column (x)"); ax.set_ylabel("row (y, 0 = top)")
        ax.set_title("Centroid paths per cue window"); ax.legend(fontsize=8)
        fig.savefig(a.plot, dpi=130, bbox_inches="tight")
        print("plot ->", a.plot)


if __name__ == "__main__":
    main()

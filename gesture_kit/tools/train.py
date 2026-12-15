"""Trains and compares gesture classifiers on AMG8833 recordings.

Windows: 16 frames starting 2 frames before the GO cue (PRE=2, POST=14),
background-subtracted with the P1 pipeline from preprocess.py (median of the
first 8 frames of each file, + 3-tap temporal filter) -- P1 was the best
simple stage in the preprocessing ablation.

Input arms:
  raw      -- the 16x64 window, flattened
  fftmag   -- per-pixel temporal rFFT magnitude (Hann + linear detrend over
              the 16 frames), flattened (9 bins x 64 px)
  fftcplx  -- same FFT, real+imag concatenated (9 x 64 x 2)
  fused    -- raw + fftmag concatenated

Model: small MLP (~70k params), trained on 10/25/50/100% of the training
split, 3 seeds each. Augmentation: random time shift (+-2 frames, needs a
wider extraction window), amplitude scaling (0.9-1.1x), Gaussian noise
(std ~ sensor noise, 0.33 degC).

NOTE (honest limitation): only one recording session from one person (naren)
exists. "Held-out session" and "held-out person" splits from the TASK could
not be run -- there is nothing to hold out. The split below is a random
stratified window-level split within the single session (cues are ~3s apart,
windows don't overlap, so this is leak-free at the window level, but it is
NOT a test of cross-session or cross-person generalization).

Usage:
  python train.py rec/*.amg --out results
"""
import argparse, glob, os, sys, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio

PRE, POST = 2, 14                  # the 16-frame window itself
EXT_PRE, EXT_POST = PRE + 2, POST + 2   # wider extraction, for time-shift augmentation
BG_FRAMES = 8
CLASSES = ["swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"]
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
SENSOR_NOISE_STD = 0.33             # degC, measured from the empty-scene file


# ---------------------------------------------------------------------- data
def bg_subtract(px):
    bg = np.median(px[:BG_FRAMES], axis=0)
    return px - bg


def temporal_filter_3tap(d):
    pad = np.concatenate([d[:1], d, d[-1:]], axis=0)
    return (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0


def load_windows(files):
    """Returns list of dicts: label, ext[EXT_PRE+EXT_POST, 8,8] (P1-processed,
    extra margin for shift augmentation), src file.

    NOTE (see RESULTS.md "file-identity shortcut" finding): each class was
    recorded as its own file/session, with cues every 3000ms (30 frames) and
    a 16-frame active window per cue -- the gaps between cues (14 frames) are
    NOT long enough to extract an independent, non-overlapping 16-frame
    "none" window. So a window-level random split cannot fully rule out the
    model using file identity as a shortcut; see lofo_eval() below, which
    holds out whole files instead and is the more trustworthy number.

    --sequence recordings (r.label == amgio.SEQUENCE_LABEL) are different:
    each cue carries its OWN real label (r.cue_class, see amgio.py), because
    the file is a genuine back-to-back sequence of different gestures (e.g.
    left,right,up,down) rather than N repeats of one gesture. This also lets
    us extract a real "transition" window from the midpoint of the gap
    between two consecutive cues -- actual hand-retraction/repositioning
    motion between two different real gestures, labeled "none" -- which no
    single-label recording can ever contain (its own none-cues are either
    motionless or empty-scene, never mid-retraction). See RESULTS.md's live
    deployment findings for why this category was the missing piece.
    """
    out = []
    for f in files:
        r = amgio.load(f)
        d = temporal_filter_3tap(bg_subtract(r.px))

        if r.label == amgio.SEQUENCE_LABEL:
            cues = list(r.cue_idx)
            for i, c in enumerate(cues):
                real_label = amgio.CUE_CLASS_NAMES[int(r.cue_class[c])]
                a, b = c - EXT_PRE, c + EXT_POST
                if a < 0 or b > len(d):
                    continue
                out.append({"label": real_label, "ext": d[a:b].copy(), "src": f})

                if i + 1 < len(cues):
                    nxt = cues[i + 1]
                    gap = nxt - c
                    # only take a transition window if the gap is wide enough
                    # that it doesn't just overlap the two real swipe windows
                    if gap >= PRE + POST + 8:
                        mid = (c + nxt) // 2
                        a2, b2 = mid - EXT_PRE, mid + EXT_POST
                        if a2 >= 0 and b2 <= len(d):
                            out.append({"label": "none", "ext": d[a2:b2].copy(), "src": f})
            continue

        if r.label not in CLASSES:
            continue
        for c in r.cue_idx:
            a, b = c - EXT_PRE, c + EXT_POST
            if a < 0 or b > len(d):
                continue
            out.append({"label": r.label, "ext": d[a:b].copy(), "src": f})
    return out


def base_window(item, shift=0):
    """Extract the core 16-frame window from the extended buffer, optionally
    shifted by `shift` frames (clipped to the extended margin)."""
    s = max(-2, min(2, shift))
    a = (EXT_PRE - PRE) + s
    return item["ext"][a:a + PRE + POST]


# ---------------------------------------------------------------------- features
def fft_features(win):
    """win: (16,8,8) -> (mag[9,64], cplx[9,64,2]) per-pixel temporal rFFT,
    Hann window + linear detrend over the 16-frame axis."""
    T = win.shape[0]
    flat = win.reshape(T, -1)                      # (16, 64)
    t = np.arange(T)
    # linear detrend per pixel
    A = np.stack([t, np.ones(T)], axis=1)
    coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
    trend = A @ coef
    detrended = flat - trend
    hann = np.hanning(T)[:, None]
    windowed = detrended * hann
    spec = np.fft.rfft(windowed, axis=0)            # (9, 64) complex
    mag = np.abs(spec)
    cplx = np.stack([spec.real, spec.imag], axis=-1)  # (9,64,2)
    return mag, cplx


PIX_THR = 0.7       # same constants as feasibility.py's rule baseline
MIN_ENERGY = 1.5


def kinematic_features(win):
    """win: (16,8,8) bg-subtracted+filtered -> ~14 scalar centroid-trajectory
    features (same invariances as the rule baseline: thresholded centroid,
    translation/background invariant, no raw pixel values retained). Tries
    to keep the rule's cross-session robustness while letting a classifier
    learn a better decision boundary than a fixed 2-number threshold."""
    m = np.clip(win - PIX_THR, 0, None)
    e = m.sum(axis=(1, 2))
    ys, xs = np.mgrid[0:8, 0:8]
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (m * xs).sum(axis=(1, 2)) / np.maximum(e, 1e-9)
        cy = (m * ys).sum(axis=(1, 2)) / np.maximum(e, 1e-9)
    ok = e >= MIN_ENERGY
    cx = np.where(ok, cx, np.nan)
    cy = np.where(ok, cy, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return np.zeros(14, dtype=np.float32)
    k = max(1, len(idx) // 4)
    dx = np.nanmean(cx[idx[-k:]]) - np.nanmean(cx[idx[:k]])
    dy = np.nanmean(cy[idx[-k:]]) - np.nanmean(cy[idx[:k]])
    steps_x = np.diff(cx[idx]); steps_y = np.diff(cy[idx])
    step_len = np.sqrt(steps_x ** 2 + steps_y ** 2)
    path_len = float(np.nansum(step_len))
    max_step = float(np.nanmax(step_len)) if len(step_len) else 0.0
    net_disp = float(np.hypot(dx, dy))
    frac_active = float(len(idx)) / len(e)
    feats = np.array([
        dx, dy, net_disp, path_len, max_step, frac_active,
        float(e.mean()), float(e.max()), float(np.nanmean(step_len)) if len(step_len) else 0.0,
        float(cx[idx[0]]), float(cy[idx[0]]), float(cx[idx[-1]]), float(cy[idx[-1]]),
        float(len(idx)),
    ], dtype=np.float32)
    return np.nan_to_num(feats, nan=0.0)


def make_features(win, arm):
    if arm == "raw":
        return win.reshape(-1)
    if arm == "kinemat":
        return kinematic_features(win)
    mag, cplx = fft_features(win)
    if arm == "fftmag":
        return mag.reshape(-1)
    if arm == "fftcplx":
        return cplx.reshape(-1)
    if arm == "fused":
        return np.concatenate([win.reshape(-1), mag.reshape(-1)])
    raise ValueError(arm)


INPUT_DIMS = {"raw": 16 * 64, "fftmag": 9 * 64, "fftcplx": 9 * 64 * 2,
              "fused": 16 * 64 + 9 * 64, "kinemat": 14}


# ---------------------------------------------------------------------- augmentation
def augment_copies(item, n_copies, rng):
    """Yields n_copies augmented 16-frame windows (time shift, amplitude
    scale, noise) from one recorded cue."""
    for _ in range(n_copies):
        shift = int(rng.integers(-2, 3))
        w = base_window(item, shift).copy()
        scale = rng.uniform(0.9, 1.1)
        w = w * scale
        w = w + rng.normal(0, SENSOR_NOISE_STD, size=w.shape)
        yield w


# ---------------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, in_dim, h1, h2, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def hidden_sizes_for(in_dim, target_params=70000, h2=24, n_classes=5):
    # in_dim*h1 + h1*h2 + h2*n_classes (+biases) ~= target
    h1 = max(8, round((target_params - h2 * n_classes) / (in_dim + h2)))
    return h1, h2


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------- train / eval
def build_dataset(items, arm, rng, copies_per_item):
    X, Y = [], []
    for it in items:
        for w in augment_copies(it, copies_per_item, rng):
            X.append(make_features(w, arm))
            Y.append(CLS_IDX[it["label"]])
        X.append(make_features(base_window(it, 0), arm))   # unaugmented copy too
        Y.append(CLS_IDX[it["label"]])
    X = np.stack(X).astype(np.float32)
    Y = np.array(Y, dtype=np.int64)
    return X, Y


def train_one(arm, train_items, test_items, frac, seed, epochs=120, copies=4):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n_take = max(len(CLASSES), round(len(train_items) * frac))
    idx = rng.permutation(len(train_items))[:n_take]
    sub = [train_items[i] for i in idx]

    Xtr, Ytr = build_dataset(sub, arm, rng, copies)
    Xte, Yte = build_dataset(test_items, arm, rng, 0)   # no augmentation at test time

    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    in_dim = Xtr.shape[1]
    if arm == "kinemat":
        h1, h2 = 16, 8   # fixed small net -- 70k-param budget is absurd for 14 inputs
    else:
        h1, h2 = hidden_sizes_for(in_dim)
    model = MLP(in_dim, h1, h2)
    nparams = count_params(model)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr); Ytr_t = torch.from_numpy(Ytr)
    n = Xtr_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            out = model(Xtr_t[b])
            loss = nn.functional.cross_entropy(out, Ytr_t[b])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xte)).argmax(1).numpy()
    acc = (pred == Yte).mean()

    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(Yte, pred):
        cm[t, p] += 1

    return {"arm": arm, "frac": frac, "seed": seed, "acc": float(acc),
            "n_params": nparams, "n_train_real": len(sub),
            "n_train_aug": len(Xtr), "cm": cm.tolist()}


def lofo_eval(items, arm="raw", epochs=120, seed=0):
    """Leave-one-file-out: hold out every window from one file at a time,
    train on the rest, test on the held-out file. Each class lives in its
    own file, so this is the closest thing to a held-out-session test the
    current data allows -- and the honest check for the file-identity
    shortcut described in load_windows()'s docstring (the model cannot use
    "which file is this" since the held-out file was never seen)."""
    files = sorted(set(it["src"] for it in items))
    results = []
    for held_out in files:
        train_items = [it for it in items if it["src"] != held_out]
        test_items = [it for it in items if it["src"] == held_out]
        if not test_items:
            continue
        r = train_one(arm, train_items, test_items, frac=1.0, seed=seed, epochs=epochs)
        r["held_out_file"] = os.path.basename(held_out)
        r["held_out_label"] = test_items[0]["label"]
        results.append(r)
        print(f"  LOFO held-out={r['held_out_file']:35s} label={r['held_out_label']:12s} "
              f"acc={r['acc']:.3f}  (n_test={len(test_items)})")
    return results


def stratified_split(items, test_frac, rng):
    by_cls = {}
    for it in items:
        by_cls.setdefault(it["label"], []).append(it)
    train, test = [], []
    for c, lst in by_cls.items():
        idx = rng.permutation(len(lst))
        n_test = max(1, round(len(lst) * test_frac))
        test += [lst[i] for i in idx[:n_test]]
        train += [lst[i] for i in idx[n_test:]]
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=120)
    a = ap.parse_args()
    files = sorted(set(sum([glob.glob(p) for p in a.files], [])))
    os.makedirs(a.out, exist_ok=True)

    items = load_windows(files)
    print(f"loaded {len(items)} labeled windows from {len(files)} files")
    by_label = {}
    for it in items:
        by_label[it["label"]] = by_label.get(it["label"], 0) + 1
    print("per-class counts:", by_label)

    print("\nNOTE: only one session / one person recorded -- true held-out-"
          "session and held-out-person splits (per TASK) are not possible "
          "with the current data. Using a random stratified window-level "
          "80/20 split within the single session instead. This measures "
          "in-session generalization only.")

    split_rng = np.random.default_rng(0)
    train_items, test_items = stratified_split(items, 0.2, split_rng)
    print(f"train windows: {len(train_items)}  test windows: {len(test_items)}")

    arms = ["raw", "fftmag", "fftcplx", "fused"]
    fracs = [0.10, 0.25, 0.50, 1.00]
    seeds = [0, 1, 2]

    rows = []
    best = None
    for arm in arms:
        for frac in fracs:
            for seed in seeds:
                r = train_one(arm, train_items, test_items, frac, seed, epochs=a.epochs)
                rows.append(r)
                print(f"arm={arm:8s} frac={frac:.2f} seed={seed}  "
                      f"acc={r['acc']:.3f}  params={r['n_params']}  "
                      f"train(real={r['n_train_real']},aug={r['n_train_aug']})")
                if best is None or r["acc"] > best["acc"]:
                    best = r

    # CSV
    csv_path = os.path.join(a.out, "train_results.csv")
    with open(csv_path, "w") as f:
        f.write("arm,frac,seed,acc,n_params,n_train_real,n_train_aug\n")
        for r in rows:
            f.write(f"{r['arm']},{r['frac']},{r['seed']},{r['acc']:.4f},"
                     f"{r['n_params']},{r['n_train_real']},{r['n_train_aug']}\n")

    # markdown summary: mean +- std over seeds, per arm/frac
    md_path = os.path.join(a.out, "train_results.md")
    with open(md_path, "w") as f:
        f.write("# Training results\n\n")
        f.write(f"train windows: {len(train_items)}  test windows: {len(test_items)}\n\n")
        f.write("| arm | frac | mean acc | std acc | params |\n|---|---|---|---|---|\n")
        for arm in arms:
            for frac in fracs:
                accs = [r["acc"] for r in rows if r["arm"] == arm and r["frac"] == frac]
                nparams = next(r["n_params"] for r in rows if r["arm"] == arm and r["frac"] == frac)
                f.write(f"| {arm} | {frac:.2f} | {np.mean(accs):.3f} | {np.std(accs):.3f} | {nparams} |\n")
        f.write(f"\nbest single run: arm={best['arm']} frac={best['frac']} "
                f"seed={best['seed']} acc={best['acc']:.3f}\n")
        f.write("\nconfusion matrix (best run), rows=true cols=pred "
                f"{CLASSES}:\n\n```\n")
        for row in best["cm"]:
            f.write(str(row) + "\n")
        f.write("```\n")

    with open(os.path.join(a.out, "best_run.json"), "w") as f:
        json.dump(best, f, indent=2)

    print(f"\nwrote {csv_path}")
    print(f"wrote {md_path}")
    print(f"best: arm={best['arm']} frac={best['frac']} seed={best['seed']} acc={best['acc']:.3f}")
    print("rule baseline (feasibility.py): 0.531 overall accuracy over 160 windows")

    # ---- leave-one-file-out: the honest generalization check -----------
    print("\nleave-one-file-out (each class lives in its own file; this is "
          "the real test of whether the model learned the gesture, or just "
          "memorized the file's background signature):")
    lofo_rows = lofo_eval(items, arm="raw", epochs=a.epochs)
    lofo_md = os.path.join(a.out, "lofo_results.md")
    with open(lofo_md, "w") as f:
        f.write("# Leave-one-file-out evaluation (arm=raw)\n\n")
        f.write("| held-out file | true label | acc | n_test |\n|---|---|---|---|\n")
        for r in lofo_rows:
            true_idx = CLS_IDX[r["held_out_label"]]
            n_test = sum(r["cm"][true_idx])
            f.write(f"| {r['held_out_file']} | {r['held_out_label']} | {r['acc']:.3f} | {n_test} |\n")
        mean_acc = np.mean([r["acc"] for r in lofo_rows])
        f.write(f"\nmean LOFO accuracy: {mean_acc:.3f}\n")
        f.write(f"in-distribution (window-split) accuracy for comparison: {best['acc']:.3f}\n")
        f.write("\nA large gap between these two numbers is evidence of the "
                "file-identity shortcut described in load_windows(); see "
                "RESULTS.md.\n")
    print(f"wrote {lofo_md}")
    print(f"mean LOFO accuracy: {np.mean([r['acc'] for r in lofo_rows]):.3f}  "
          f"(vs in-distribution {best['acc']:.3f})")


if __name__ == "__main__":
    main()

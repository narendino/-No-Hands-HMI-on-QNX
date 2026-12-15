"""Preprocessing ablation for AMG8833 gesture windows.

Stages:
  P0 raw                 -- cue window, no processing
  P1 background sub      -- minus per-file median of first 8 frames, + 3-tap
                             centered temporal moving-average filter
  P2 P1 + x4 upsample     -- bilinear 8x8 -> 32x32 per frame (x4 each axis)
  P3 P1 + learned denoiser -- tiny Noise2Noise conv net (3x3, 1->8->1 channels),
                             trained on consecutive-frame pairs from ALL
                             recordings (incl. the empty scene), target =
                             the *other* frame of the pair (independent noise
                             assumption lets it learn the shared signal).

Reports sub-pixel centroid jitter (std of frame-to-frame centroid movement)
on the steadiest available "hand present, not swiping" segment, since no
dedicated held-still-hand recording exists (see RESULTS.md for the caveat).

Usage:
  python preprocess.py rec/*.amg
"""
import argparse, glob, os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio

PRE, POST = 2, 14          # matches feasibility.py / TASK's 16-frame window
BG_FRAMES = 8
PIX_THR = 0.7
MIN_ENERGY = 1.5


# ---------------------------------------------------------------------- P0/P1
def bg_subtract(px):
    """px: (N,8,8) raw degC for one file -> (N,8,8) background-subtracted."""
    bg = np.median(px[:BG_FRAMES], axis=0)
    return px - bg


def temporal_filter_3tap(d):
    """Centered 3-tap moving average along axis 0, edges replicated."""
    pad = np.concatenate([d[:1], d, d[-1:]], axis=0)
    return (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0


# ---------------------------------------------------------------------- P2
def upsample4x(frame):
    """Bilinear upsample an (8,8) frame to (32,32), corners map to corners."""
    H, W = frame.shape
    OH, OW = H * 4, W * 4
    ys = np.linspace(0, H - 1, OH)
    xs = np.linspace(0, W - 1, OW)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, H - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0)[:, None]; wx = (xs - x0)[None, :]
    top = frame[y0][:, x0] * (1 - wx) + frame[y0][:, x1] * wx
    bot = frame[y1][:, x0] * (1 - wx) + frame[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def upsample4x_seq(d):
    return np.stack([upsample4x(f) for f in d], axis=0)


# ---------------------------------------------------------------------- P3
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 1, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)       # residual: predict the correction


def train_denoiser(all_px_by_file, epochs=200, lr=1e-3, seed=0):
    """Noise2Noise: input = frame t, target = frame t+1 (same scene, assumed
    ~independent sensor noise). Trained on background-subtracted frames from
    every recording, including the empty scene (pure noise -> learns to
    output ~0 there too)."""
    torch.manual_seed(seed)
    pairs_in, pairs_tgt = [], []
    for d in all_px_by_file:
        if len(d) < 2:
            continue
        pairs_in.append(d[:-1])
        pairs_tgt.append(d[1:])
    X = np.concatenate(pairs_in, axis=0)[:, None, :, :].astype(np.float32)
    Y = np.concatenate(pairs_tgt, axis=0)[:, None, :, :].astype(np.float32)
    X = torch.from_numpy(X); Y = torch.from_numpy(Y)

    net = Denoiser()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = X.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            out = net(X[idx])
            loss = ((out - Y[idx]) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if ep % 50 == 0 or ep == epochs - 1:
            print(f"  [denoiser] epoch {ep:3d}  mse {total / n:.5f}")
    net.eval()
    return net


def apply_denoiser(net, d):
    with torch.no_grad():
        x = torch.from_numpy(d[:, None, :, :].astype(np.float32))
        out = net(x).numpy()[:, 0, :, :]
    return out


# ---------------------------------------------------------------------- windows / jitter
def windows_from_file(path, stage_px):
    """stage_px: (N,H,W) already-processed sequence for this file (same N as
    raw). Yields (label, window[T,H,W]) per cue, T = PRE+POST."""
    r = amgio.load(path)
    for c in r.cue_idx:
        a, b = c - PRE, c + POST
        if a < 0 or b > len(stage_px):
            continue
        yield r.label, stage_px[a:b]


def centroid(frame, pix_thr):
    m = np.clip(frame - pix_thr, 0, None)
    e = m.sum()
    if e < 1e-9:
        return None
    H, W = frame.shape
    ys, xs = np.mgrid[0:H, 0:W]
    return (m * xs).sum() / e, (m * ys).sum() / e


def centroid_jitter(window, pix_thr):
    """std of consecutive-frame centroid displacement, for frames where a
    centroid exists; pix_thr scales with upsampling factor by caller."""
    cs = [centroid(f, pix_thr) for f in window]
    deltas = []
    prev = None
    for c in cs:
        if c is not None and prev is not None:
            deltas.append(np.hypot(c[0] - prev[0], c[1] - prev[1]))
        prev = c if c is not None else prev
    return deltas


def pick_steadiest_none_file(files):
    """Among label=='none' files, pick the one whose cue windows show hand
    presence (energy) with the least centroid movement -- our stand-in for
    "held-still hand" since no dedicated recording exists."""
    best, best_score = None, None
    for f in files:
        r = amgio.load(f)
        if r.label != "none":
            continue
        d = bg_subtract(r.px)
        all_deltas, any_energy = [], False
        for _, w in windows_from_file(f, d):
            e = np.clip(w - PIX_THR, 0, None).sum(axis=(1, 2))
            if e.max() < MIN_ENERGY:
                continue
            any_energy = True
            all_deltas += centroid_jitter(w, PIX_THR)
        if any_energy and all_deltas:
            score = np.median(all_deltas)
            if best_score is None or score < best_score:
                best, best_score = f, score
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--denoiser-epochs", type=int, default=200)
    a = ap.parse_args()
    files = sorted(set(sum([glob.glob(p) for p in a.files], [])))
    if not files:
        print("no files matched", file=sys.stderr); sys.exit(1)

    recs = {f: amgio.load(f) for f in files}
    bgsub = {f: bg_subtract(r.px) for f, r in recs.items()}
    p1 = {f: temporal_filter_3tap(d) for f, d in bgsub.items()}

    print(f"loaded {len(files)} files")
    still_file = pick_steadiest_none_file(files)
    if still_file is None:
        print("WARNING: no 'none' file has a detectable, sufficiently still "
              "hand-present segment; falling back to the first 'none' file.")
        still_file = next(f for f in files if recs[f].label == "none")
    print(f"steadiest-hand stand-in file: {still_file}")

    print("\ntraining P3 denoiser (Noise2Noise on consecutive frames, all "
          "recordings incl. empty scene)...")
    net = train_denoiser(list(bgsub.values()), epochs=a.denoiser_epochs)

    results = {}

    # P0: raw window (no bg subtraction at all)
    raw_seq = {f: r.px for f, r in recs.items()}
    jit = []
    for _, w in windows_from_file(still_file, raw_seq[still_file]):
        jit += centroid_jitter(w, pix_thr=recs[still_file].px[:BG_FRAMES].mean() + PIX_THR)
    results["P0_raw"] = jit

    # P1: bg-sub + temporal filter
    jit = []
    for _, w in windows_from_file(still_file, p1[still_file]):
        jit += centroid_jitter(w, PIX_THR)
    results["P1_bgsub_filt"] = jit

    # P2: P1 + x4 upsample (threshold scales 1:1, bilinear preserves values)
    up = upsample4x_seq(p1[still_file])
    jit = []
    for _, w in windows_from_file(still_file, up):
        jit += centroid_jitter(w, PIX_THR)
    results["P2_upsample4x"] = [j / 4.0 for j in jit]   # back to 8x8 pixel units

    # P3: P1 + learned denoiser
    den = apply_denoiser(net, bgsub[still_file])
    den = temporal_filter_3tap(den)
    jit = []
    for _, w in windows_from_file(still_file, den):
        jit += centroid_jitter(w, PIX_THR)
    results["P3_denoised"] = jit

    print("\nsub-pixel centroid jitter (std of consecutive-frame centroid "
          f"displacement, pixel units, on stand-in file {os.path.basename(still_file)}):")
    print(f"{'stage':<18}{'n':>6}{'mean':>10}{'std':>10}")
    for name, j in results.items():
        j = np.array(j)
        print(f"{name:<18}{len(j):>6}{j.mean():>10.4f}{j.std():>10.4f}")

    print("\nNOTE: no dedicated held-still-hand recording exists in this "
          "session; jitter is measured on the 'none' file with the least "
          "centroid movement among hand-present windows, as a stand-in. "
          "This should be re-measured once a deliberate still-hand clip is "
          "recorded.")


if __name__ == "__main__":
    main()

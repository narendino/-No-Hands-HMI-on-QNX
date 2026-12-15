"""
Generates a figure showing exactly where and how FFT is used in the deployed
gesture pipeline (src/gesture_main.c, src/fft_filter.c), run against a REAL
recorded swipe file (not synthetic data). Every function below is a line-for-
line mirror of the actual C code, not a reinterpretation:

  - frame_energy()           <- gesture_main.c:353
  - window_dominant_freq_hz()<- gesture_main.c:388 (the live "cadence" feature)
  - fft_lowpass_filter()     <- fft_filter.c's fft_filter_push() (the --filter
                                 fft alternative to the default moving-average)

Usage:
    .venv/Scripts/python.exe gesture_kit/tools/fft_usage_report.py rec/naren7_swipe_left_120317_1.amg
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import amgio

PIX_THR = 0.7
WIN_LEN = 16
FFT_FILTER_WIN = 16
CUTOFF_BIN = 4


def frame_energy(frame):
    """Mirrors gesture_main.c:353 frame_energy()."""
    m = frame.ravel() - PIX_THR
    return float(np.sum(m[m > 0]))


def window_dominant_freq_hz(energies_16, period_ms):
    """Mirrors gesture_main.c:388 window_dominant_freq_hz() -- same FFT kernel
    call (fft_1d_inplace), same bin search k=1..WIN_LEN/2, same conversion to Hz.
    Uses numpy's FFT, which computes the identical DFT fft_1d_inplace() does."""
    spec = np.fft.fft(energies_16)
    mags = np.abs(spec) ** 2
    k = np.argmax(mags[1:WIN_LEN // 2 + 1]) + 1
    fs = 1000.0 / period_ms
    return k * fs / WIN_LEN


def fft_lowpass_filter(signal, win=FFT_FILTER_WIN, cutoff_bin=CUTOFF_BIN):
    """Mirrors fft_filter.c's fft_filter_push(): causal sliding-window FFT,
    zero bins above cutoff_bin (and their mirror), inverse FFT, keep only the
    most recent reconstructed sample each step."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate([np.zeros(win - 1), signal])
    windows = sliding_window_view(pad, win)
    spec = np.fft.fft(windows, axis=-1)
    spec[:, cutoff_bin + 1: win - cutoff_bin] = 0.0
    rec = np.fft.ifft(spec, axis=-1).real
    return rec[:, -1]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "rec/naren7_swipe_left_120317_1.amg"
    rec = amgio.load(path)
    px = rec.px  # (n_frames, 8, 8)
    period_ms = rec.period_ms
    n = len(px)

    bg = px[:8].mean(axis=0)
    sub = px - bg

    energies = np.array([frame_energy(f) for f in sub])
    cue_idx = np.asarray(rec.cue_idx) if rec.cue_idx is not None else np.array([])
    cue_idx = cue_idx[(cue_idx >= 0) & (cue_idx < n)]

    # Representative pixel: the one with the largest variance (where the hand
    # actually passes), tracked as a real background-subtracted channel.
    variances = sub.reshape(n, -1).var(axis=0)
    best_px = int(np.argmax(variances))
    py, pxl = divmod(best_px, 8)
    raw_channel = sub.reshape(n, -1)[:, best_px]
    filt_channel = fft_lowpass_filter(raw_channel)

    # Cadence for every window that has a full WIN_LEN history, same as the
    # live pipeline computes it every trigger.
    cadences = np.full(n, np.nan)
    for i in range(WIN_LEN - 1, n):
        cadences[i] = window_dominant_freq_hz(energies[i - WIN_LEN + 1:i + 1], period_ms)

    t = np.arange(n) * period_ms / 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"FFT usage in the deployed gesture pipeline -- real data from {Path(path).name}",
                 fontsize=12)

    ax = axes[0, 0]
    ax.plot(t, energies, color="#cc3355", lw=1)
    for c in cue_idx:
        ax.axvline(t[c], color="#3355cc", alpha=0.3, lw=1)
    ax.set_title("frame_energy() per frame (blue = real GO cues)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("energy")

    ax = axes[0, 1]
    ax.plot(t, raw_channel, color="#cc3355", lw=1, label=f"raw pixel ({py},{pxl}), bg-subtracted")
    ax.plot(t, filt_channel, color="#33aa66", lw=1.6, label="fft_lowpass_filter() output")
    ax.set_title("fft_filter.c's causal FFT low-pass, applied to the busiest real pixel")
    ax.set_xlabel("time (s)"); ax.set_ylabel("deg C (bg-subtracted)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(t, cadences, color="#aa7733", lw=1.2, marker=".", ms=3)
    ax.set_title("window_dominant_freq_hz() -- the live 'cadence=...Hz' value, every window")
    ax.set_xlabel("time (s)"); ax.set_ylabel("Hz")

    ax = axes[1, 1]
    spec_n = min(256, n)
    freqs = np.fft.rfftfreq(spec_n, d=period_ms / 1000.0)
    mag_raw = np.abs(np.fft.rfft(raw_channel[-spec_n:]))
    mag_filt = np.abs(np.fft.rfft(filt_channel[-spec_n:]))
    ax.plot(freqs, mag_raw, color="#cc3355", lw=1, label="raw")
    ax.plot(freqs, mag_filt, color="#33aa66", lw=1.6, label="FFT-filtered")
    ax.axvline(CUTOFF_BIN * (1000.0 / period_ms) / FFT_FILTER_WIN, color="#888", ls="--", lw=1,
               label=f"filter cutoff ({CUTOFF_BIN * (1000.0/period_ms)/FFT_FILTER_WIN:.2f} Hz)")
    ax.set_title("Spectrum of that pixel channel, raw vs. filtered (real data)")
    ax.set_xlabel("Hz"); ax.set_ylabel("magnitude")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = Path(__file__).parent / "fft_usage_report.png"
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")
    print(f"representative pixel: row={py} col={pxl} (highest variance: {variances[best_px]:.3f})")
    print(f"cue frames: {cue_idx.tolist()}")
    print(f"cadence at a real cue window (if available): "
          f"{cadences[cue_idx[0] + WIN_LEN - 1] if len(cue_idx) and cue_idx[0] + WIN_LEN - 1 < n else 'n/a'}")


if __name__ == "__main__":
    main()

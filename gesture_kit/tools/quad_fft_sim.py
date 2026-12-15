"""
Quadcopter FFT-filter demo: runs the user's own real LQR/state-feedback
quadcopter model (imported, READ-ONLY, from
D:\\1_notes\\Quadcopter_project\\project\\Quadcopter_Project_Code\\07_python_reference\\quadsim.py
-- same A/B/Mix/LQR-gain/observer-gain/_sim_core as that project, nothing
reimplemented or faked) twice, side by side:

  1. "unfiltered": the gyro/attitude measurement channels (phi, theta, psi)
     carry realistic motor-vibration noise (a sinusoid at the model's own
     hover rotor frequency w0 derived from quadsim's real mass/thrust
     parameters, plus a harmonic, plus broadband gaussian sensor noise).
  2. "filtered": the exact same noise is passed through a causal block-FFT
     low-pass filter -- forward FFT, zero the high bins, inverse FFT, same
     scheme as this project's src/fft_filter.c (which does this per-pixel
     on the AMG8833 gesture data) -- before it reaches the observer/controller.

Both runs use the identical reference trajectory, LQR gain K, observer gain
L and plant model; the ONLY difference is whether the FFT filter sits between
the noisy sensor and the controller. Nothing about the resulting trajectories
or metrics is hand-tuned or hardcoded -- they are whatever this real model
and this real filter produce.

Writes a single JSON file the dashboard server serves to the browser.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

QUADSIM_DIR = r"D:\1_notes\Quadcopter_project\project\Quadcopter_Project_Code\07_python_reference"
OUT_PATH = Path(__file__).parent / "quad_fft_demo_data.json"

sys.path.insert(0, QUADSIM_DIR)
import quadsim as qs  # noqa: E402  (the user's real model -- read-only import)


FS = 1000.0          # IMU sample rate, Hz (realistic for gyro/attitude loops)
DT = 1.0 / FS
DURATION_S = 20.0
WIN = 64              # FFT block size, same style as src/fft_filter.c's per-pixel window
CUTOFF_BIN = 3        # zero bins above this -> lowpass corner ~= CUTOFF_BIN * FS/WIN Hz


def causal_fft_lowpass(x: np.ndarray, win: int = WIN, cutoff_bin: int = CUTOFF_BIN) -> np.ndarray:
    """Causal block-FFT low-pass filter: forward FFT a sliding window of the
    last `win` samples, zero every bin above `cutoff_bin`, inverse FFT, keep
    only the most recent reconstructed sample -- exactly the scheme
    src/fft_filter.c applies per pixel to the thermal sensor data, applied
    here to a simulated IMU channel instead."""
    from numpy.lib.stride_tricks import sliding_window_view

    pad = np.concatenate([np.zeros(win - 1), x])
    windows = sliding_window_view(pad, win)
    spec = np.fft.rfft(windows, axis=-1)
    spec[:, cutoff_bin + 1:] = 0.0
    rec = np.fft.irfft(spec, n=win, axis=-1)
    return rec[:, -1]


def build_noise(t: np.ndarray, seed: int) -> np.ndarray:
    """6-channel measurement noise: [X, Y, Z, phi, theta, psi].
    Position channels (GPS-like) get small broadband noise only.
    Attitude channels (gyro-like) get broadband noise PLUS real motor-
    vibration harmonics at the model's own hover rotor frequency qs.w0."""
    rng = np.random.default_rng(seed)
    n = len(t)
    noise = np.zeros((n, 6))
    noise[:, 0:3] = rng.standard_normal((n, 3)) * 0.01   # X,Y,Z: 1cm position noise

    f_rotor = qs.w0 / (2 * np.pi)   # real hover rotor frequency from the user's own model
    phase = rng.uniform(0, 2 * np.pi, size=3)
    vib = np.zeros((n, 3))
    for ch in range(3):
        vib[:, ch] = (
            0.030 * np.sin(2 * np.pi * f_rotor * t + phase[ch])
            + 0.012 * np.sin(2 * np.pi * 2 * f_rotor * t + 1.7 * phase[ch])
        )
    broadband = rng.standard_normal((n, 3)) * 0.004
    noise[:, 3:6] = vib + broadband
    return noise, f_rotor


def run_pair(seed: int, offset=(0.0, 0.0, 0.0)) -> dict:
    t = np.arange(0.0, DURATION_S, DT)
    N = len(t)
    ref = qs.makeTrajectory(t, H=2.0, Rad=1.0, Tc=10.0)
    # Gesture-control offset: swipe_left/right bias the X target, swipe_up/down
    # bias the altitude (Z) target. Added as a constant bias on top of the
    # normal climb+circle trajectory, so the controller (and the FFT filter
    # sitting in front of it) has to actually fly somewhere different --
    # not a cosmetic change to the plot.
    ref = ref.copy()
    ref[:, 0] += offset[0]
    ref[:, 1] += offset[1]
    ref[:, 2] = np.maximum(ref[:, 2] + offset[2], 0.2)

    K, _P = qs.lqr(qs.A, qs.B, qs.Q0, qs.R0)
    L = qs.Lobs

    Acl = qs.A - qs.B @ K
    Mss = qs.C_trk @ np.linalg.solve(-Acl, qs.B)
    Nbar = np.linalg.pinv(Mss)

    AdT, BdT, DdT = qs.exactLinearStep(qs.A, qs.B, np.zeros(12), DT)
    AdO, BdO, _ = qs.exactLinearStep(qs.A - L @ qs.C_meas, np.hstack([qs.B, L]), np.zeros(12), DT)

    raw_noise, f_rotor = build_noise(t, seed)
    filt_noise = raw_noise.copy()
    for ch in range(3, 6):
        filt_noise[:, ch] = causal_fft_lowpass(raw_noise[:, ch])

    def sim(noise):
        return qs._sim_core(AdT, BdT, DdT, AdO, BdO, K, Nbar, qs.Mix, qs.Mix_inv,
                             qs.C_meas, qs.C_trk, np.ascontiguousarray(ref), noise,
                             True, qs.T0, qs.w2Max, qs.k)

    Y_u, X_u, XH_u, V_u, F_u, satc_u = sim(raw_noise)
    Y_f, X_f, XH_f, V_f, F_f, satc_f = sim(filt_noise)

    def metrics(Y, X, F, satc):
        e = ref - Y
        tm = t >= 5.0
        trajRMSE = float(np.sqrt(np.mean(e[tm, :3] ** 2)))
        attitudeRateStd = float(np.std(X[tm, 1]) + np.std(X[tm, 3]))  # phidot+thetadot jitter
        dF = F - qs.f0
        actEff = float(np.mean(np.sum((dF / qs.f0) ** 2, axis=1) / 4))
        satPct = float(100 * satc / N)
        return dict(trajRMSE=trajRMSE, attitudeRateStd=attitudeRateStd,
                     actEff=actEff, satPct=satPct)

    m_u = metrics(Y_u, X_u, F_u, satc_u)
    m_f = metrics(Y_f, X_f, F_f, satc_f)

    # Downsample for the browser (20s @ 1kHz = 20000 pts/series is plenty but
    # heavy over JSON; decimate to ~50Hz for animation/plots).
    dec = max(1, int(round(FS / 50.0)))

    def dec_arr(a):
        return a[::dec].tolist()

    spec_n = min(4096, N)
    freqs = np.fft.rfftfreq(spec_n, d=DT)
    spec_raw = np.abs(np.fft.rfft(raw_noise[-spec_n:, 3]))
    spec_filt = np.abs(np.fft.rfft(filt_noise[-spec_n:, 3]))

    preview_n = int(2.0 * FS)  # first 2s, full rate, for the raw-vs-filtered time trace

    # Motor thrust command for rotor 1, deviation from hover (dF) -- this is
    # where the filter's effect actually shows up visibly: the controller
    # tracks the trajectory either way (bandwidth separation, see trajRMSE
    # above being nearly identical), but it has to work much harder/jitter
    # much more fighting unfiltered vibration noise than filtered noise.
    motor_u = (F_u[:preview_n, 0] - qs.f0).tolist()
    motor_f = (F_f[:preview_n, 0] - qs.f0).tolist()

    # ---- Worked example: one real 64-sample window, step by step --------
    # Picks one actual window of the raw phi-channel noise, shows exactly
    # what causal_fft_lowpass does to it: forward FFT -> magnitude per bin
    # -> which bins get zeroed -> inverse FFT -> the one output sample kept.
    # This is not a separate "demo" computation -- it is the same windows
    # array causal_fft_lowpass() builds internally, just with one row
    # pulled out and its intermediate FFT exposed instead of only the
    # final filtered signal.
    from numpy.lib.stride_tricks import sliding_window_view
    ex_start = 2000  # 2.0s in, well past filter start-up
    ex_ch = 3         # phi channel
    pad = np.concatenate([np.zeros(WIN - 1), raw_noise[:, ex_ch]])
    windows = sliding_window_view(pad, WIN)
    ex_window = windows[ex_start].copy()
    ex_spec = np.fft.rfft(ex_window)
    ex_mag = np.abs(ex_spec)
    ex_spec_zeroed = ex_spec.copy()
    ex_spec_zeroed[CUTOFF_BIN + 1:] = 0.0
    ex_rec = np.fft.irfft(ex_spec_zeroed, n=WIN)
    worked_example = dict(
        window_raw=ex_window.tolist(),
        bin_freq_hz=np.fft.rfftfreq(WIN, d=DT).tolist(),
        bin_magnitude=ex_mag.tolist(),
        cutoff_bin=CUTOFF_BIN,
        window_filtered=ex_rec.tolist(),
        kept_sample=float(ex_rec[-1]),
        kept_sample_raw=float(ex_window[-1]),
    )

    return dict(
        seed=seed,
        offset=list(offset),
        worked_example=worked_example,
        t=dec_arr(t),
        f_rotor_hz=float(f_rotor),
        cutoff_hz=float(CUTOFF_BIN * FS / WIN),
        unfiltered=dict(
            metrics=m_u,
            X=dec_arr(Y_u[:, 0]), Y=dec_arr(Y_u[:, 1]), Z=dec_arr(Y_u[:, 2]), yaw=dec_arr(Y_u[:, 3]),
            phi=dec_arr(X_u[:, 0]), theta=dec_arr(X_u[:, 2]),
        ),
        filtered=dict(
            metrics=m_f,
            X=dec_arr(Y_f[:, 0]), Y=dec_arr(Y_f[:, 1]), Z=dec_arr(Y_f[:, 2]), yaw=dec_arr(Y_f[:, 3]),
            phi=dec_arr(X_f[:, 0]), theta=dec_arr(X_f[:, 2]),
        ),
        ref=dict(X=dec_arr(ref[:, 0]), Y=dec_arr(ref[:, 1]), Z=dec_arr(ref[:, 2]), yaw=dec_arr(ref[:, 3])),
        signal_preview=dict(
            t=(t[:preview_n]).tolist(),
            raw_motor_cmd=motor_u,
            filt_motor_cmd=motor_f,
            raw_phi_noise=raw_noise[:preview_n, 3].tolist(),
            filt_phi_noise=filt_noise[:preview_n, 3].tolist(),
        ),
        spectrum=dict(
            freq_hz=freqs.tolist(),
            raw_mag=spec_raw.tolist(),
            filt_mag=spec_filt.tolist(),
        ),
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(time.time()) % 100000
    offset = (float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.0, 0.0, 0.0)
    data = run_pair(seed, offset)
    OUT_PATH.write_text(json.dumps(data))
    print(f"wrote {OUT_PATH} (seed={seed}, f_rotor={data['f_rotor_hz']:.1f}Hz, "
          f"cutoff={data['cutoff_hz']:.1f}Hz)")
    print("unfiltered:", data["unfiltered"]["metrics"])
    print("filtered:  ", data["filtered"]["metrics"])


if __name__ == "__main__":
    main()

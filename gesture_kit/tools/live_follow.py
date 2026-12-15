"""Live-follow GUI: while amg_record is writing a file on the Pi, this
periodically scp's the growing file down and shows its newest frames as an
updating heatmap. Does NOT open the sensor itself -- amg_record on the Pi
stays the only process touching /dev/i2c1, so there's no I2C contention risk.
Meant to run side-by-side with record_session.ps1's ssh recording command.

  python live_follow.py --remote qnxuser@10.0.0.1:/tmp/naren3_swipe_left_..._1.amg --interval 0.3
"""
import argparse, os, subprocess, sys, tempfile, time

os.environ.setdefault("SSH_ASKPASS", r"C:\Users\naren\askpass.bat")
os.environ["SSH_ASKPASS_REQUIRE"] = "force"
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio
from thermal_viz import bilinear_upsample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True, help="user@host:/path/to/file.amg")
    ap.add_argument("--interval", type=float, default=0.3, help="seconds between scp polls")
    ap.add_argument("--upsample", type=int, default=16)
    a = ap.parse_args()

    local = os.path.join(tempfile.gettempdir(), "live_follow_" + os.path.basename(a.remote.split(":")[-1]))

    fig, ax = plt.subplots(figsize=(5.5, 6))
    plt.subplots_adjust(bottom=0.05, top=0.88)
    blank = np.zeros((8, 8))
    im = ax.imshow(bilinear_upsample(blank, a.upsample), cmap="inferno", vmin=24, vmax=34,
                   interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    title = ax.set_title("waiting for data...")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("deg C")

    state = {"last_n": -1, "vmin": 24.0, "vmax": 34.0}

    def poll():
        r = subprocess.run(["scp", "-q", "-o", "StrictHostKeyChecking=no",
                            "-o", "UserKnownHostsFile=/dev/null",
                            "-o", "GlobalKnownHostsFile=/dev/null",
                            a.remote, local], capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=10)
        if r.returncode == 0 and os.path.exists(local):
            try:
                rec = amgio.load(local)
                n = rec.px.shape[0]
                if n > 0 and n != state["last_n"]:
                    state["last_n"] = n
                    frame = rec.px[-1]
                    vmin, vmax = float(rec.px.min()), float(rec.px.max())
                    if vmax > vmin:
                        im.set_clim(vmin, vmax)
                    im.set_data(bilinear_upsample(frame, a.upsample))
                    is_cue = (n - 1) in set(int(c) for c in rec.cue_idx)
                    title.set_text(f"{rec.label}  frame {n-1}  t={rec.t[-1]:.1f}s"
                                    + ("  >>> GO <<<" if is_cue else ""))
                    title.set_color("red" if is_cue else "black")
                    fig.canvas.draw_idle()
            except Exception:
                pass   # mid-write torn file; amgio already drops the torn tail record, so this is rare
        if fig.canvas.manager is not None:   # window may have just been closed
            fig.canvas.manager.window.after(int(a.interval * 1000), poll)

    fig.canvas.manager.window.after(int(a.interval * 1000), poll)
    plt.show()


if __name__ == "__main__":
    main()

"""
Live heatmap viewer WITH the gesture classifier's output overlaid on top.
Launches gesture_live itself on the Pi (so it owns /dev/i2c1), reads its
stdout for GESTURE= lines in a background thread, and separately scp-polls
its --dump file (same technique as live_follow.py) to show the live heatmap.
One process, one window: heatmap + big colored gesture-label text that
flashes on every trigger, so you can see the swipe and the classification
result side by side without a browser/dashboard in the loop.

  .venv/Scripts/python.exe gesture_kit/tools/live_gesture_view.py
"""
import argparse, os, re, subprocess, sys, tempfile, threading, time

os.environ.setdefault("SSH_ASKPASS", r"C:\Users\naren\AppData\Local\Temp\claude\s\689775349471\scratchpad\askpass_helper.bat")
os.environ["SSH_ASKPASS_REQUIRE"] = "force"
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio
from thermal_viz import bilinear_upsample

PI_HOST = "qnxuser@10.0.0.1"
REMOTE_DUMP = "/tmp/live_gesture_view.amg"
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "GlobalKnownHostsFile=/dev/null"]
GESTURE_RE = re.compile(
    r"GESTURE=(\S+)\s+prob=([\d.]+)\s+rule=(\S+)\s+latency=([\d.]+)ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lockout-ms", type=int, default=2500)
    ap.add_argument("--upsample", type=int, default=16)
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--trigger", choices=["ml", "rule", "ensemble"], default="ml")
    ap.add_argument("--filter", choices=["movavg", "fft"], default="movavg")
    a = ap.parse_args()

    local = os.path.join(tempfile.gettempdir(), "live_gesture_view.amg")

    cmd = ["ssh", "-t"] + SSH_OPTS + [PI_HOST,
           f"/tmp/gesture_live --i2c /dev/i2c1 --addr 0x69 --lockout-ms {a.lockout_ms} "
           f"--duration-s 0 --dump {REMOTE_DUMP} --trigger {a.trigger} --filter {a.filter}"]
    print("[live_gesture_view] starting on the Pi:")
    print("  " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)

    latest = {"label": None, "prob": 0.0, "rule": None, "t": 0.0}
    lock = threading.Lock()

    def reader():
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            print("[pi]", line)
            m = GESTURE_RE.search(line)
            if m:
                with lock:
                    latest["label"] = m.group(1)
                    latest["prob"] = float(m.group(2))
                    latest["rule"] = m.group(3)
                    latest["t"] = time.time()

    threading.Thread(target=reader, daemon=True).start()

    fig, ax = plt.subplots(figsize=(6, 7))
    plt.subplots_adjust(bottom=0.05, top=0.80)
    blank = np.zeros((8, 8))
    im = ax.imshow(bilinear_upsample(blank, a.upsample), cmap="inferno", vmin=24, vmax=34,
                   interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    subtitle = ax.set_title("waiting for data...", fontsize=11, color="#888", pad=10)
    gesture_text = fig.text(0.5, 0.93, "---", ha="center", va="center",
                             fontsize=36, fontweight="bold", color="#444")
    sub_text = fig.text(0.5, 0.87, "", ha="center", va="center", fontsize=11, color="#888")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("deg C")

    state = {"last_n": -1}

    def poll():
        try:
            subprocess.run(["scp", "-q"] + SSH_OPTS + [f"{PI_HOST}:{REMOTE_DUMP}", local],
                            capture_output=True, stdin=subprocess.DEVNULL, timeout=3)
            rec = amgio.load(local)
            n = rec.px.shape[0]
            if n > 0 and n != state["last_n"]:
                state["last_n"] = n
                frame = rec.px[-1]
                vmin, vmax = float(rec.px.min()), float(rec.px.max())
                if vmax > vmin:
                    im.set_clim(vmin, vmax)
                im.set_data(bilinear_upsample(frame, a.upsample))
                subtitle.set_text(f"frame {n - 1}   t={rec.t[-1]:.1f}s")
        except Exception:
            pass

        with lock:
            label, prob, rule, ts = latest["label"], latest["prob"], latest["rule"], latest["t"]
        if label is not None:
            age = time.time() - ts
            if age < 1.2:   # flash bright for ~1.2s after each trigger, then fade to grey
                gesture_text.set_text(label.replace("swipe_", "").replace("_", " ").upper())
                gesture_text.set_color("#2aa6ff")
                sub_text.set_text(f"prob={prob:.2f}   rule said: {rule}")
            else:
                gesture_text.set_color("#555")
                sub_text.set_text(f"prob={prob:.2f}   rule said: {rule}")

        fig.canvas.draw_idle()
        if fig.canvas.manager is not None:
            fig.canvas.manager.window.after(int(a.interval * 1000), poll)

    fig.canvas.manager.window.after(int(a.interval * 1000), poll)
    try:
        plt.show()
    finally:
        print("[live_gesture_view] closing -- stopping remote gesture_live")
        proc.terminate()
        subprocess.run(["ssh"] + SSH_OPTS + [PI_HOST, "slay -f gesture_live"],
                        stdin=subprocess.DEVNULL, capture_output=True, timeout=5)


if __name__ == "__main__":
    main()

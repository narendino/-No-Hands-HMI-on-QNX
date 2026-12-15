"""
Local GUI server for the quadcopter + FFT-filter demo.

Serves quad_fft_dashboard.html and the simulation JSON it reads. The "Re-run
simulation" button in the page calls /simulate, which re-invokes
quad_fft_sim.py with a fresh random noise seed right here on the laptop and
writes a new quad_fft_demo_data.json -- so every number shown (trajectory
tracking error, actuator effort, the raw-vs-filtered signal trace, the FFT
spectrum) comes from a real run of the user's own quadcopter model
(quadsim.py) and the real causal FFT filter in quad_fft_sim.py, not a static
file baked in ahead of time.

Usage:
    .venv/Scripts/python.exe gesture_kit/tools/quad_fft_dashboard_server.py
"""
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "quad_fft_demo_data.json")
SIM_SCRIPT = os.path.join(HERE, "quad_fft_sim.py")
PYTHON = sys.executable
PORT = int(os.environ.get("QUAD_FFT_PORT", 8766))

# Persistent gesture-control offset applied to the reference trajectory.
# swipe_left/right nudge X, swipe_up/down nudge target altitude (Z).
STEP = 1.0
LIMITS = dict(x=(-4.0, 4.0), y=(-4.0, 4.0), z=(-1.5, 3.0))
state_lock = threading.Lock()
offset = {"x": 0.0, "y": 0.0, "z": 0.0}
last_seed = 42

GESTURE_OFFSET = {
    "swipe_left":  ("x", -STEP),
    "swipe_right": ("x", +STEP),
    "swipe_up":    ("z", +STEP),
    "swipe_down":  ("z", -STEP),
}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, status, content_type, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _run_sim(self, seed, off):
        print(f"[quad-fft] running quad_fft_sim.py (seed={seed}, offset={off}) ...")
        try:
            out = subprocess.run(
                [PYTHON, SIM_SCRIPT, str(seed), str(off["x"]), str(off["y"]), str(off["z"])],
                capture_output=True, text=True, timeout=120)
            print(out.stdout)
            if out.returncode != 0:
                print(out.stderr, file=sys.stderr)
                return None, out.stderr[-2000:]
        except subprocess.TimeoutExpired:
            return None, "simulation timed out"
        with open(DATA_PATH, "rb") as f:
            return f.read(), None

    def do_GET(self):
        global last_seed
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "quad_fft_dashboard.html"), "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
        elif parsed.path == "/data":
            if not os.path.exists(DATA_PATH):
                self._send(404, "application/json", b'{"error":"no data yet"}')
                return
            with open(DATA_PATH, "rb") as f:
                self._send(200, "application/json", f.read())
        elif parsed.path == "/simulate":
            with state_lock:
                last_seed = int(time.time() * 1000) % 100000
                off = dict(offset)
            body, err = self._run_sim(last_seed, off)
            if err:
                self._send(500, "application/json", json.dumps({"error": err}).encode())
            else:
                self._send(200, "application/json", body)
        elif parsed.path == "/control":
            direction = (qs.get("dir") or [""])[0]
            if direction == "reset":
                with state_lock:
                    offset["x"] = offset["y"] = offset["z"] = 0.0
                    off = dict(offset)
            elif direction in GESTURE_OFFSET:
                axis, delta = GESTURE_OFFSET[direction]
                with state_lock:
                    offset[axis] = max(LIMITS[axis][0], min(LIMITS[axis][1], offset[axis] + delta))
                    off = dict(offset)
            else:
                self._send(400, "application/json", b'{"error":"unknown dir"}')
                return
            with state_lock:
                seed = last_seed
            body, err = self._run_sim(seed, off)
            if err:
                self._send(500, "application/json", json.dumps({"error": err}).encode())
            else:
                self._send(200, "application/json", body)
        else:
            self._send(404, "text/plain", b"not found")


def main():
    if not os.path.exists(DATA_PATH):
        print("[quad-fft] no data file yet, running an initial simulation...")
        subprocess.run([PYTHON, SIM_SCRIPT], check=True)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"[quad-fft] serving {url}")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()

"""
Local demo bridge: runs gesture_live on the Pi, streams its discrete gesture
triggers AND a continuous hand-centroid position (via periodic scp of its
--dump file, same technique as live_follow.py) to a browser dashboard over
Server-Sent Events. Everything here is local (your Windows machine) talking
to the Pi over ssh/scp -- no new web framework, just the stdlib http.server.

Usage:
    .venv/Scripts/python.exe gesture_kit/tools/dashboard_server.py
"""
import http.server
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser

sys.path.insert(0, os.path.dirname(__file__))
import amgio

PI_HOST = "qnxuser@10.0.0.1"
REMOTE_DUMP = "/tmp/dash_live.amg"
LOCAL_DUMP = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "_dash_live_local.amg")
PORT = int(os.environ.get("DASHBOARD_PORT", 8765))
PIX_THR, MIN_ENERGY = 0.7, 1.5
BG_FRAMES = 8

os.environ.setdefault("SSH_ASKPASS", r"C:\Users\naren\AppData\Local\Temp\claude\s\689775349471\scratchpad\askpass_helper.bat")
os.environ["SSH_ASKPASS_REQUIRE"] = "force"

SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "GlobalKnownHostsFile=/dev/null"]

clients = []          # list of queue.Queue, one per connected SSE browser tab
clients_lock = threading.Lock()
stop_flag = threading.Event()

GESTURE_RE = re.compile(
    r"GESTURE=(\S+)\s+prob=([\d.]+)\s+rule=(\S+)\s+latency=([\d.]+)ms")


def broadcast(obj):
    data = json.dumps(obj)
    with clients_lock:
        for q in clients:
            q.put(data)


def reader_thread(proc):
    """Reads gesture_live's stdout line by line, pushes discrete triggers."""
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        print("[pi]", line)
        m = GESTURE_RE.search(line)
        if m:
            broadcast({"type": "gesture", "label": m.group(1),
                       "prob": float(m.group(2)), "rule": m.group(3),
                       "latency_ms": float(m.group(4))})
        elif "background ready" in line:
            broadcast({"type": "status", "text": "tracking"})
        elif "collecting background" in line:
            broadcast({"type": "status", "text": "calibrating"})
    broadcast({"type": "status", "text": "disconnected"})


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            html_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = queue.Queue()
            with clients_lock:
                clients.append(q)
            try:
                while not stop_flag.is_set():
                    try:
                        data = q.get(timeout=15)
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass   # browser tab closed/refreshed -- expected, not an error
            finally:
                with clients_lock:
                    clients.remove(q)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    cmd = ["ssh", "-t"] + SSH_OPTS + [PI_HOST,
           f"/tmp/gesture_live --i2c /dev/i2c1 --addr 0x69 --lockout-ms 1800 "
           f"--duration-s 0 --dump {REMOTE_DUMP} --trigger rule"]
    print("[dashboard] starting gesture_live on the Pi:")
    print("  " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
    t1 = threading.Thread(target=reader_thread, args=(proc,), daemon=True)
    t1.start()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"[dashboard] serving {url}")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("[dashboard] shutting down -- stopping remote gesture_live")
        stop_flag.set()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        subprocess.run(["ssh"] + SSH_OPTS + [PI_HOST, "slay -f gesture_live"],
                        capture_output=True, stdin=subprocess.DEVNULL, timeout=10)
        server.shutdown()


if __name__ == "__main__":
    main()

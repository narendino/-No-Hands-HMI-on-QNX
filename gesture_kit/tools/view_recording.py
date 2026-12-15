"""GUI playback viewer for amg_record .amg files -- see exactly what got
recorded, frame by frame, with GO cues marked.

  python view_recording.py rec/naren2_swipe_left_005936_1.amg
  python view_recording.py rec/naren2_swipe_left_005936_1.amg --fps 10 --upsample 8

Controls: Play/Pause button, frame slider (drag to scrub), left/right arrow
keys to step one frame. Does not touch the sensor or SSH -- pure local
playback of an already-recorded file (read-only reuse of amgio.load).
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amgio
from thermal_viz import bilinear_upsample as upsample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--fps", type=float, default=10.0, help="playback speed (file is recorded at ~10Hz)")
    ap.add_argument("--upsample", type=int, default=16, help="bilinear upsample factor (8x8 -> 8*f x 8*f)")
    a = ap.parse_args()

    r = amgio.load(a.file)
    n = r.px.shape[0]
    cue_set = set(int(c) for c in r.cue_idx)
    vmin, vmax = float(r.px.min()), float(r.px.max())

    fig, ax = plt.subplots(figsize=(6, 6.8))
    plt.subplots_adjust(bottom=0.22, top=0.90)
    im = ax.imshow(upsample(r.px[0], a.upsample), cmap="inferno", vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    title = ax.set_title("")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("deg C")

    def frame_title(i):
        cue = "  >>> GO CUE <<<" if i in cue_set else ""
        return (f"{os.path.basename(a.file)}\n"
                f"label={r.label}  frame {i}/{n-1}  t={r.t[i]:.2f}s  "
                f"therm={r.therm[i]:.1f}C{cue}")

    ax_slider = plt.axes([0.15, 0.10, 0.6, 0.04])
    slider = Slider(ax_slider, "frame", 0, n - 1, valinit=0, valstep=1)

    ax_play = plt.axes([0.80, 0.09, 0.12, 0.06])
    btn_play = Button(ax_play, "Play")

    state = {"playing": False, "i": 0}

    def draw(i):
        i = int(i) % n
        state["i"] = i
        im.set_data(upsample(r.px[i], a.upsample))
        title.set_text(frame_title(i))
        title.set_color("red" if i in cue_set else "black")
        fig.canvas.draw_idle()

    def on_slider(val):
        draw(val)
    slider.on_changed(on_slider)

    def on_play(event):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")

    btn_play.on_clicked(on_play)

    def on_key(event):
        if event.key == "right":
            slider.set_val((state["i"] + 1) % n)
        elif event.key == "left":
            slider.set_val((state["i"] - 1) % n)
        elif event.key == " ":
            on_play(event)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def tick():
        if state["playing"]:
            slider.set_val((state["i"] + 1) % n)
        fig.canvas.manager.window.after(int(1000 / a.fps), tick)

    draw(0)
    fig.canvas.manager.window.after(int(1000 / a.fps), tick)
    print(f"loaded {a.file}: label={r.label} frames={n} cues={len(r.cue_idx)} "
          f"range=[{vmin:.1f},{vmax:.1f}]C")
    print("Space/Play=play-pause, Left/Right=step one frame, drag slider to scrub.")
    plt.show()


if __name__ == "__main__":
    main()

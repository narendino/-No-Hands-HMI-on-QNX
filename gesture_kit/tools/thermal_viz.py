"""Shared rendering helpers for the thermal viewers (view_recording.py,
live_follow.py). Bilinear upsampling generalized from preprocess.py's
upsample4x (same corners-map-to-corners bilinear scheme, any factor)."""
import numpy as np


def bilinear_upsample(frame, factor):
    """Bilinear upsample an (8,8) frame to (8*factor, 8*factor)."""
    if factor <= 1:
        return frame
    H, W = frame.shape
    OH, OW = H * factor, W * factor
    ys = np.linspace(0, H - 1, OH)
    xs = np.linspace(0, W - 1, OW)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, H - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0)[:, None]; wx = (xs - x0)[None, :]
    top = frame[y0][:, x0] * (1 - wx) + frame[y0][:, x1] * wx
    bot = frame[y1][:, x0] * (1 - wx) + frame[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy

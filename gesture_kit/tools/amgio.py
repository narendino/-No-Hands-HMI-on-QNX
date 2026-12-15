"""Reader for amg_record files (see src/record_format.h)."""
import struct
from dataclasses import dataclass
import numpy as np

HDR = struct.Struct("<4sIIIII40s")          # 64 bytes
FRAME_DTYPE = np.dtype([("t_ns", "<u8"), ("therm", "<f4"), ("flags", "<u4"),
                        ("px", "<f4", (64,))])
FLAG_CUE, FLAG_DUP = 1, 2
CUE_CLASS_SHIFT = 2
CUE_CLASS_MASK = 0x1F << CUE_CLASS_SHIFT
SEQUENCE_LABEL = "sequence"
# Must match record_main.c's SEQ_CLASS_NAMES / record_format.h's REC_CUE_CLASS_* comment.
CUE_CLASS_NAMES = ["swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"]


@dataclass
class Recording:
    label: str
    period_ms: int
    cue_period_ms: int
    t: np.ndarray        # seconds since first frame, shape (N,)
    px: np.ndarray       # (N, 8, 8) deg C
    therm: np.ndarray    # (N,)
    cue_idx: np.ndarray  # frame indices that carry the GO cue
    dup: np.ndarray      # bool (N,)
    cue_class: np.ndarray  # (N,) int, only meaningful at cue_idx positions;
                           # see CUE_CLASS_NAMES -- set only when label ==
                           # SEQUENCE_LABEL (a --sequence recording); 0
                           # elsewhere / in older single-label files.


def load(path):
    raw = open(path, "rb").read()
    if len(raw) < HDR.size:
        raise ValueError("file shorter than header")
    magic, ver, period, rec_bytes, cue_period, npx, label = HDR.unpack_from(raw)
    if magic != b"AMGR" or ver not in (1, 2) or npx != 64 or rec_bytes != FRAME_DTYPE.itemsize:
        raise ValueError(f"bad header: {magic!r} v{ver} rec={rec_bytes} px={npx}")
    body = raw[HDR.size:]
    n = len(body) // rec_bytes               # a torn last record is dropped
    fr = np.frombuffer(body[: n * rec_bytes], dtype=FRAME_DTYPE)
    return Recording(
        label=label.split(b"\0", 1)[0].decode(),
        period_ms=period, cue_period_ms=cue_period,
        t=(fr["t_ns"] - fr["t_ns"][0]) * 1e-9 if n else np.zeros(0),
        px=fr["px"].reshape(n, 8, 8).copy(),
        therm=fr["therm"].copy(),
        cue_idx=np.flatnonzero(fr["flags"] & FLAG_CUE),
        dup=(fr["flags"] & FLAG_DUP) != 0,
        cue_class=((fr["flags"] & CUE_CLASS_MASK) >> CUE_CLASS_SHIFT).astype(np.int32),
    )

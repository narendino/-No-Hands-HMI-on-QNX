#!/bin/sh
# Host test: record 6 s synthetic with 2 cues, read back, check structure.
set -e
cd "$(dirname "$0")"
rm -f /tmp/t.amg
/tmp/amg_record_host --source synthetic --out /tmp/t.amg --label swipe_left \
    --cue-count 2 --cue-period-ms 1500 --lead-ms 1000 --tail-ms 500
if /tmp/amg_record_host --source synthetic --out /tmp/t.amg --frames 3 2>/dev/null; then
    echo "FAIL: overwrote existing file"; exit 1; fi
python3 -I - <<'P'
import sys; sys.path.insert(0, "../tools")
import numpy as np, amgio
r = amgio.load("/tmp/t.amg")
assert r.label == "swipe_left", r.label
assert r.px.shape == (45, 8, 8), r.px.shape            # (1000+2*1500+500)/100 = 45
assert list(r.cue_idx) in ([9, 24], [9, 25], [10, 25]), r.cue_idx
dt = np.diff(r.t); assert abs(dt.mean() - 0.1) < 0.002, dt.mean()
assert np.isfinite(r.px).all() and 20 < r.px.min() and r.px.max() < 40
print("roundtrip OK:", r.px.shape, "cues", list(r.cue_idx), "mean dt %.4f" % dt.mean())
P

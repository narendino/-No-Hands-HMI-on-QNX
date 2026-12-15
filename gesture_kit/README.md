# Gesture kit, step 1: record + feasibility

Files
- src/record_main.c, src/record_format.h : new standalone binary `amg_record` (uses your existing amg8833.c and thermal.c unchanged; does NOT touch thermal_client.c or the FFT server)
- tools/amgio.py : reader. tools/feasibility.py : centroid plot + rule baseline.
- tests/ : host round-trip test (`bash tests/test_roundtrip.sh`, builds with the stub in tests/)
- Makefile.snippet : 4 edits to add the target in Momentics.

Build: copy src/record_main.c and src/record_format.h into the project's src/, apply Makefile.snippet, build, F5.

Per Pi boot: `su` (root), `chmod 666 /dev/i2c1`; scp `amg_record` to /tmp; `chmod +x`.

## Recording protocol (about 25 min)
Mount the sensor fixed, pointing at where the hand will be (30 cm, hand moving across the field of view). Do not move it between sessions.
Let it warm up 15 s. The first 8 frames of every file are used as empty-scene background: keep hand out of view for the first 3 s (lead-in).

  /tmp/amg_record --out /tmp/s1_left_01.amg  --label swipe_left  --cue-count 20
  (same for swipe_right, swipe_up, swipe_down)
  /tmp/amg_record --out /tmp/s1_none_01.amg --label none --cue-count 20
     for none: on GO do NOT swipe. Vary: idle, hand resting, walking past, reaching for something, random wiggle. Do 3-4 files.

On each "GO", start a deliberate swipe taking about 0.5-1 s across the field of view. Vary speed and height a little. Both teammates do one session each (held-out person later).
Pull files: `scp qnxuser@10.0.0.1:/tmp/*.amg rec/` (the Pi's /tmp is RAM, so copy before reboot).

## Go/no-go
  python tools/feasibility.py rec/*.amg --plot paths.png
- Pass: four swipe rows mostly on the diagonal in the rule baseline, and paths in the plot form four distinct bundles.
- If left/right or up/down are swapped, the sensor orientation differs from the assumption (x = column, y = row, row 0 top). That is a label mapping, not a failure.
- If swipes are not separable even by eye: stop; fall back to the thermal-condition-monitor idea.

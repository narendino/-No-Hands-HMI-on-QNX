# TASK: touchless gesture control on QNX using only the AMG8833

(Claude Code: read this whole file, then follow it phase by phase.)

## SAFETY RULES (strict)
- Write, create or modify files ONLY inside C:\Users\naren\ide-8.0.3-workspace\Project_parallel_fft. Never touch anything else on this laptop or C: (no system settings, registry, PATH, ssh config, other projects, installers, global pip). Use only .venv\Scripts\python.exe (the venv already exists in the project folder).
- Never delete anything; if something must go, move it to a _to_delete folder inside the project and tell me.
- Look for the compiler by READING only: C:\Users\naren\qnx800, the Momentics install folder and Program Files. No whole-drive scans. Do NOT run the Momentics headless build. If no compiler is found, ask me to build in Momentics.
- On the Pi, work only in /tmp as qnxuser. Nothing else there.
- If a step seems to need anything outside these limits, stop and ask.

## PROJECT
We upgrade our QNX FFT project (hackathon) into touchless in-cabin gesture control (automotive HMI) using ONLY the AMG8833 8x8 thermal sensor (I2C /dev/i2c1, addr 0x69) on a Raspberry Pi 4 running QNX SDP 8.0 (aarch64le). A small ML model classifies 1.6 s windows (16 frames at 10 Hz) into: swipe_left, swipe_right, swipe_up, swipe_down, none. Training is offline on this Windows laptop (PyTorch CPU); inference runs in plain C on QNX.
Report honestly: (a) rule-based centroid baseline vs ML; (b) raw window vs FFT-magnitude vs FFT-complex vs fused inputs, trained on 10/25/50/100% of the data; (c) preprocessing ablation; (d) QNX inference latency (mean/p99) and sensor-to-action latency; (e) false activations per hour on idle/walk-past; (f) held-out session and held-out person results. Do not ML-wash: if the rule baseline is as good, say so and report where ML helps (robustness, false-activation rejection).

## ENVIRONMENT FACTS
- Project: C:\Users\naren\ide-8.0.3-workspace\Project_parallel_fft (Momentics project with Makefile, sources in src/). The kit is in gesture_kit\ (src, tools, tests, record_session.ps1, Makefile.snippet).
- Pi at 10.0.0.1 (direct cable; laptop 10.0.0.2). User qnxuser / password qnxuser via the SSH_ASKPASS helper already set in this shell, so ssh and scp run without prompts. SSH host-key checking is disabled for 10.0.0.1 in the user's ssh config (the Pi regenerates keys every boot).
- The Pi image is read-only; /tmp is RAM. Deploy binaries to /tmp after every Pi boot and copy data off promptly. I (the user) have already run su + chmod 666 /dev/i2c1 for this boot; verify with ls -l /dev/i2c1 (must be crw-rw-rw-). If not, tell me to redo it (it needs the root password, which you cannot do).
- Do not modify existing sources (server.c, fft_kernel.c, thermal_client.c, thermal.c, amg8833.c, client.c, viewer.py). Only the Makefile may be edited, to add targets.
- Show me each command that runs on the Pi before running it (the allowed ssh/scp are pre-approved, but still print them).

## PHASE 0: SETUP
1. Copy gesture_kit\src\record_main.c and record_format.h into src\. Apply gesture_kit\Makefile.snippet to Makefile (tabs in recipe lines; add the amg_record target, add it to 'all', add its .d files to the -include line). Change nothing else.
2. Check the Pi: ping 10.0.0.1, ssh uname -a, ls -l /dev/i2c1.
3. Find the compiler (read-only search as per the safety rules; try the QNX env batch files). If found: set QNX_HOST/QNX_TARGET for this shell only, run make from the project folder, confirm the binaries are QNX aarch64 ELF. Report which route worked. If not found: tell me "Build now in Momentics, then F5, then say built" and wait.
4. scp the built amg_record (build\aarch64le-debug\amg_record) to /tmp on the Pi, chmod +x, run: /tmp/amg_record --out /tmp/test.amg --label test --duration-s 10 (ssh -t). Report the jitter line and duplicate-frame count. scp the file to rec\, load it with gesture_kit\tools\amgio.py (use .venv\Scripts\python.exe), print shape and per-pixel mean/std. If the sensor read fails, diagnose (permissions, address 0x68 vs 0x69, driver) before going on.

## PHASE 1: DATA AND FEASIBILITY
5. Launch the recording session in its own visible window, then wait:
   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','C:\Users\naren\ide-8.0.3-workspace\Project_parallel_fft\gesture_kit\record_session.ps1','-Person','naren'
   Tell me: "Recording window opened. Follow it, then it copies the files to rec\." Poll rec\ until the empty-scene file appears (naren_empty_*.amg), then continue.
6. Check rec\*.amg: count per label, windows per class, empty-scene file. Run: .venv\Scripts\python.exe gesture_kit\tools\feasibility.py rec\*.amg --plot paths.png. Show me the confusion matrix, view paths.png, and give a GO / NO-GO call with reasoning (swapped left/right or up/down is a label-mapping issue, not a failure). Measure noise from the empty-scene file: per-pixel std vs peak hand signal.
7. STOP and wait for me to say GO. If NO-GO: propose the fallback (thermal condition monitor) instead of continuing.

## PHASE 2: ML (only after I say GO)
8. tools\preprocess.py with stages: P0 raw; P1 background subtraction (median of the first 8 frames of each file) + light temporal filter; P2 = P1 + x4 upsampling or Wiener deconvolution; P3 = P1 + small learned denoiser (Noise2Noise on consecutive frames, a few conv layers, trained on all recordings incl. the empty scene). Report sub-pixel centroid jitter on a held-still hand per stage.
9. tools\train.py: windows of 16 frames starting 2 frames before GO. Augment with small time shifts, amplitude scaling, noise. Split by session and by person (hold out one session and one teammate where available). Model: small MLP (~70k params). Input arms: raw window; temporal FFT magnitude (per pixel, Hann + detrend, rfft over 16 frames); FFT complex (real+imag); fused. Train each arm on 10/25/50/100% of the training data, 3 seeds. Output a results table (CSV + markdown) and confusion matrices. Compare with the rule baseline from feasibility.py.
10. Export the best arm: ml_weights.h (float arrays), ml_testvec.h (a few input windows + expected logits), src\ml_infer.c/.h (plain C forward pass, no malloc). Check C vs PyTorch parity to 1e-4 (gcc on the laptop if available, else a numpy re-implementation of the exact C math).
11. src\gesture_main.c: new binary gesture_live. Samples at 10 Hz with absolute deadlines (clock_nanosleep TIMER_ABSTIME), keeps a rolling 16-frame window, runs preprocessing + inference every frame or every 2nd frame with hysteresis/refractory (e.g. prob >= 0.8 for 2 consecutive evaluations, then 1 s lockout), prints the gesture with timestamps, logs inference time per call (mean/p99) and sensor-to-decision latency. Add --replay file.amg mode to run recordings through the same code. Add a gesture_live target to the Makefile. Build (command line if it works, else ask me), deploy, test live; ask me to perform the gestures in front of the sensor when needed.
12. Benchmarks: inference latency distribution on the Pi; false activations/hour from replaying idle/walk-past recordings plus a live 10-minute idle run; end-to-end latency; compare against the rule baseline running in the same binary.
13. Optional, only if time remains: temporal FFT through the existing FFT server (needs a rows-only/non-square mode; read fft_kernel.c first) and measure IPC overhead for tiny jobs. Camera and mmWave are NOT used.

## REPORTING
After each phase, summarize in under 15 lines: what was done, key numbers, what is next, anything that looked wrong. Keep RESULTS.md with all tables. Be honest about failures and negative results.

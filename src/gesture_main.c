/* ============================================================================
 * gesture_main.c -- gesture_live: touchless gesture recognition from the
 * AMG8833 8x8 thermal sensor, running the plain-C MLP in ml_infer.c.
 *
 * Pipeline (must match gesture_kit/tools/train.py's "raw" arm exactly):
 *   1. Background subtraction: a static per-session background is the
 *      per-pixel median of the first BG_FRAMES raw frames (the recording
 *      convention is "keep your hand out of view for the first ~1 s").
 *   2. 3-tap temporal smoothing: filt[i] = (raw[i-1]+raw[i]+raw[i+1])/3.
 *      Training applies this offline over a whole file, so frame i's filtered
 *      value sees one frame into the "future". Live, that means the filtered
 *      value for a frame is only final once the NEXT raw frame has arrived --
 *      i.e. there is a one-period (~100 ms) causal lag versus the recorded
 *      edge-replicated version at the very first frame of a session. This is
 *      a deliberate, documented approximation, not a bug.
 *   3. A rolling window of the last WIN_LEN=16 filtered frames is fed to
 *      ml_infer() every period (or every --infer-every'th period).
 *   4. Hysteresis: the same non-"none" class must win with prob >= threshold
 *      for HYSTERESIS_N consecutive evaluations before it is "triggered",
 *      then a lockout suppresses further triggers for --lockout-ms.
 *
 * A rule-based centroid-displacement classifier (same algorithm as
 * gesture_kit/tools/feasibility.py) runs on the same window every time, so
 * the two can be compared from one binary and one log.
 *
 * Modes:
 *   live:   samples the sensor at --period-ms with absolute deadlines.
 *   replay: --replay FILE.amg reads a recording made by amg_record and runs
 *           the identical pipeline over it (no sleeping -- full speed), for
 *           false-activation-rate and accuracy benchmarking.
 * ==========================================================================*/

#if !defined(__QNX__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "amg8833.h"
#include "fft_filter.h"
#include "fft_kernel.h"
#include "ml_infer.h"
#include "record_format.h"
#include "thermal.h"

#define WIN_LEN        16u
#define BG_FRAMES      8u
#define PIX_THR        0.7f
#define MIN_ENERGY     1.5f
#define MIN_DISP       1.5f
#define MAX_LOG        200000u   /* generous cap for timing-stat arrays */

typedef enum { CLS_LEFT, CLS_RIGHT, CLS_UP, CLS_DOWN, CLS_NONE, CLS_N } cls_t;
static const char *CLS_NAMES[CLS_N] = {
    "swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"
};

/* ---------------------------------------------------------------------- opts */
typedef struct {
    const char *i2c_path;
    uint32_t    addr;
    long        period_ms;
    const char *replay;
    double      duration_s;
    float       prob_thresh;
    int         hysteresis_n;
    long        lockout_ms;
    int         infer_every;
    const char *dump;    /* optional: live raw frames also written here for
                             an external viewer (live_follow.py) to tail --
                             gesture_live stays the only process touching
                             the sensor, the dump file is just a side-effect */
    const char *trigger; /* "ml" (default), "rule", or "ensemble" (both must
                             agree) -- lets a live test compare the rule
                             baseline against the ML model on the same
                             session instead of only offline/LOFO numbers */
    const char *filter;  /* "movavg" (default, the original 3-tap causal
                             filter) or "fft" -- an FFT-based sliding-window
                             low-pass filter built on fft_kernel.c, as an
                             alternative preprocessing stage */
    unsigned    fft_cutoff_bin;
} options_t;

static void usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s [--i2c /dev/i2c1] [--addr 0x69] [--period-ms 100]\n"
        "          [--replay FILE.amg] [--duration-s S]\n"
        "          [--prob-thresh 0.8] [--hysteresis-n 2] [--lockout-ms 1000]\n"
        "          [--infer-every 1] [--dump FILE.amg] [--trigger ml|rule|ensemble]\n"
        "          [--filter movavg|fft] [--fft-cutoff-bin 4]\n", prog);
}

static int parse_args(int argc, char **argv, options_t *o)
{
    o->i2c_path = "/dev/i2c1";
    o->addr = AMG8833_I2C_ADDR;
    o->period_ms = 100;
    o->replay = NULL;
    o->duration_s = 0.0;
    o->prob_thresh = 0.8f;
    o->hysteresis_n = 2;
    o->lockout_ms = 1000;
    o->infer_every = 1;
    o->dump = NULL;
    o->trigger = "ml";
    o->filter = "movavg";
    o->fft_cutoff_bin = 4u;

    for (int i = 1; i < argc; i += 2) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (v == NULL) return -1;
        if      (strcmp(a, "--i2c") == 0)         o->i2c_path = v;
        else if (strcmp(a, "--addr") == 0)        o->addr = (uint32_t)strtoul(v, NULL, 0);
        else if (strcmp(a, "--period-ms") == 0)   o->period_ms = atol(v);
        else if (strcmp(a, "--replay") == 0)      o->replay = v;
        else if (strcmp(a, "--duration-s") == 0)  o->duration_s = atof(v);
        else if (strcmp(a, "--prob-thresh") == 0) o->prob_thresh = (float)atof(v);
        else if (strcmp(a, "--hysteresis-n") == 0) o->hysteresis_n = atoi(v);
        else if (strcmp(a, "--lockout-ms") == 0)  o->lockout_ms = atol(v);
        else if (strcmp(a, "--infer-every") == 0) o->infer_every = atoi(v);
        else if (strcmp(a, "--dump") == 0)        o->dump = v;
        else if (strcmp(a, "--trigger") == 0)     o->trigger = v;
        else if (strcmp(a, "--filter") == 0)      o->filter = v;
        else if (strcmp(a, "--fft-cutoff-bin") == 0) o->fft_cutoff_bin = (unsigned)atoi(v);
        else return -1;
    }
    if (o->period_ms < 50) return -1;
    if (o->infer_every < 1) return -1;
    if (strcmp(o->trigger, "ml") != 0 && strcmp(o->trigger, "rule") != 0 &&
        strcmp(o->trigger, "ensemble") != 0) return -1;
    if (strcmp(o->filter, "movavg") != 0 && strcmp(o->filter, "fft") != 0) return -1;
    return 0;
}

/* ---------------------------------------------------------------------- time */
static volatile sig_atomic_t s_stop = 0;
static void on_stop_signal(int sig) { (void)sig; s_stop = 1; }

static int64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int sleep_until_ns(int64_t abs_ns)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(abs_ns / 1000000000LL);
    ts.tv_nsec = (long)(abs_ns % 1000000000LL);
    for (;;) {
        int rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
        if (rc == 0) return 0;
        if (rc == EINTR) { if (s_stop) return -1; continue; }
        errno = rc; return -1;
    }
}

/* ---------------------------------------------------------------------- rule baseline */
/* Same algorithm as gesture_kit/tools/feasibility.py's rule_classify(), on a
 * WIN_LEN-frame, already background-subtracted (not temporally filtered)
 * window. Operates on PIX_THR/MIN_ENERGY/MIN_DISP, row 0 = top. */
static cls_t rule_classify(const float win[WIN_LEN][AMG8833_PIXELS])
{
    float cx[WIN_LEN], cy[WIN_LEN];
    int   ok[WIN_LEN], n_ok = 0;

    for (unsigned t = 0; t < WIN_LEN; t++) {
        float e = 0.0f, sx = 0.0f, sy = 0.0f;
        for (unsigned p = 0; p < AMG8833_PIXELS; p++) {
            float m = win[t][p] - PIX_THR;
            if (m <= 0.0f) continue;
            unsigned row = p / 8u, col = p % 8u;
            e += m; sx += m * (float)col; sy += m * (float)row;
        }
        if (e >= MIN_ENERGY) {
            cx[n_ok] = sx / e; cy[n_ok] = sy / e; ok[n_ok] = (int)t; n_ok++;
        }
    }
    (void)ok;
    if (n_ok < 3) return CLS_NONE;

    int k = n_ok / 4; if (k < 2) k = 2; if (k > n_ok) k = n_ok;
    float sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
    for (int i = 0; i < k; i++)            { sx0 += cx[i];            sy0 += cy[i]; }
    for (int i = n_ok - k; i < n_ok; i++)  { sx1 += cx[i];            sy1 += cy[i]; }
    float dx = sx1 / k - sx0 / k, dy = sy1 / k - sy0 / k;

    if (fabsf(dx) < MIN_DISP && fabsf(dy) < MIN_DISP) return CLS_NONE;
    if (fabsf(dx) >= fabsf(dy)) return dx > 0 ? CLS_RIGHT : CLS_LEFT;
    /* Empirically (see RESULTS.md), the sensor's physical mounting makes
     * increasing row correspond to "up", not "down" as the naive "row 0 =
     * top" assumption would suggest -- a 0.05 raw accuracy / near-perfect
     * up<->down swap on recorded data confirmed this. */
    return dy > 0 ? CLS_UP : CLS_DOWN;
}

/* ---------------------------------------------------------------------- pipeline state */
typedef struct {
    float    bg[AMG8833_PIXELS];
    int      have_bg;
    unsigned n_bg_collected;
    float    bg_accum[BG_FRAMES][AMG8833_PIXELS];

    /* streaming 3-tap filter, one-frame causal lag (see file header) --
     * used when g_filter_mode == "movavg" (the default) */
    int      have_prev;
    float    prev_raw[AMG8833_PIXELS];
    float    cur_raw[AMG8833_PIXELS];
    int      have_cur;

    /* alternative FFT-based low-pass filter, used when g_filter_mode ==
     * "fft" (see fft_filter.h) */
    fft_filter_t fftf;

    /* rolling window of filtered, background-subtracted frames */
    float    win[WIN_LEN][AMG8833_PIXELS];
    uint64_t win_t_ns[WIN_LEN];
    unsigned win_count;      /* 0..WIN_LEN, how many valid entries from the start */
    unsigned win_head;       /* next write index (circular) */

    /* hysteresis */
    int      hys_class;
    int      hys_count;
    int64_t  lockout_until_ns;

    unsigned frame_idx;
} pipeline_t;

static void pipeline_init(pipeline_t *p)
{
    extern const char *g_filter_mode;
    extern unsigned g_fft_cutoff_bin;
    memset(p, 0, sizeof(*p));
    p->hys_class = -1;
    if (strcmp(g_filter_mode, "fft") == 0) fft_filter_init(&p->fftf, g_fft_cutoff_bin);
}

/* Pushes one raw frame; on return, *have_window tells whether a full,
 * filtered WIN_LEN window is now available in p->win (oldest-first order
 * starting at return index 0 via win_at()). */
static void push_filtered(pipeline_t *p, const float filt[AMG8833_PIXELS], uint64_t t_ns)
{
    memcpy(p->win[p->win_head], filt, sizeof(p->win[0]));
    p->win_t_ns[p->win_head] = t_ns;
    p->win_head = (p->win_head + 1) % WIN_LEN;
    if (p->win_count < WIN_LEN) p->win_count++;
}

static void win_at(const pipeline_t *p, unsigned i, float out[AMG8833_PIXELS])
{
    unsigned idx = (p->win_head + WIN_LEN - p->win_count + i) % WIN_LEN;
    memcpy(out, p->win[idx], sizeof(p->win[0]));
}

static uint64_t win_first_t_ns(const pipeline_t *p)
{
    unsigned idx = (p->win_head + WIN_LEN - p->win_count) % WIN_LEN;
    return p->win_t_ns[idx];
}

/* Feeds one raw sensor/replay frame through bg-sub + causal 3-tap filter.
 * Returns 1 if a new filtered frame was pushed into the rolling window. */
static int pipeline_feed(pipeline_t *p, const float raw[AMG8833_PIXELS], uint64_t t_ns)
{
    if (!p->have_bg) {
        memcpy(p->bg_accum[p->n_bg_collected], raw, sizeof(p->bg_accum[0]));
        p->n_bg_collected++;
        if (p->n_bg_collected == BG_FRAMES) {
            float tmp[BG_FRAMES];
            for (unsigned px = 0; px < AMG8833_PIXELS; px++) {
                for (unsigned f = 0; f < BG_FRAMES; f++) tmp[f] = p->bg_accum[f][px];
                /* insertion sort, BG_FRAMES is tiny */
                for (unsigned a = 1; a < BG_FRAMES; a++) {
                    float v = tmp[a]; int b = (int)a - 1;
                    while (b >= 0 && tmp[b] > v) { tmp[b + 1] = tmp[b]; b--; }
                    tmp[b + 1] = v;
                }
                p->bg[px] = (tmp[BG_FRAMES / 2 - 1] + tmp[BG_FRAMES / 2]) / 2.0f;
            }
            p->have_bg = 1;
        }
        return 0;
    }

    float sub[AMG8833_PIXELS];
    for (unsigned px = 0; px < AMG8833_PIXELS; px++) sub[px] = raw[px] - p->bg[px];

    extern const char *g_filter_mode;
    if (strcmp(g_filter_mode, "fft") == 0) {
        float filt[AMG8833_PIXELS];
        if (!fft_filter_push(&p->fftf, sub, filt)) return 0;   /* still filling history */
        push_filtered(p, filt, t_ns);
        return 1;
    }

    if (!p->have_prev) {
        memcpy(p->prev_raw, sub, sizeof(sub));
        memcpy(p->cur_raw, sub, sizeof(sub));
        p->have_prev = 1; p->have_cur = 1;
        /* first-ever frame: edge-replicated filter = itself */
        push_filtered(p, sub, t_ns);
        return 1;
    }

    /* filt(cur) = (prev + cur + new) / 3 */
    float filt[AMG8833_PIXELS];
    for (unsigned px = 0; px < AMG8833_PIXELS; px++)
        filt[px] = (p->prev_raw[px] + p->cur_raw[px] + sub[px]) / 3.0f;
    push_filtered(p, filt, t_ns);

    memcpy(p->prev_raw, p->cur_raw, sizeof(sub));
    memcpy(p->cur_raw, sub, sizeof(sub));
    return 1;
}

/* ---------------------------------------------------------------------- stats */
static double *s_infer_us;
static unsigned s_infer_n;
static double *s_decision_lat_ms;
static unsigned s_decision_n;
static unsigned s_trigger_count[CLS_N];
static unsigned s_rule_agree, s_rule_total;

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void print_stats(const char *name, double *arr, unsigned n)
{
    if (n == 0) { printf("%s: no samples\n", name); return; }
    double sum = 0; for (unsigned i = 0; i < n; i++) sum += arr[i];
    qsort(arr, n, sizeof(arr[0]), cmp_d);
    printf("%s: n=%u mean=%.3f p50=%.3f p99=%.3f max=%.3f\n",
           name, n, sum / n, arr[n / 2], arr[(n * 99) / 100], arr[n - 1]);
}

/* Energy of one background-subtracted frame, same thresholding as
 * rule_classify's per-frame pass. Used below to check whether a window
 * "started at rest". */
static float frame_energy(const float frame[AMG8833_PIXELS])
{
    float e = 0.0f;
    for (unsigned p = 0; p < AMG8833_PIXELS; p++) {
        float m = frame[p] - PIX_THR;
        if (m > 0.0f) e += m;
    }
    return e;
}

/* train.py extracts every training window starting PRE=2 frames before its
 * GO cue, so the model has only ever seen a window whose first 2 frames are
 * near background, with the swipe beginning partway in. Live inference
 * instead slides one frame at a time over continuous motion, so a window
 * can just as easily start mid-swipe or mid-retraction -- something the
 * model never saw in training and, per the live tests, classifies with
 * much lower real-world accuracy than the offline (LOFO) numbers suggest.
 * Gate live triggers on the same "starts at rest" structure training
 * windows actually have, to reject those out-of-distribution windows. */
#define REST_GATE_FRAMES   2u
#define REST_GATE_ENERGY   MIN_ENERGY

static int window_started_at_rest(const float win[WIN_LEN][AMG8833_PIXELS])
{
    for (unsigned t = 0; t < REST_GATE_FRAMES; t++)
        if (frame_energy(win[t]) >= REST_GATE_ENERGY) return 0;
    return 1;
}

/* Dominant frequency (Hz) of the window's per-frame energy trace, via the
 * project's original fft_1d_inplace() kernel -- WIN_LEN=16 is already a
 * power of two, so no extra buffering is needed. Purely descriptive (swipe
 * cadence/speed): it does not feed into is_candidate or either classifier,
 * it is just logged alongside a trigger as a real use of the FFT kernel
 * inside the live gesture path, beyond the offline fft_server demo. */
static float window_dominant_freq_hz(const float win[WIN_LEN][AMG8833_PIXELS], long period_ms)
{
    double re[WIN_LEN], im[WIN_LEN];
    for (unsigned t = 0; t < WIN_LEN; t++) { re[t] = (double)frame_energy(win[t]); im[t] = 0.0; }
    fft_1d_inplace(re, im, WIN_LEN, 0);

    unsigned best = 1;
    double best_mag = re[1] * re[1] + im[1] * im[1];
    for (unsigned k = 2; k <= WIN_LEN / 2; k++) {
        double mag = re[k] * re[k] + im[k] * im[k];
        if (mag > best_mag) { best_mag = mag; best = k; }
    }
    double fs = 1000.0 / (double)period_ms;
    return (float)((double)best * fs / (double)WIN_LEN);
}

/* ---------------------------------------------------------------------- decision */
static void handle_window(pipeline_t *p, int64_t now_ns, int do_infer)
{
    if (p->win_count < WIN_LEN) return;

    float win[WIN_LEN][AMG8833_PIXELS];
    for (unsigned i = 0; i < WIN_LEN; i++) win_at(p, i, win[i]);

    cls_t rule_cls = rule_classify(win);

    if (!do_infer) return;

    float flat[ML_IN_DIM];
    for (unsigned t = 0; t < WIN_LEN; t++)
        memcpy(&flat[t * AMG8833_PIXELS], win[t], sizeof(win[0]));

    int64_t t0 = mono_ns();
    ml_result_t r;
    ml_infer(flat, &r);
    int64_t t1 = mono_ns();
    if (s_infer_n < MAX_LOG) s_infer_us[s_infer_n++] = (double)(t1 - t0) / 1000.0;

    s_rule_total++;
    if ((int)rule_cls == r.argmax) s_rule_agree++;

    extern float g_prob_thresh;
    extern int g_hysteresis_n;
    extern int64_t g_lockout_ns;

    int ml_cls = r.argmax;
    extern const char *g_trigger_mode;
    int use_rule_only = (strcmp(g_trigger_mode, "rule") == 0);
    int use_ensemble  = (strcmp(g_trigger_mode, "ensemble") == 0);

    /* decision class fed into hysteresis/lockout/logging below */
    int dec_cls = use_rule_only ? (int)rule_cls : ml_cls;

    /* Live tests (see RESULTS.md) show the ML model firing swipe_up with
     * high confidence on motions the rule-based classifier reads as
     * something else entirely -- the rest-gate alone doesn't catch this.
     * --trigger ensemble requires the independent rule-based classifier to
     * agree with the ML class before treating it as a real candidate;
     * --trigger rule bypasses the ML model entirely, to A/B the rule
     * baseline live against the ML pipeline on the same session. */
    int is_candidate;
    if (use_rule_only) {
        is_candidate = (dec_cls != CLS_NONE);
    } else {
        is_candidate = (ml_cls != CLS_NONE) && (r.probs[ml_cls] >= g_prob_thresh)
                       && window_started_at_rest(win)
                       && (!use_ensemble || (int)rule_cls == ml_cls);
    }

    if (now_ns < p->lockout_until_ns) {
        p->hys_class = -1; p->hys_count = 0;
    } else if (is_candidate && dec_cls == p->hys_class) {
        p->hys_count++;
    } else if (is_candidate) {
        p->hys_class = dec_cls; p->hys_count = 1;
    } else {
        p->hys_class = -1; p->hys_count = 0;
    }

    if (is_candidate && p->hys_count >= g_hysteresis_n) {
        double lat_ms = (double)(now_ns - (int64_t)win_first_t_ns(p)) / 1.0e6;
        if (s_decision_n < MAX_LOG) s_decision_lat_ms[s_decision_n++] = lat_ms;
        s_trigger_count[dec_cls]++;
        extern long g_period_ms;
        float cadence_hz = window_dominant_freq_hz(win, g_period_ms);
        printf("[gesture] t=%.3fs  GESTURE=%-12s prob=%.3f  rule=%-12s  "
               "latency=%.1fms  infer=%.1fus  cadence=%.2fHz\n",
               (double)now_ns / 1.0e9, CLS_NAMES[dec_cls], r.probs[ml_cls],
               CLS_NAMES[rule_cls], lat_ms, (double)(t1 - t0) / 1000.0, (double)cadence_hz);
        p->lockout_until_ns = now_ns + g_lockout_ns;
        p->hys_class = -1; p->hys_count = 0;
    }
}

float g_prob_thresh = 0.8f;
int   g_hysteresis_n = 2;
int64_t g_lockout_ns = 1000000000LL;
const char *g_trigger_mode = "ml";
const char *g_filter_mode = "movavg";
unsigned g_fft_cutoff_bin = 4u;
long g_period_ms = 100;

/* ---------------------------------------------------------------------- main */
static int run_live(const options_t *o)
{
    amg8833_t sensor = { .fd = -1 };
    if (amg8833_open(&sensor, o->i2c_path, o->addr) == -1) return EXIT_FAILURE;

    struct sigaction sa; memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop_signal;
    sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL);

    FILE *dumpf = NULL;
    if (o->dump != NULL) {
        dumpf = fopen(o->dump, "wb");    /* scratch viewer file: ok to overwrite */
        if (dumpf == NULL) {
            fprintf(stderr, "[gesture_live] cannot open --dump %s: %s\n",
                    o->dump, strerror(errno));
        } else {
            rec_header_t hdr; memset(&hdr, 0, sizeof(hdr));
            memcpy(hdr.magic, REC_MAGIC, 4);
            hdr.version = REC_VERSION;
            hdr.period_ms = (uint32_t)o->period_ms;
            hdr.record_bytes = (uint32_t)sizeof(rec_frame_t);
            hdr.n_pixels = REC_PIXELS;
            strncpy(hdr.label, "live", REC_LABEL_LEN - 1);
            fwrite(&hdr, sizeof(hdr), 1, dumpf);
            fflush(dumpf);
        }
    }

    pipeline_t p; pipeline_init(&p);
    const int64_t period_ns = (int64_t)o->period_ms * 1000000LL;
    int64_t next_ns = mono_ns();
    const unsigned long total = o->duration_s > 0
        ? (unsigned long)ceil(o->duration_s * 1000.0 / (double)o->period_ms)
        : (unsigned long)-1;

    printf("[gesture_live] sensor %s@0x%02x  period=%ldms  prob_thresh=%.2f  "
           "hysteresis=%d  lockout=%ldms  infer_every=%d\n",
           o->i2c_path, o->addr, o->period_ms, o->prob_thresh, o->hysteresis_n,
           o->lockout_ms, o->infer_every);
    printf("[gesture_live] collecting background (%u frames) -- keep hands out of view\n", BG_FRAMES);

    for (unsigned long n = 0; n < total && !s_stop; n++) {
        next_ns += period_ns;
        if (sleep_until_ns(next_ns) == -1) break;
        float px[AMG8833_PIXELS];
        if (amg8833_read_frame(&sensor, px) == -1) {
            fprintf(stderr, "[gesture_live] sensor read failed: %s\n", strerror(errno));
            break;
        }
        int64_t now_ns = mono_ns();
        if (dumpf != NULL) {
            rec_frame_t fr; memset(&fr, 0, sizeof(fr));
            fr.t_ns = (uint64_t)now_ns;
            memcpy(fr.px, px, sizeof(fr.px));
            fwrite(&fr, sizeof(fr), 1, dumpf);
            fflush(dumpf);
        }
        int had_bg = p.have_bg;
        int pushed = pipeline_feed(&p, px, (uint64_t)now_ns);
        if (!had_bg && p.have_bg)
            printf("[gesture_live] background ready, running\n");
        if (pushed && p.have_bg) {
            int do_infer = ((p.frame_idx % (unsigned)o->infer_every) == 0);
            handle_window(&p, now_ns, do_infer);
        }
        p.frame_idx++;
    }

    if (dumpf != NULL) fclose(dumpf);
    amg8833_close(&sensor);
    return EXIT_SUCCESS;
}

static int run_replay(const options_t *o)
{
    FILE *f = fopen(o->replay, "rb");
    if (f == NULL) { fprintf(stderr, "cannot open %s: %s\n", o->replay, strerror(errno)); return EXIT_FAILURE; }
    rec_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, REC_MAGIC, 4) != 0) {
        fprintf(stderr, "bad file header\n"); fclose(f); return EXIT_FAILURE;
    }
    char label[REC_LABEL_LEN + 1]; memcpy(label, hdr.label, REC_LABEL_LEN); label[REC_LABEL_LEN] = 0;
    printf("[gesture_replay] %s  label=\"%s\"  period=%ums\n", o->replay, label, hdr.period_ms);

    pipeline_t p; pipeline_init(&p);
    rec_frame_t fr;
    unsigned long n = 0;
    while (fread(&fr, sizeof(fr), 1, f) == 1) {
        if (pipeline_feed(&p, fr.px, fr.t_ns) && p.have_bg) {
            int do_infer = ((p.frame_idx % (unsigned)o->infer_every) == 0);
            handle_window(&p, (int64_t)fr.t_ns, do_infer);
        }
        p.frame_idx++; n++;
    }
    fclose(f);

    printf("[gesture_replay] %lu frames replayed, label=\"%s\"\n", n, label);
    unsigned total_triggers = 0;
    for (int c = 0; c < CLS_N; c++) total_triggers += s_trigger_count[c];
    int is_idle_like = (strstr(label, "none") != NULL || strstr(label, "empty") != NULL ||
                        strstr(label, "test") != NULL);
    if (is_idle_like) {
        double hours = (double)n * (hdr.period_ms / 1000.0) / 3600.0;
        double per_hour = hours > 0 ? total_triggers / hours : 0.0;
        printf("[gesture_replay] false activations: %u over %.4f h  (%.2f/hour)\n",
               total_triggers, hours, per_hour);
    } else {
        printf("[gesture_replay] triggers: %u (true label \"%s\")\n", total_triggers, label);
    }
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);  /* line-buffer stdout so a remote
        viewer tailing our output over ssh sees each [gesture] line as it
        happens, instead of only in bursts whenever the block buffer fills */

    options_t o;
    if (parse_args(argc, argv, &o) == -1) { usage(argv[0]); return EXIT_FAILURE; }

    s_infer_us = malloc(MAX_LOG * sizeof(double));
    s_decision_lat_ms = malloc(MAX_LOG * sizeof(double));
    if (s_infer_us == NULL || s_decision_lat_ms == NULL) {
        fprintf(stderr, "out of memory\n"); return EXIT_FAILURE;
    }
    g_prob_thresh = o.prob_thresh;
    g_hysteresis_n = o.hysteresis_n;
    g_lockout_ns = (int64_t)o.lockout_ms * 1000000LL;
    g_trigger_mode = o.trigger;
    g_filter_mode = o.filter;
    g_fft_cutoff_bin = o.fft_cutoff_bin;
    g_period_ms = o.period_ms;

    int rc = o.replay ? run_replay(&o) : run_live(&o);

    printf("\n[gesture] -- summary --\n");
    print_stats("inference time (us)", s_infer_us, s_infer_n);
    print_stats("decision latency (ms)", s_decision_lat_ms, s_decision_n);
    printf("rule/ML agreement: %u/%u (%.1f%%)\n", s_rule_agree, s_rule_total,
           s_rule_total ? 100.0 * s_rule_agree / s_rule_total : 0.0);
    printf("triggers by class:");
    for (int c = 0; c < CLS_N; c++) printf("  %s=%u", CLS_NAMES[c], s_trigger_count[c]);
    printf("\n");

    free(s_infer_us); free(s_decision_lat_ms);
    return rc;
}

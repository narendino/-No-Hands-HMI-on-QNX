/* ==========================================================================
 * gesture_engine.c -- gesture classifier as a separate QNX process from the
 * sensor. Connects to sensor_svc by name (name_open, the same pattern
 * client.c uses for the FFT server) and long-polls it for frames; never
 * touches /dev/i2c1 itself. Runs the same rule-based centroid-displacement
 * classifier as gesture_main.c's --trigger rule mode (see RESULTS.md for
 * why rule, not the ML model, is what this project actually ships), with
 * the same background-subtraction + filter + hysteresis + lockout
 * structure, and the same optional FFT low-pass filter (fft_filter.c).
 *
 * This is a second, architecturally distinct way to run the same gesture
 * logic: one process (sensor_svc) owns the hardware and can be restarted
 * independently of this one, which owns the decision logic. Compare to
 * gesture_live, which does both in a single process.
 *
 * usage: gesture_engine [--lockout-ms 1000] [--filter movavg|fft]
 *                        [--connect-timeout-s 10]
 * ==========================================================================*/
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <sys/dispatch.h>
#include <sys/neutrino.h>

#include "amg8833.h"
#include "fft_filter.h"
#include "sensor_ipc.h"

#define WIN_LEN      16u
#define BG_FRAMES     8u
#define PIX_THR      0.7f
#define MIN_ENERGY   1.5f
#define MIN_DISP     1.5f

typedef enum { CLS_LEFT, CLS_RIGHT, CLS_UP, CLS_DOWN, CLS_NONE, CLS_N } cls_t;
static const char *CLS_NAMES[CLS_N] = {
    "swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"
};

static int64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* Same algorithm as gesture_main.c's rule_classify() / feasibility.py's
 * rule_classify() -- see RESULTS.md for the up/down sign-convention fix. */
static cls_t rule_classify(const float win[WIN_LEN][AMG8833_PIXELS])
{
    float cx[WIN_LEN], cy[WIN_LEN];
    int n_ok = 0;

    for (unsigned t = 0; t < WIN_LEN; t++) {
        float e = 0.0f, sx = 0.0f, sy = 0.0f;
        for (unsigned p = 0; p < AMG8833_PIXELS; p++) {
            float m = win[t][p] - PIX_THR;
            if (m <= 0.0f) continue;
            unsigned row = p / 8u, col = p % 8u;
            e += m; sx += m * (float)col; sy += m * (float)row;
        }
        if (e >= MIN_ENERGY) { cx[n_ok] = sx / e; cy[n_ok] = sy / e; n_ok++; }
    }
    if (n_ok < 3) return CLS_NONE;

    int k = n_ok / 4; if (k < 2) k = 2; if (k > n_ok) k = n_ok;
    float sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
    for (int i = 0; i < k; i++)           { sx0 += cx[i];           sy0 += cy[i]; }
    for (int i = n_ok - k; i < n_ok; i++) { sx1 += cx[i];           sy1 += cy[i]; }
    float dx = sx1 / k - sx0 / k, dy = sy1 / k - sy0 / k;

    if (fabsf(dx) < MIN_DISP && fabsf(dy) < MIN_DISP) return CLS_NONE;
    if (fabsf(dx) >= fabsf(dy)) return dx > 0 ? CLS_RIGHT : CLS_LEFT;
    return dy > 0 ? CLS_UP : CLS_DOWN;   /* sign-fixed, see RESULTS.md */
}

typedef struct {
    float    bg[AMG8833_PIXELS];
    int      have_bg;
    unsigned n_bg_collected;
    float    bg_accum[BG_FRAMES][AMG8833_PIXELS];

    int      have_prev;
    float    prev_raw[AMG8833_PIXELS];
    float    cur_raw[AMG8833_PIXELS];

    fft_filter_t fftf;
    int          use_fft;

    float    win[WIN_LEN][AMG8833_PIXELS];
    unsigned win_count;
    unsigned win_head;

    int      hys_class;
    int      hys_count;
    int64_t  lockout_until_ns;
} pipeline_t;

static void pipeline_init(pipeline_t *p, int use_fft, unsigned cutoff_bin)
{
    memset(p, 0, sizeof(*p));
    p->hys_class = -1;
    p->use_fft = use_fft;
    if (use_fft) fft_filter_init(&p->fftf, cutoff_bin);
}

static void push_filtered(pipeline_t *p, const float filt[AMG8833_PIXELS])
{
    memcpy(p->win[p->win_head], filt, sizeof(p->win[0]));
    p->win_head = (p->win_head + 1) % WIN_LEN;
    if (p->win_count < WIN_LEN) p->win_count++;
}

static void win_at(const pipeline_t *p, unsigned i, float out[AMG8833_PIXELS])
{
    unsigned idx = (p->win_head + WIN_LEN - p->win_count + i) % WIN_LEN;
    memcpy(out, p->win[idx], sizeof(p->win[0]));
}

/* Returns 1 if a full WIN_LEN window is now available. */
static int pipeline_feed(pipeline_t *p, const float raw[AMG8833_PIXELS])
{
    if (!p->have_bg) {
        memcpy(p->bg_accum[p->n_bg_collected], raw, sizeof(p->bg_accum[0]));
        p->n_bg_collected++;
        if (p->n_bg_collected == BG_FRAMES) {
            float tmp[BG_FRAMES];
            for (unsigned px = 0; px < AMG8833_PIXELS; px++) {
                for (unsigned f = 0; f < BG_FRAMES; f++) tmp[f] = p->bg_accum[f][px];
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

    if (p->use_fft) {
        float filt[AMG8833_PIXELS];
        if (!fft_filter_push(&p->fftf, sub, filt)) return 0;
        push_filtered(p, filt);
        return 1;
    }

    if (!p->have_prev) {
        memcpy(p->prev_raw, sub, sizeof(sub));
        memcpy(p->cur_raw, sub, sizeof(sub));
        p->have_prev = 1;
        push_filtered(p, sub);
        return 1;
    }

    float filt[AMG8833_PIXELS];
    for (unsigned px = 0; px < AMG8833_PIXELS; px++)
        filt[px] = (p->prev_raw[px] + p->cur_raw[px] + sub[px]) / 3.0f;
    push_filtered(p, filt);
    memcpy(p->prev_raw, p->cur_raw, sizeof(sub));
    memcpy(p->cur_raw, sub, sizeof(sub));
    return 1;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);

    long   lockout_ms = 1000;
    const char *filter = "movavg";
    unsigned fft_cutoff_bin = 4u;
    long   connect_timeout_s = 10;

    for (int i = 1; i + 1 < argc; i += 2) {
        if      (strcmp(argv[i], "--lockout-ms") == 0)        lockout_ms = atol(argv[i + 1]);
        else if (strcmp(argv[i], "--filter") == 0)             filter = argv[i + 1];
        else if (strcmp(argv[i], "--fft-cutoff-bin") == 0)     fft_cutoff_bin = (unsigned)atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--connect-timeout-s") == 0)  connect_timeout_s = atol(argv[i + 1]);
    }
    int use_fft = (strcmp(filter, "fft") == 0);

    int coid = -1;
    int64_t deadline_ns = mono_ns() + connect_timeout_s * 1000000000LL;
    while (mono_ns() < deadline_ns) {
        coid = name_open(SENSOR_SERVICE_NAME, 0);
        if (coid != -1) break;
        usleep(200000);
    }
    if (coid == -1) {
        fprintf(stderr, "[gesture_engine] could not connect to \"%s\" after %lds "
                "-- is sensor_svc running?\n", SENSOR_SERVICE_NAME, connect_timeout_s);
        return EXIT_FAILURE;
    }
    printf("[gesture_engine] connected to \"%s\"  lockout=%ldms  filter=%s\n",
           SENSOR_SERVICE_NAME, lockout_ms, filter);

    pipeline_t p;
    pipeline_init(&p, use_fft, fft_cutoff_bin);
    uint32_t last_seq = 0;
    int printed_bg_ready = 0;
    unsigned trigger_count[CLS_N] = { 0 };

    for (;;) {
        sensor_req_t req = { .last_seq = last_seq };
        sensor_reply_t rep;
        if (MsgSend(coid, &req, sizeof(req), &rep, sizeof(rep)) == -1) {
            fprintf(stderr, "[gesture_engine] MsgSend failed: %s -- sensor_svc gone?\n",
                    strerror(errno));
            break;
        }
        if (rep.seq == 0 || rep.seq == last_seq) continue;   /* nothing new yet */
        last_seq = rep.seq;

        int had_bg = p.have_bg;
        int got_window = pipeline_feed(&p, rep.px);
        if (!had_bg && p.have_bg) printf("[gesture_engine] background ready, running\n");
        (void)printed_bg_ready;
        if (!got_window || p.win_count < WIN_LEN) continue;

        float win[WIN_LEN][AMG8833_PIXELS];
        for (unsigned t = 0; t < WIN_LEN; t++) win_at(&p, t, win[t]);
        cls_t cls = rule_classify(win);
        int64_t now_ns = (int64_t)rep.t_ns;

        int is_candidate = (cls != CLS_NONE);
        if (now_ns < p.lockout_until_ns) {
            p.hys_class = -1; p.hys_count = 0;
        } else if (is_candidate && (int)cls == p.hys_class) {
            p.hys_count++;
        } else if (is_candidate) {
            p.hys_class = (int)cls; p.hys_count = 1;
        } else {
            p.hys_class = -1; p.hys_count = 0;
        }

        if (is_candidate && p.hys_count >= 2) {
            trigger_count[cls]++;
            printf("[gesture] t=%.3fs  GESTURE=%-12s (via sensor_svc, seq=%u)\n",
                   (double)now_ns / 1.0e9, CLS_NAMES[cls], rep.seq);
            p.lockout_until_ns = now_ns + lockout_ms * 1000000LL;
            p.hys_class = -1; p.hys_count = 0;
        }
    }

    name_close(coid);
    return EXIT_SUCCESS;
}

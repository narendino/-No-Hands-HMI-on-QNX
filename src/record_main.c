/* ============================================================================
 * record_main.c -- amg_record: logs AMG8833 frames to a file for gesture ML.
 *
 * Standalone: it needs only amg8833.c (and thermal.c for --source synthetic),
 * not the FFT server, so a recording session has no other moving parts.
 *
 * Frames are read on a fixed-rate timeline (absolute deadlines, so the period
 * does not drift) and written as rec_frame_t records (see record_format.h).
 * At the end it prints sampling-jitter statistics: useful evidence for the
 * report, and a check that the 10 Hz cadence is really being held.
 *
 * Cue mode: with --cue-count N the program prints READY / GO lines (and a
 * terminal bell) every --cue-period-ms, after a --lead-ms lead-in. The frame
 * on which GO is shown gets REC_FLAG_CUE, so the training code knows exactly
 * where each gesture was meant to start and no hand-labelling is needed.
 *
 * Usage:
 *   amg_record --out FILE [--label NAME] [--source sensor|synthetic]
 *              [--i2c /dev/i2c1] [--addr 0x69] [--period-ms 100]
 *              [--frames N | --duration-s S]
 *              [--cue-count N --cue-period-ms 3000 --lead-ms 3000 --tail-ms 1500]
 *
 * An existing output file is never overwritten.
 * ==========================================================================*/

#if !defined(__QNX__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "amg8833.h"
#include "record_format.h"
#include "thermal.h"

typedef enum { SRC_SENSOR, SRC_SYNTHETIC } source_t;

#define SEQ_MAX  32u

typedef struct {
    source_t      source;
    const char   *i2c_path;
    uint32_t      addr;
    const char   *out;
    const char   *label;
    long          period_ms;
    unsigned long frames;        /* 0 = derive from the other options */
    double        duration_s;    /* 0 = derive from the cue schedule  */
    unsigned long cue_count;
    long          cue_period_ms;
    long          lead_ms;
    long          tail_ms;

    /* --sequence a,b,c,... : a real back-to-back sequence of different
     * gestures in one file (see record_format.h's REC_CUE_CLASS_* comment).
     * Overrides --label (set to the "sequence" sentinel) and --cue-count
     * (set to the sequence length). Lets a recording capture the natural
     * transition motion between two different real gestures, which no
     * single-label recording ever contains. */
    unsigned      seq_n;
    uint8_t       seq_class[SEQ_MAX];   /* 0..4, see REC_CUE_CLASS_* comment */
    const char   *seq_names[SEQ_MAX];
} options_t;

static const char *SEQ_CLASS_NAMES[5] = {
    "swipe_left", "swipe_right", "swipe_up", "swipe_down", "none"
};

/* Returns 0..4 per SEQ_CLASS_NAMES, or -1 if name is not recognized. */
static int seq_class_id(const char *name)
{
    for (int i = 0; i < 5; i++)
        if (strcmp(name, SEQ_CLASS_NAMES[i]) == 0) return i;
    return -1;
}

/* Parses "swipe_left,swipe_right,swipe_up" into o->seq_class[]/seq_names[].
 * Returns 0 on success, -1 on a bad token or too many entries. */
static int parse_sequence(const char *s, options_t *o)
{
    char buf[512];
    if (strlen(s) >= sizeof(buf)) return -1;
    strcpy(buf, s);
    o->seq_n = 0;
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok != NULL; tok = strtok_r(NULL, ",", &save)) {
        if (o->seq_n >= SEQ_MAX) return -1;
        int id = seq_class_id(tok);
        if (id < 0) return -1;
        o->seq_class[o->seq_n] = (uint8_t)id;
        o->seq_names[o->seq_n] = SEQ_CLASS_NAMES[id];
        o->seq_n++;
    }
    return o->seq_n > 0 ? 0 : -1;
}

static volatile sig_atomic_t s_stop = 0;

static void on_stop_signal(int sig)
{
    (void)sig;
    s_stop = 1;     /* interrupts clock_nanosleep() with EINTR */
}

static int64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* Sleeps until an absolute CLOCK_MONOTONIC time. 0 = reached, -1 = stopped
 * (Ctrl-C) or failed. */
static int sleep_until_ns(int64_t abs_ns)
{
    struct timespec ts;
    ts.tv_sec  = (time_t)(abs_ns / 1000000000LL);
    ts.tv_nsec = (long)(abs_ns % 1000000000LL);
    for (;;) {
        int rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
        if (rc == 0)
            return 0;
        if (rc == EINTR) {
            if (s_stop) return -1;
            continue;
        }
        errno = rc;
        return -1;
    }
}

/* ---------------------------------------------------------------------- */
static void usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s --out FILE [--label NAME] [--source sensor|synthetic]\n"
        "          [--i2c /dev/i2c1] [--addr 0x69] [--period-ms 100]\n"
        "          [--frames N | --duration-s S]\n"
        "          [--cue-count N [--cue-period-ms 3000] [--lead-ms 3000] [--tail-ms 1500]]\n"
        "          [--sequence swipe_left,swipe_right,...  (overrides --label/--cue-count;\n"
        "                       one real back-to-back gesture sequence, same cue timing)]\n",
        prog);
}

static int parse_args(int argc, char **argv, options_t *o)
{
    o->source        = SRC_SENSOR;
    o->i2c_path      = "/dev/i2c1";
    o->addr          = AMG8833_I2C_ADDR;
    o->out           = NULL;
    o->label         = "unlabeled";
    o->period_ms     = 100;
    o->frames        = 0;
    o->duration_s    = 0.0;
    o->cue_count     = 0;
    o->cue_period_ms = 3000;
    o->lead_ms       = 3000;
    o->tail_ms       = 1500;
    o->seq_n         = 0;

    for (int i = 1; i < argc; i += 2) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (v == NULL) return -1;                 /* every option takes a value */

        if      (strcmp(a, "--out") == 0)           o->out = v;
        else if (strcmp(a, "--label") == 0)         o->label = v;
        else if (strcmp(a, "--i2c") == 0)           o->i2c_path = v;
        else if (strcmp(a, "--addr") == 0)          o->addr = (uint32_t)strtoul(v, NULL, 0);
        else if (strcmp(a, "--period-ms") == 0)     o->period_ms = atol(v);
        else if (strcmp(a, "--frames") == 0)        o->frames = strtoul(v, NULL, 0);
        else if (strcmp(a, "--duration-s") == 0)    o->duration_s = atof(v);
        else if (strcmp(a, "--cue-count") == 0)     o->cue_count = strtoul(v, NULL, 0);
        else if (strcmp(a, "--cue-period-ms") == 0) o->cue_period_ms = atol(v);
        else if (strcmp(a, "--lead-ms") == 0)       o->lead_ms = atol(v);
        else if (strcmp(a, "--tail-ms") == 0)       o->tail_ms = atol(v);
        else if (strcmp(a, "--sequence") == 0) {
            if (parse_sequence(v, o) == -1) return -1;
        } else if (strcmp(a, "--source") == 0) {
            if      (strcmp(v, "sensor")    == 0) o->source = SRC_SENSOR;
            else if (strcmp(v, "synthetic") == 0) o->source = SRC_SYNTHETIC;
            else return -1;
        } else {
            return -1;
        }
    }

    if (o->seq_n > 0) {
        o->label     = REC_SEQUENCE_LABEL;
        o->cue_count = o->seq_n;
    }

    if (o->out == NULL)                              return -1;
    if (o->period_ms < 50)                           return -1;   /* sensor makes 10 fps at most */
    if (strlen(o->label) >= REC_LABEL_LEN)           return -1;
    if (o->cue_count > 0 && o->cue_period_ms < 500)  return -1;
    if (o->lead_ms < 0 || o->tail_ms < 0)            return -1;
    if (o->frames == 0 && o->duration_s <= 0.0 && o->cue_count == 0) return -1;
    return 0;
}

static unsigned long total_frames(const options_t *o)
{
    if (o->frames > 0)
        return o->frames;
    double ms;
    if (o->duration_s > 0.0)
        ms = o->duration_s * 1000.0;
    else
        ms = (double)o->lead_ms + (double)o->cue_count * (double)o->cue_period_ms
           + (double)o->tail_ms;
    return (unsigned long)ceil(ms / (double)o->period_ms);
}

/* ---------------------------------------------------------------------- */
static int cmp_i32(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static void print_jitter_stats(int32_t *jit_us, unsigned long n, unsigned long late,
                               long period_ms)
{
    if (n == 0) return;
    double sum = 0.0;
    for (unsigned long i = 0; i < n; i++) sum += (double)jit_us[i];
    qsort(jit_us, n, sizeof(jit_us[0]), cmp_i32);
    fprintf(stderr,
            "[record] wake-up jitter (us): mean %.0f  p50 %d  p99 %d  max %d"
            "   (frames later than %ld ms: %lu)\n",
            sum / (double)n, jit_us[n / 2], jit_us[(n * 99) / 100], jit_us[n - 1],
            period_ms / 2, late);
}

/* Creates the output file; refuses to overwrite. */
static FILE *open_output(const char *path)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd == -1) {
        fprintf(stderr, "[record] cannot create %s: %s%s\n", path, strerror(errno),
                errno == EEXIST ? " (will not overwrite)" : "");
        return NULL;
    }
    FILE *f = fdopen(fd, "wb");
    if (f == NULL) {
        fprintf(stderr, "[record] fdopen failed: %s\n", strerror(errno));
        close(fd);
    }
    return f;
}

/* ---------------------------------------------------------------------- */
int main(int argc, char **argv)
{
    options_t o;
    if (parse_args(argc, argv, &o) == -1) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }
    const unsigned long total = total_frames(&o);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop_signal;              /* no SA_RESTART: we want EINTR */
    if (sigaction(SIGINT, &sa, NULL) == -1 || sigaction(SIGTERM, &sa, NULL) == -1) {
        fprintf(stderr, "[record] sigaction failed: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    int exit_code = EXIT_SUCCESS;
    amg8833_t sensor = { .fd = -1 };
    FILE *f = NULL;
    int32_t *jit_us = NULL;

    if (o.source == SRC_SENSOR &&
        amg8833_open(&sensor, o.i2c_path, o.addr) == -1)
        return EXIT_FAILURE;

    f = open_output(o.out);
    if (f == NULL) { exit_code = EXIT_FAILURE; goto cleanup; }

    jit_us = malloc(total * sizeof(jit_us[0]));
    if (jit_us == NULL) {
        fprintf(stderr, "[record] out of memory\n");
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    rec_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, REC_MAGIC, 4);
    hdr.version       = REC_VERSION;
    hdr.period_ms     = (uint32_t)o.period_ms;
    hdr.record_bytes  = (uint32_t)sizeof(rec_frame_t);
    hdr.cue_period_ms = o.cue_count > 0 ? (uint32_t)o.cue_period_ms : 0u;
    hdr.n_pixels      = REC_PIXELS;
    strncpy(hdr.label, o.label, REC_LABEL_LEN - 1);
    if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) {
        fprintf(stderr, "[record] header write failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    fprintf(stderr, "[record] %s -> %s  label=\"%s\"  %lu frames at %ld ms",
            o.source == SRC_SENSOR ? "sensor" : "synthetic", o.out, o.label,
            total, o.period_ms);
    if (o.cue_count > 0)
        fprintf(stderr, "  (%lu cues, every %ld ms, first after %ld ms)",
                o.cue_count, o.cue_period_ms, o.lead_ms);
    fputc('\n', stderr);

    const int64_t period_ns = (int64_t)o.period_ms * 1000000LL;
    const int64_t t0_ns     = mono_ns();
    int64_t next_ns         = t0_ns;

    float prev_px[REC_PIXELS];
    int   have_prev     = 0;
    unsigned long n_dup = 0, n_late = 0, n_written = 0;
    unsigned long next_ready = 0, next_cue = 0;

    for (unsigned long n = 0; n < total && !s_stop; n++) {
        next_ns += period_ns;
        if (sleep_until_ns(next_ns) == -1) {
            if (!s_stop) {
                fprintf(stderr, "[record] sleep failed: %s\n", strerror(errno));
                exit_code = EXIT_FAILURE;
            }
            break;
        }
        const int64_t now_ns = mono_ns();
        jit_us[n] = (int32_t)((now_ns - next_ns) / 1000);
        if (now_ns - next_ns > period_ns / 2)
            n_late++;

        rec_frame_t fr;
        memset(&fr, 0, sizeof(fr));
        fr.t_ns = (uint64_t)now_ns;

        /* acquire */
        if (o.source == SRC_SENSOR) {
            float px[REC_PIXELS];
            if (amg8833_read_frame(&sensor, px) == -1) {
                fprintf(stderr, "[record] sensor read failed: %s\n", strerror(errno));
                exit_code = EXIT_FAILURE;
                break;
            }
            memcpy(fr.px, px, sizeof(px));
            float amb;
            fr.thermistor_c = (amg8833_read_thermistor(&sensor, &amb) == 0) ? amb : NAN;
        } else {
            float syn[REC_PIXELS];
            thermal_synthetic_frame(syn, (unsigned)n);
            memcpy(fr.px, syn, sizeof(syn));
            fr.thermistor_c = 27.0f;
        }

        if (have_prev && memcmp(prev_px, fr.px, sizeof(prev_px)) == 0) {
            fr.flags |= REC_FLAG_DUP;
            n_dup++;
        }
        memcpy(prev_px, fr.px, sizeof(prev_px));
        have_prev = 1;

        /* cues */
        if (o.cue_count > 0) {
            const double elapsed_ms = (double)(now_ns - t0_ns) / 1.0e6;
            while (next_ready < o.cue_count &&
                   elapsed_ms >= (double)(o.lead_ms + (long)next_ready * o.cue_period_ms) - 1000.0) {
                if (o.seq_n > 0)
                    fprintf(stderr, "    ready... (next: %s)\n", o.seq_names[next_ready]);
                else
                    fprintf(stderr, "    ready...\n");
                next_ready++;
            }
            if (next_cue < o.cue_count &&
                elapsed_ms >= (double)(o.lead_ms + (long)next_cue * o.cue_period_ms)) {
                float mx = fr.px[0];
                for (unsigned i = 1; i < REC_PIXELS; i++)
                    if (fr.px[i] > mx) mx = fr.px[i];
                fr.flags |= REC_FLAG_CUE;
                const char *cue_label = o.label;
                if (o.seq_n > 0) {
                    fr.flags |= (uint32_t)o.seq_class[next_cue] << REC_CUE_CLASS_SHIFT;
                    cue_label = o.seq_names[next_cue];
                }
                fprintf(stderr, "\a>>> GO  %lu/%lu   [%s]   (frame %lu, hottest pixel %.1f C)\n",
                        next_cue + 1, o.cue_count, cue_label, n, (double)mx);
                next_cue++;
            }
        }

        if (fwrite(&fr, sizeof(fr), 1, f) != 1) {
            fprintf(stderr, "[record] write failed: %s\n", strerror(errno));
            exit_code = EXIT_FAILURE;
            break;
        }
        fflush(f);          /* a Ctrl-C or crash loses at most one frame */
        n_written++;
    }

    fprintf(stderr, "[record] %s: %lu frames written, %lu duplicates (sensor not yet updated)\n",
            s_stop ? "stopped" : "done", n_written, n_dup);
    print_jitter_stats(jit_us, n_written, n_late, o.period_ms);

cleanup:
    free(jit_us);
    if (f != NULL && fclose(f) != 0) {
        fprintf(stderr, "[record] close failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
    }
    amg8833_close(&sensor);
    return exit_code;
}

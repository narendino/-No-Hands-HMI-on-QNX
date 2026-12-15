/* ==========================================================================
 * PARALLEL MATRIX TRANSFORMATION AND FFT ACCELERATION SERVER ON QNX NEUTRINO
 * with a Real-Time AMG8833 Thermal Sensor Application
 * A Report submitted for the course
 * 26ELC331 Real Time Operating System using QNX
 *
 * Brief note:
 *   A QNX Neutrino client/server system built on native message passing.
 *   fft_server computes 2D FFTs of 128x128 grids with a pool of 4 worker
 *   threads. fft_thermal reads an AMG8833 8x8 thermal sensor on a Raspberry
 *   Pi 4, sends each frame to the server, fetches the spectrum and shows it
 *   on the console and in a PC browser (viewer.py).
 *
 * Team members:
 *   Agharavendan R  -  CB.EN.U4ELC23002
 *   Narendharan K   -  CB.EN.U4ELC23022
 *   Pradheep N      -  CB.EN.U4ELC23032
 *
 * Date of evaluation: 17 / 10 / 2026
 * --------------------------------------------------------------------------
 * File: thermal_client.c
 * What it does:
 *   fft_thermal process: the application client. On every timer tick it reads
 *   the AMG8833, upsamples to 128x128, sends it to fft_server, fetches the
 *   spectrum, then shows it on the console and/or streams JSON to viewer.py.
 *   Traced build: --trace also writes a step-by-step text file.
 * =========================================================================*/

/* ============================================================================
 * thermal_client.c -- streams thermal frames to the FFT server and shows them
 *
 * Same client/server protocol as client.c (protocol.h is unchanged); only the
 * source of the grid is different:
 *
 *   AMG8833 8x8 (I2C)  ->  bilinear upsample to 128x128  ->  remove mean +
 *   Hann window  ->  MSG_FFT_SUBMIT  ->  (completion pulse)  ->  MSG_FFT_FETCH
 *   ->  central part of the spectrum  ->  JSON line or ANSI heat map
 *
 * One frame is processed per timer tick. The tick is a QNX pulse from a
 * POSIX timer on the same channel that receives the server's completion
 * pulse, so a single MsgReceivePulse() loop handles both.
 *
 * Usage:
 *   fft_thermal [--source sensor|synthetic] [--i2c /dev/i2c1] [--addr 0x69]
 *               [--period-ms 200] [--frames N] [--output ansi|json]
 *               [--listen PORT] [--trace N] [--trace-file PATH]
 *
 *   --source     sensor (default) reads the AMG8833; synthetic generates a
 *                moving hot spot, for use without hardware (VM).
 *   --frames     stop after N frames; 0 (default) runs until Ctrl-C.
 *   --output     ansi (default) draws a heat map in the terminal;
 *                json prints one JSON object per frame, for viewer.py.
 *   --listen     open a TCP port, wait for viewer.py to connect, and send the
 *                JSON frames to it instead of stdout. Lets the program be
 *                started from Momentics while the viewer runs on the PC:
 *                    viewer.py --connect <pi-ip>:PORT
 *                Implies --output json for the viewer; the colour heat map is
 *                still drawn in this program's own terminal/console.
 *                Ends when the viewer disconnects.
 *   --trace N    write a step-by-step text file for the first N frames: raw
 *                sensor bytes, decoded temperatures, the 128x128 grid before
 *                and after conditioning, the messages, timings and the
 *                spectrum. Default file /tmp/fft_thermal_trace.txt.
 *   --trace-file PATH   use PATH for the trace file (implies --trace 1 when
 *                --trace is not given).
 * ==========================================================================*/

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <sys/dispatch.h>
#include <sys/iofunc.h>
#include <sys/neutrino.h>

#include "amg8833.h"
#include "protocol.h"
#include "thermal.h"
#include "trace.h"

/* Pulse code for the frame timer. The server's completion pulse uses
 * FFT_RESULT_PULSE_CODE (_PULSE_CODE_MINAVAIL), so use the next one. */
#define FRAME_TICK_PULSE_CODE   (_PULSE_CODE_MINAVAIL + 1)

/* How long to wait for the server's completion pulse before giving up. */
#define RESULT_TIMEOUT_SEC      10

#define DEFAULT_TRACE_FILE      "/tmp/fft_thermal_trace.txt"

/* buffers reused for every frame: input grid and the server's real/imag result */
static double s_grid[GRID_ROWS][GRID_COLS];
static double s_result_real[GRID_ELEMENTS];
static double s_result_imag[GRID_ELEMENTS];
static double s_trace_before[GRID_ROWS][GRID_COLS];   /* upsampled grid, trace only */

/* set by Ctrl-C / kill; the main loop checks it so it can exit cleanly */
static volatile sig_atomic_t s_stop = 0;

/* signal handler: only sets the flag (the safe thing to do inside a handler) */
static void on_stop_signal(int sig)
{
    (void)sig;
    s_stop = 1;     /* interrupts MsgReceivePulse() with EINTR */
}

/* command-line choices: where frames come from, and how they are shown */
typedef enum { SRC_SENSOR, SRC_SYNTHETIC } source_t;
typedef enum { OUT_ANSI, OUT_JSON } output_t;

typedef struct {
    source_t    source;                             /* real sensor or synthetic frames */
    output_t    output;                             /* ANSI console or JSON lines */
    const char *i2c_path;                           /* I2C device node, /dev/i2c1 */
    uint32_t    addr;                               /* sensor I2C address, 0x69 */
    long        period_ms;                          /* frame period = timer interval */
    unsigned long frames;                           /* stop after N frames, 0 = run forever */
    unsigned    listen_port;   /* 0 = not listening, write to stdout */
    unsigned long trace_frames; /* trace the first N frames; 0 = no trace */
    const char *trace_path;
} options_t;

/* What run_fft_job() noticed about one job, kept so the trace can be written
 * after the job instead of during it. */
typedef struct {
    uint64_t         t_send, t_ack, t_pulse, t_fetch;
    fft_submit_hdr_t hdr;
    fft_submit_ack_t submit_ack;
    fft_fetch_hdr_t  fetch_hdr;
    fft_fetch_ack_t  fetch_ack;
} job_trace_t;

/* ---------------------------------------------------------------------- */
/* Reads the command-line options into options_t (defaults: sensor, ANSI,
 * /dev/i2c1, 0x69, 200 ms period). */
static int parse_args(int argc, char **argv, options_t *o)
{
    o->source    = SRC_SENSOR;
    o->output    = OUT_ANSI;
    o->i2c_path  = "/dev/i2c1";
    o->addr      = AMG8833_I2C_ADDR;
    o->period_ms = 200;
    o->frames    = 0;
    o->listen_port = 0;
    o->trace_frames = 0;
    o->trace_path   = DEFAULT_TRACE_FILE;

    /* every option is a pair: --name value */
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;

        if (strcmp(a, "--source") == 0 && v) {
            if      (strcmp(v, "sensor")    == 0) o->source = SRC_SENSOR;
            else if (strcmp(v, "synthetic") == 0) o->source = SRC_SYNTHETIC;
            else return -1;
        } else if (strcmp(a, "--output") == 0 && v) {
            if      (strcmp(v, "ansi") == 0) o->output = OUT_ANSI;
            else if (strcmp(v, "json") == 0) o->output = OUT_JSON;
            else return -1;
        } else if (strcmp(a, "--i2c") == 0 && v) {
            o->i2c_path = v;
        } else if (strcmp(a, "--addr") == 0 && v) {
            o->addr = (uint32_t)strtoul(v, NULL, 0);
        } else if (strcmp(a, "--period-ms") == 0 && v) {
            o->period_ms = atol(v);
            if (o->period_ms < 20) return -1;       /* reject periods that are too short */
        } else if (strcmp(a, "--frames") == 0 && v) {
            o->frames = strtoul(v, NULL, 0);
        } else if (strcmp(a, "--listen") == 0 && v) {
            unsigned long port = strtoul(v, NULL, 0);
            if (port == 0 || port > 65535) return -1;  /* valid TCP port */
            o->listen_port = (unsigned)port;
            o->output = OUT_JSON;                   /* --listen implies JSON for the viewer */
        } else if (strcmp(a, "--trace") == 0 && v) {
            o->trace_frames = strtoul(v, NULL, 0);
        } else if (strcmp(a, "--trace-file") == 0 && v) {
            o->trace_path = v;
            if (o->trace_frames == 0) o->trace_frames = 1;
        } else {
            return -1;
        }
        i++;    /* every option takes a value */
    }
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Same as client.c: name_open() only, retried for CONNECT_TIMEOUT_SEC. */
static int connect_with_timeout(void)
{
    struct timespec deadline, now;
    /* deadline = now + 10 s */
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) == -1) {
        fprintf(stderr, "[thermal] clock_gettime failed: %s\n", strerror(errno));
        return -1;
    }
    deadline.tv_sec += CONNECT_TIMEOUT_SEC;

    for (;;) {
        /* look the server up by name; returns a connection id (coid) or -1 */
        int coid = name_open(SERVER_NAME, 0);
        if (coid != -1)
            return coid;

        /* ENOENT = server not registered yet -> retry; any other error is fatal */
        if (errno != ENOENT) {
            fprintf(stderr, "[thermal] name_open(\"%s\") failed: %s\n", SERVER_NAME, strerror(errno));
            return -1;
        }
        if (clock_gettime(CLOCK_MONOTONIC, &now) == -1) {
            fprintf(stderr, "[thermal] clock_gettime failed: %s\n", strerror(errno));
            return -1;
        }
        if (now.tv_sec > deadline.tv_sec ||
            (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) {
            fprintf(stderr, "[thermal] timed out after %d s waiting for \"%s\"\n",
                    CONNECT_TIMEOUT_SEC, SERVER_NAME);
            return -1;
        }
        /* wait 200 ms, then try again */
        struct timespec req = { .tv_sec = 0, .tv_nsec = (long)CONNECT_RETRY_MS * 1000000L };
        while (nanosleep(&req, &req) == -1 && errno == EINTR) {
        }
    }
}

/* ---------------------------------------------------------------------- */
/* Opens a listening TCP socket on the port. Returns the fd or -1. */
static int open_listener(unsigned port)
{
    /* create a TCP socket */
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == -1) {
        fprintf(stderr, "[thermal] socket failed: %s\n", strerror(errno));
        return -1;
    }
    int yes = 1;
    /* allow restarting the program on the same port right away */
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)) == -1) {
        fprintf(stderr, "[thermal] setsockopt failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);       /* accept connections on any interface */
    addr.sin_port        = htons((uint16_t)port);
    /* attach the socket to the chosen port */
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
        fprintf(stderr, "[thermal] bind to port %u failed: %s\n", port, strerror(errno));
        close(fd);
        return -1;
    }
    /* start listening (backlog 1: only viewer.py connects) */
    if (listen(fd, 1) == -1) {
        fprintf(stderr, "[thermal] listen failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

/* Waits for the viewer to connect; returns a stdio stream for writing to it,
 * or NULL on error / Ctrl-C. */
static FILE *accept_viewer(int listen_fd)
{
    for (;;) {
        if (s_stop) return NULL;
        /* block until viewer.py connects */
        int conn = accept(listen_fd, NULL, NULL);
        if (conn == -1) {
            if (errno == EINTR) continue;     /* loop re-checks s_stop */
            fprintf(stderr, "[thermal] accept failed: %s\n", strerror(errno));
            return NULL;
        }
        /* wrap the socket in a stdio stream so fprintf() can write the JSON lines */
        FILE *f = fdopen(conn, "w");
        if (f == NULL) {
            fprintf(stderr, "[thermal] fdopen failed: %s\n", strerror(errno));
            close(conn);
            return NULL;
        }
        fprintf(stderr, "[thermal] viewer connected\n");
        return f;
    }
}

/* ---------------------------------------------------------------------- */
/* Waits for one pulse with the given code, ignoring others, for at most
 * timeout_sec. Returns 0 on success, -1 on timeout/error/stop (errno set;
 * ETIMEDOUT on timeout, EINTR if Ctrl-C). */
static int wait_for_pulse(int chid, int code, int timeout_sec)
{
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start) == -1)
        return -1;

    for (;;) {
        if (s_stop) { errno = EINTR; return -1; }

        if (clock_gettime(CLOCK_MONOTONIC, &now) == -1)
            return -1;
        /* time left = timeout minus time already waited (ignored pulses must not
         * extend the total wait) */
        int64_t elapsed_ns = (int64_t)(now.tv_sec - start.tv_sec) * 1000000000LL
                           + (now.tv_nsec - start.tv_nsec);
        int64_t remaining_ns = (int64_t)timeout_sec * 1000000000LL - elapsed_ns;
        if (remaining_ns <= 0) { errno = ETIMEDOUT; return -1; }

        /* Applies to the next blocking call only: if no pulse arrives in
         * time, MsgReceivePulse() fails with ETIMEDOUT. */
        uint64_t timeout_ns = (uint64_t)remaining_ns;
        if (TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE, NULL, &timeout_ns, NULL) == -1)
            return -1;

        struct _pulse pulse;
        /* block until a pulse arrives (or the TimerTimeout above expires) */
        if (MsgReceivePulse(chid, &pulse, sizeof(pulse), NULL) == -1) {
            if (errno == EINTR) continue;     /* loop re-checks s_stop */
            return -1;                        /* includes ETIMEDOUT */
        }
        /* the pulse we are waiting for -> success; other codes are dropped */
        if (pulse.code == code)
            return 0;
        /* a frame tick while a job is in flight: ignored on purpose, the
         * next tick after this frame is finished starts the next frame */
    }
}

/* ---------------------------------------------------------------------- */
/* Submits s_grid and fetches the spectrum into s_result_*. On success
 * *latency_ms is submit -> completion pulse. */
static int run_fft_job(int coid, int pulse_chid, const struct sigevent *completion_event,
                       double *latency_ms, job_trace_t *jt)
{
    job_trace_t scratch;                 /* used when the caller does not trace */
    if (jt == NULL) jt = &scratch;
    /* the jt->... lines below save timestamps and message copies for the trace
     * file; they do not affect the job */
    memset(jt, 0, sizeof(*jt));

    /* SUBMIT header: type and grid size (the server validates them) and the
     * event the server fires when the job is done */
    fft_submit_hdr_t hdr = {
        .type             = MSG_FFT_SUBMIT,
        .rows             = GRID_ROWS,
        .cols             = GRID_COLS,
        .payload_bytes    = GRID_PAYLOAD_BYTES,
        .completion_event = *completion_event,
    };

    /* SUBMIT message: header + the grid split into 4 chunks, one IOV part each */
    const size_t rows_per_chunk = GRID_ROWS / NUM_WORKER_THREADS;
    iov_t siov[NUM_WORKER_THREADS + 1];
    SETIOV(&siov[0], &hdr, sizeof(hdr));            /* piece 0: the header */
    /* pieces 1..4: 32 rows (32 KB) each, sent straight from s_grid */
    for (unsigned i = 0; i < NUM_WORKER_THREADS; i++)
        SETIOV(&siov[i + 1], &s_grid[i * rows_per_chunk][0],
               rows_per_chunk * GRID_COLS * sizeof(double));

    jt->hdr = hdr;

    /* reply buffer for the server's ack */
    fft_submit_ack_t submit_ack = {0};
    iov_t riov;
    SETIOV(&riov, &submit_ack, sizeof(submit_ack));

    struct timespec t_submit, t_done;
    if (clock_gettime(CLOCK_MONOTONIC, &t_submit) == -1) {  /* latency timer starts */
        fprintf(stderr, "[thermal] clock_gettime failed: %s\n", strerror(errno));
        return -1;
    }

    jt->t_send = trace_now_ns();
    /* send, and block only until the server's ack (not for the FFT) */
    long send_rc = MsgSendv(coid, siov, NUM_WORKER_THREADS + 1, &riov, 1);
    jt->t_ack = trace_now_ns();
    if (send_rc == -1) {
        fprintf(stderr, "[thermal] MsgSendv (submit) failed: %s\n", strerror(errno));
        return -1;
    }
    jt->submit_ack = submit_ack;
    /* the server refused the job (EBUSY, EINVAL ...) */
    if (submit_ack.status != EOK) {
        fprintf(stderr, "[thermal] server rejected the job: %s\n", strerror(submit_ack.status));
        return -1;
    }

    /* wait (max 10 s) for the completion pulse; the FFT runs on the workers */
    if (wait_for_pulse(pulse_chid, FFT_RESULT_PULSE_CODE, RESULT_TIMEOUT_SEC) == -1) {
        if (errno == ETIMEDOUT)
            fprintf(stderr, "[thermal] no completion event within %d s\n", RESULT_TIMEOUT_SEC);
        else if (errno != EINTR)
            fprintf(stderr, "[thermal] waiting for completion failed: %s\n", strerror(errno));
        return -1;
    }
    jt->t_pulse = trace_now_ns();
    if (clock_gettime(CLOCK_MONOTONIC, &t_done) == -1) {
        fprintf(stderr, "[thermal] clock_gettime failed: %s\n", strerror(errno));
        return -1;
    }
    /* latency = submit -> completion pulse, in milliseconds */
    *latency_ms = (t_done.tv_sec - t_submit.tv_sec) * 1000.0
                + (t_done.tv_nsec - t_submit.tv_nsec) / 1.0e6;

    /* FETCH: ask for this job's result. The send side is one piece (the header);
     * the receive side is 3 pieces that the server fills in order. */
    fft_fetch_hdr_t fetch_hdr = { .type = MSG_FFT_FETCH, .job_id = submit_ack.job_id };
    fft_fetch_ack_t fetch_ack = {0};                /* ack buffer: status, rows, cols */
    jt->fetch_hdr = fetch_hdr;
    /* IOV = list of (address, length) memory pieces */
    iov_t fetch_siov, fetch_riov[3];
    SETIOV(&fetch_siov,    &fetch_hdr,    sizeof(fetch_hdr));   /* send: FETCH header */
    SETIOV(&fetch_riov[0], &fetch_ack,    sizeof(fetch_ack));   /* recv 1: ack */
    SETIOV(&fetch_riov[1], s_result_real, GRID_PAYLOAD_BYTES);  /* recv 2: real[] (128 KB) */
    SETIOV(&fetch_riov[2], s_result_imag, GRID_PAYLOAD_BYTES);  /* recv 3: imag[] (128 KB) */

    /* send FETCH and block until the 3-part reply is in our buffers */
    if (MsgSendv(coid, &fetch_siov, 1, fetch_riov, 3) == -1) {
        fprintf(stderr, "[thermal] MsgSendv (fetch) failed: %s\n", strerror(errno));
        return -1;
    }
    jt->t_fetch   = trace_now_ns();
    jt->fetch_ack = fetch_ack;
    /* the server refused (unknown job id or job not finished) */
    if (fetch_ack.status != EOK) {
        fprintf(stderr, "[thermal] FETCH returned an error: %s\n", strerror(fetch_ack.status));
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Trace: what the sensor delivered and what was done to it. */
static void trace_sensor(unsigned long seq, source_t source,
                         const uint8_t raw[AMG8833_RAW_BYTES],
                         const float temps[THERMAL_PIXELS], float ambient_c)
{
    char title[96];
    snprintf(title, sizeof(title), "THERMAL CLIENT TRACE  frame %lu", seq);
    trace_heading(title);

    trace_printf("\n[1] Sensor frame (%s)\n", source == SRC_SENSOR ? "AMG8833 over I2C" : "synthetic moving hot spot");
    if (source == SRC_SENSOR) {
        trace_printf("    128 raw bytes read from registers 0x80..0xFF: for each of the 64 pixels a low byte then a high byte\n");
        trace_printf("    first 16 bytes (pixels 0..7 = row 0):\n     ");
        for (unsigned i = 0; i < 16; i++)
            trace_printf(" %02x", raw[i]);
        trace_printf("\n    each pixel code is a signed 12-bit number (two's complement): code = ((hi & 0x0F) << 8) | lo, minus 4096 if bit 11 is set\n");
        int codes[THERMAL_PIXELS];
        for (unsigned p = 0; p < THERMAL_PIXELS; p++)
            codes[p] = amg8833_raw_code(raw[2 * p], raw[2 * p + 1]);
        trace_matrix_i("    pixel codes (units of 0.25 C):", codes, THERMAL_COLS, 0, 0, THERMAL_ROWS, THERMAL_COLS);
    }
    trace_matrix_f("    temperatures in C (code x 0.25):", temps, THERMAL_COLS, 0, 0, THERMAL_ROWS, THERMAL_COLS);
    float mn, mx, mean;
    thermal_frame_stats(temps, &mn, &mx, &mean);
    trace_printf("    min %.2f C   max %.2f C   mean %.2f C\n", mn, mx, mean);
    if (isnan(ambient_c))
        trace_printf("    thermistor (ambient): not available\n");
    else
        trace_printf("    thermistor (ambient): %.4f C\n", ambient_c);
}

/* Trace: shows the grid before and after mean removal + Hann window. */
static void trace_conditioning(const double *grid_before_window, const double *grid_after)
{
    /* grid_before_window is the bilinear-upsampled grid, grid_after the same
     * buffer content after mean removal and the Hann window. */
    trace_printf("\n[2] Conditioning 8x8 -> %ux%u grid\n", (unsigned)GRID_ROWS, (unsigned)GRID_COLS);
    trace_printf("    a) bilinear upsample: corners map to corners, every output value is a weighted mix of 4 sensor pixels\n");
    trace_stats_d("       upsampled grid", grid_before_window, GRID_ELEMENTS);
    trace_matrix_d("       upsampled, rows 0..3, cols 0..7:", grid_before_window, GRID_COLS, 0, 0, 4, 8);
    trace_matrix_d("       upsampled, centre 4 x 8 (rows 62..65, cols 60..67):", grid_before_window + 62 * GRID_COLS + 60, GRID_COLS, 62, 60, 4, 8);
    trace_printf("    b) mean removed, then 2D Hann window w(r,c) = 0.5(1-cos(2 pi r/N)) * 0.5(1-cos(2 pi c/N)), N = 128\n");
    trace_stats_d("       conditioned grid (the FFT input)", grid_after, GRID_ELEMENTS);
    trace_matrix_d("       conditioned, rows 0..3, cols 0..7 (edges are driven to ~0 by the window):", grid_after, GRID_COLS, 0, 0, 4, 8);
    trace_matrix_d("       conditioned, centre 4 x 8 (rows 62..65, cols 60..67):", grid_after + 62 * GRID_COLS + 60, GRID_COLS, 62, 60, 4, 8);
}

/* Trace: shows the messages, timings and spectrum of one FFT job. */
static void trace_job_and_spectrum(const job_trace_t *jt, double latency_ms,
                                   const float spectrum[SPECTRUM_BINS])
{
    const uint64_t z = jt->t_send;
    const size_t rows_per_chunk = GRID_ROWS / NUM_WORKER_THREADS;

    trace_printf("\n[3] SUBMIT sent with MsgSendv(), %u IOV parts\n", NUM_WORKER_THREADS + 1u);
    trace_printf("    header: type = 0x%x, rows = %u, cols = %u, payload_bytes = %u, completion_event (registered pulse)\n",
                 (unsigned)jt->hdr.type, jt->hdr.rows, jt->hdr.cols, jt->hdr.payload_bytes);
    trace_printf("      part 1  header          %zu bytes\n", sizeof(jt->hdr));
    for (unsigned i = 0; i < NUM_WORKER_THREADS; i++)
        trace_printf("      part %u  grid rows %3zu-%-3zu  %zu bytes\n", i + 2,
                     i * rows_per_chunk, (i + 1) * rows_per_chunk - 1,
                     rows_per_chunk * GRID_COLS * sizeof(double));
    trace_printf("    ack after %.1f us: status = %d (%s), job_id = %u\n",
                 trace_us(jt->t_ack, z), jt->submit_ack.status,
                 strerror(jt->submit_ack.status), jt->submit_ack.job_id);

    trace_printf("\n[4] Completion pulse received %.1f us after the submit (submit -> pulse = %.3f ms)\n",
                 trace_us(jt->t_pulse, z), latency_ms);

    trace_printf("\n[5] FETCH: type = 0x%x, job_id = %u; reply in 3 IOV parts (12 + %zu + %zu bytes), complete at %.1f us\n",
                 (unsigned)jt->fetch_hdr.type, jt->fetch_hdr.job_id,
                 (size_t)GRID_PAYLOAD_BYTES, (size_t)GRID_PAYLOAD_BYTES, trace_us(jt->t_fetch, z));
    trace_printf("    status = %d (%s), rows = %u, cols = %u\n",
                 jt->fetch_ack.status, strerror(jt->fetch_ack.status),
                 jt->fetch_ack.rows, jt->fetch_ack.cols);

    trace_printf("\n[6] Spectrum\n");
    trace_printf("    DC bin F[0][0] = %.4f + %.4fi   (= sum of the conditioned input; the mean was removed before the\n"
                 "    window, and the window then leaves a small positive mean, so it is small compared with a raw frame)\n",
                 s_result_real[0], s_result_imag[0]);
    trace_top_bins(s_result_real, s_result_imag, GRID_ROWS, GRID_COLS, 6);
    trace_printf("    crop sent to the viewer: %u x %u bins around DC, value = log10(1 + |F|), DC at [%u][%u]\n",
                 SPECTRUM_SIDE, SPECTRUM_SIDE, SPECTRUM_HALF, SPECTRUM_HALF);
    trace_matrix_f("    centre 8 x 8 of the crop (rows/cols 12..19):",
                   spectrum + (SPECTRUM_HALF - 4) * SPECTRUM_SIDE + (SPECTRUM_HALF - 4), SPECTRUM_SIDE,
                   SPECTRUM_HALF - 4, SPECTRUM_HALF - 4, 8, 8);
    trace_flush();
}

/* ---------------------------------------------------------------------- */
/* THERMAL CLIENT ENTRY: setup (signals, sensor, connection, pulse channel,
 * timer), then the frame loop. */
int main(int argc, char **argv)
{
    /* read the command line (usage message on error) */
    options_t opt;
    if (parse_args(argc, argv, &opt) == -1) {
        fprintf(stderr,
                "usage: %s [--source sensor|synthetic] [--i2c /dev/i2c1] [--addr 0x69]\n"
                "          [--period-ms 200] [--frames N] [--output ansi|json] [--listen PORT]\n"
                "          [--trace N] [--trace-file PATH]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int exit_code = EXIT_SUCCESS;
    int coid = -1, pulse_chid = -1, pulse_coid = -1;
    /* 1 once the timer exists, so cleanup deletes it */
    int timer_made = 0;
    int listen_fd = -1;
    /* where JSON goes: stdout, or the viewer's socket */
    FILE *out = stdout;
    timer_t timer_id;
    amg8833_t sensor = { .fd = -1 };                /* sensor handle, not open yet */

    /* Ctrl-C / kill only set s_stop, so the cleanup code below still runs */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop_signal;          /* no SA_RESTART: we want EINTR */
    if (sigaction(SIGINT, &sa, NULL) == -1 || sigaction(SIGTERM, &sa, NULL) == -1) {
        fprintf(stderr, "[thermal] sigaction failed: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    /* A viewer that disconnects must not kill the program with SIGPIPE. */
    signal(SIGPIPE, SIG_IGN);

    /* open the trace file when --trace was given */
    if (opt.trace_frames > 0 && trace_open(opt.trace_path) == -1)
        return EXIT_FAILURE;

    /* open and configure the AMG8833 (skipped for --source synthetic) */
    if (opt.source == SRC_SENSOR &&
        amg8833_open(&sensor, opt.i2c_path, opt.addr) == -1)
        return EXIT_FAILURE;

    /* connect to fft_server by name (name_open, retried up to 10 s) */
    coid = connect_with_timeout();
    if (coid == -1) {
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    fprintf(stderr, "[thermal] connected to \"%s\"\n", SERVER_NAME);

    /* private channel that receives both the server's completion pulse and
     * the frame-timer pulse */
    pulse_chid = ChannelCreate(0);
    if (pulse_chid == -1) {
        fprintf(stderr, "[thermal] ChannelCreate failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    /* connection to that channel; both pulse events are sent through this id */
    pulse_coid = ConnectAttach(0, 0, pulse_chid, _NTO_SIDE_CHANNEL, 0);
    if (pulse_coid == -1) {
        fprintf(stderr, "[thermal] ConnectAttach failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    /* Completion event for the server (registered, as in client.c). */
    struct sigevent completion_event;
    SIGEV_PULSE_INIT(&completion_event, pulse_coid, SIGEV_PULSE_PRIO_INHERIT,
                     FFT_RESULT_PULSE_CODE, 0);
    /* register the event with the server, which allows it to fire it later */
    if (MsgRegisterEvent(&completion_event, coid) == -1) {
        fprintf(stderr, "[thermal] MsgRegisterEvent failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    /* Network viewer: wait for it before starting the frame timer, so no
     * ticks pile up while waiting. */
    if (opt.listen_port != 0) {
        listen_fd = open_listener(opt.listen_port);
        if (listen_fd == -1) {
            exit_code = EXIT_FAILURE;
            goto cleanup;
        }
        fprintf(stderr, "[thermal] waiting for viewer on TCP port %u ...\n", opt.listen_port);
        out = accept_viewer(listen_fd);
        if (out == NULL) {
            if (!s_stop) exit_code = EXIT_FAILURE;
            goto cleanup;
        }
    }

    /* Frame timer: a pulse on the same channel every period_ms. */
    struct sigevent tick_event;
    SIGEV_PULSE_INIT(&tick_event, pulse_coid, SIGEV_PULSE_PRIO_INHERIT,
                     FRAME_TICK_PULSE_CODE, 0);
    if (timer_create(CLOCK_MONOTONIC, &tick_event, &timer_id) == -1) {
        fprintf(stderr, "[thermal] timer_create failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    timer_made = 1;

    /* first tick after one period, then repeat every period (it_interval) */
    struct itimerspec its;
    its.it_value.tv_sec     = opt.period_ms / 1000;
    its.it_value.tv_nsec    = (opt.period_ms % 1000) * 1000000L;
    its.it_interval         = its.it_value;
    if (timer_settime(timer_id, 0, &its, NULL) == -1) {
        fprintf(stderr, "[thermal] timer_settime failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    float  temps[THERMAL_PIXELS];                   /* 8x8 frame in deg C */
    float  spectrum[SPECTRUM_BINS];                 /* 32x32 log-magnitude block */
    float  ambient_c = NAN;                         /* sensor's own temperature, NAN = unknown */
    double latency_ms = 0.0;                        /* submit -> completion pulse of the last job */
    unsigned long seq = 0;                          /* frame counter */

    /* The terminal heat map is drawn whenever --output ansi is used, and
     * also in --listen mode, where the JSON goes to the viewer instead. */
    const int draw_console = (opt.output == OUT_ANSI) || (opt.listen_port != 0);

    if (draw_console)
        for (unsigned i = 0; i < THERMAL_ROWS + 1u; i++)   /* room for first redraw */
            fputc('\n', stdout);

    /* FRAME LOOP: one pass per timer tick -> acquire, condition, FFT on server,
     * show */
    while (!s_stop && (opt.frames == 0 || seq < opt.frames)) {
        /* wait for the next frame tick */
        if (wait_for_pulse(pulse_chid, FRAME_TICK_PULSE_CODE, 3600) == -1) {
            if (errno != EINTR)
                fprintf(stderr, "[thermal] waiting for frame tick failed: %s\n", strerror(errno));
            break;
        }

        /* tracing = one of the first N frames asked for with --trace */
        const int tracing = trace_enabled() && seq < opt.trace_frames;
        uint8_t raw[AMG8833_RAW_BYTES] = {0};

        /* 1. acquire */
        if (opt.source == SRC_SENSOR) {
            /* read all 64 pixels over I2C into temps[] (deg C); raw[] keeps the bytes
             * for the trace */
            if (amg8833_read_frame_raw(&sensor, raw, temps) == -1) {
                fprintf(stderr, "[thermal] sensor read failed: %s\n", strerror(errno));
                exit_code = EXIT_FAILURE;
                break;
            }
            if (amg8833_read_thermistor(&sensor, &ambient_c) == -1)
                ambient_c = NAN;              /* ambient is optional info */
        } else {
            /* no sensor: use the moving hot-spot generator */
            thermal_synthetic_frame(temps, (unsigned)seq);
        }
        if (tracing)
            trace_sensor(seq, opt.source, raw, temps, ambient_c);

        /* 2. condition: 8x8 -> 128x128, mean removed, windowed */
        thermal_upsample(temps, &s_grid[0][0], GRID_ROWS, GRID_COLS);  /* 8x8 -> 128x128, smooth */
        if (tracing) {
            /* keep a copy of the upsampled grid; the next step works in place */
            memcpy(s_trace_before, s_grid, sizeof(s_trace_before));
        }
        /* subtract the mean, apply the Hann window */
        thermal_prepare_for_fft(&s_grid[0][0], GRID_ROWS, GRID_COLS);
        if (tracing)
            trace_conditioning(&s_trace_before[0][0], &s_grid[0][0]);

        /* 3. FFT on the server */
        job_trace_t jt;
        if (run_fft_job(coid, pulse_chid, &completion_event, &latency_ms,
                        tracing ? &jt : NULL) == -1) {
            if (!s_stop)
                exit_code = EXIT_FAILURE;
            break;
        }

        /* 4. show */
        /* keep the 32x32 block around DC, log scale */
        thermal_spectrum_crop(s_result_real, s_result_imag, GRID_ROWS, GRID_COLS, spectrum);
        if (tracing)
            trace_job_and_spectrum(&jt, latency_ms, spectrum);
        /* JSON line to stdout or to the viewer's socket */
        if (opt.output == OUT_JSON)
            thermal_print_json(out, seq, latency_ms, ambient_c, temps, spectrum);
        /* colour heat map in this terminal */
        if (draw_console)
            thermal_print_ansi(stdout, seq, latency_ms, temps, 1);
        if (ferror(out)) {                    /* the viewer went away */
            fprintf(stderr, "[thermal] viewer disconnected\n");
            break;
        }
        seq++;
    }

/* release everything created above (also reached from any error via goto) */
cleanup:
    if (out != NULL && out != stdout) fclose(out);
    if (listen_fd != -1)  close(listen_fd);
    if (timer_made)       timer_delete(timer_id);
    if (pulse_coid != -1) ConnectDetach(pulse_coid);
    if (pulse_chid != -1) ChannelDestroy(pulse_chid);
    if (coid != -1)       name_close(coid);
    amg8833_close(&sensor);
    if (trace_enabled())
        fprintf(stderr, "[thermal] trace written to %s\n", opt.trace_path);
    trace_close();
    return exit_code;
}

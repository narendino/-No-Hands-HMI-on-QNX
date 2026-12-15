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
 * File: client.c
 * What it does:
 *   fft_client process: the test client. Sends a synthetic 128x128 grid, waits
 *   for the server's completion pulse, fetches the spectrum and checks the
 *   known peaks against the expected values.
 *   Traced build: --trace also writes a step-by-step text file.
 * =========================================================================*/

/* ============================================================================
 * client.c -- FFT acceleration client
 *
 *   1. Synthesizes a GRID_ROWS x GRID_COLS sensor grid (two superimposed 2D
 *      sinusoids + light noise, so the FFT output has predictable peaks to
 *      verify the result against).
 *   2. Connects to the server by name only (requirement #9), retrying for
 *      up to CONNECT_TIMEOUT_SEC seconds (requirement #7) since name_open()
 *      itself does not block waiting for a server to appear -- it fails
 *      immediately with ENOENT if the name isn't registered yet.
 *   3. Registers a SIGEV_PULSE completion event, then submits the grid as
 *      a multi-part IOV message, one part per worker-thread row block
 *      (requirements #1, #2, #3).
 *   4. Blocks on its own pulse channel until the server's worker pool
 *      finishes and fires the event (requirement #10), then fetches the
 *      frequency-domain result with a multi-part IOV receive that mirrors
 *      the server's 3-part MsgReplyv() byte for byte.
 *
 * Usage:
 *   fft_client                 normal run
 *   fft_client --hold-ms 5000  after the completion pulse, wait 5 s before
 *                              fetching. The job stays unfetched on the
 *                              server, so a second client started during
 *                              that window is rejected with EBUSY.
 *   fft_client --trace         also write a step-by-step text file of this
 *                              run (input samples, message fields, IOV parts,
 *                              timings, result) to /tmp/fft_client_trace.txt
 *   fft_client --trace-file P  same, but write it to the file P
 * ==========================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>
#include <unistd.h>
#include <time.h>
#include <math.h>

#include <sys/neutrino.h>
#include <sys/iofunc.h>
#include <sys/dispatch.h>

#include "protocol.h"
#include "trace.h"

/* Input grid and result buffers.
 *
 * The result is received into two separate arrays instead of one wrapper
 * struct. A struct { fft_fetch_ack_t ack; double real[]; ... } would be
 * padded by the compiler (ack is 12 bytes, double needs 8-byte alignment,
 * so real[] would start at offset 16), while the server sends the ack and
 * the real array back to back with no padding. Receiving into separate
 * buffers with an IOV that matches the server's reply layout removes any
 * dependence on struct padding. */
static double s_grid[GRID_ROWS][GRID_COLS];         /* FFT input: 128 x 128 doubles = 128 KB */
static double s_result_real[GRID_ELEMENTS];         /* spectrum, real part */
static double s_result_imag[GRID_ELEMENTS];         /* spectrum, imaginary part */

#define DEFAULT_TRACE_FILE  "/tmp/fft_client_trace.txt"

/* Counts name_open() calls, for the trace. */
static unsigned s_connect_attempts = 0;

/* ---------------------------------------------------------------------- */
/* Builds the test input: two known sinusoids plus noise. */
static void generate_sensor_grid(void)
{
    /* Two known spatial-frequency components plus light noise, so the FFT
     * magnitude spectrum has predictable peaks to check the result
     * against, rather than just producing an unverifiable blob of numbers. */
    const double amp1 = 3.0, amp2 = 1.5;            /* amplitudes of the two sinusoids */
    const double kx1 = 5.0,  ky1 = 3.0;   /* cycles across the grid */
    const double kx2 = 12.0, ky2 = 20.0;

    srand((unsigned)time(NULL));                    /* seed the noise generator */
    for (uint32_t r = 0; r < GRID_ROWS; r++) {
        for (uint32_t c = 0; c < GRID_COLS; c++) {
            /* x, y = position in the grid scaled to 0..1 */
            double x = (double)c / GRID_COLS;
            double y = (double)r / GRID_ROWS;
            double noise = ((double)rand() / RAND_MAX - 0.5) * 0.2;  /* random noise of +-0.1 */
            /* sample = sinusoid 1 + sinusoid 2 + noise; the known frequencies give
             * sharp, predictable peaks in the FFT */
            s_grid[r][c] = amp1 * sin(2.0 * M_PI * (kx1 * x + ky1 * y))
                         + amp2 * cos(2.0 * M_PI * (kx2 * x + ky2 * y))
                         + noise;
        }
    }
}

/* Magnitude of one bin of the returned spectrum. */
static double bin_magnitude(uint32_t row, uint32_t col)
{
    /* row-major index of this bin */
    size_t i = (size_t)row * GRID_COLS + col;
    /* |F| = sqrt(re^2 + im^2) */
    return sqrt(s_result_real[i] * s_result_real[i] +
                s_result_imag[i] * s_result_imag[i]);
}

/* Connects to the server by name only, retrying until it appears or
 * CONNECT_TIMEOUT_SEC elapses (requirements #7, #9). */
static int connect_with_timeout(void)
{
    struct timespec deadline, now;
    /* deadline = now + 10 s (monotonic clock, unaffected by time changes) */
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    deadline.tv_sec += CONNECT_TIMEOUT_SEC;

    for (;;) {
        s_connect_attempts++;
        /* look the server up by name; returns a connection id (coid) or -1 */
        int coid = name_open(SERVER_NAME, 0);
        if (coid != -1)
            return coid;

        /* ENOENT = server not registered yet -> retry; any other error is fatal */
        if (errno != ENOENT) {
            fprintf(stderr, "[client] name_open(\"%s\") failed: %s\n", SERVER_NAME, strerror(errno));
            return -1;
        }

        clock_gettime(CLOCK_MONOTONIC, &now);
        /* 10 s used up: give up */
        if (now.tv_sec > deadline.tv_sec ||
            (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) {
            fprintf(stderr, "[client] timed out after %d s waiting for \"%s\"\n",
                    CONNECT_TIMEOUT_SEC, SERVER_NAME);
            return -1;
        }

        /* wait 200 ms, then try again */
        struct timespec req = { .tv_sec = 0, .tv_nsec = (long)CONNECT_RETRY_MS * 1000000L };
        while (nanosleep(&req, &req) == -1 && errno == EINTR) {
            /* interrupted by a signal -- nanosleep() already updated req
             * with the remaining time, so just retry the sleep */
        }
    }
}

/* Everything the trace needs to remember about the one job, filled in as the
 * run goes along and written out once at the end, so no file I/O happens
 * between the submit and the completion pulse. */
typedef struct {
    uint64_t         t_start, t_connected, t_registered;
    uint64_t         t_send, t_ack, t_pulse, t_fetch;
    int              coid, pulse_chid, pulse_coid, pulse_code;
    fft_submit_hdr_t hdr;
    fft_submit_ack_t submit_ack;
    fft_fetch_hdr_t  fetch_hdr;
    fft_fetch_ack_t  fetch_ack;
} client_trace_t;

/* Writes the trace file at the end of the run from the values saved in 'tr'
 * (no file I/O while the job is in flight). */
static void client_trace_dump(const client_trace_t *t, const char *path)
{
    const uint64_t z = t->t_send;     /* t = 0 is the moment SUBMIT was sent */
    const size_t   rows_per_chunk = GRID_ROWS / NUM_WORKER_THREADS;

    trace_heading("CLIENT TRACE  fft_client   (t = 0 is the moment SUBMIT was sent; times in microseconds)");

    trace_printf("\n[1] Input grid: %u x %u doubles = %zu bytes, built by generate_sensor_grid()\n",
                 (unsigned)GRID_ROWS, (unsigned)GRID_COLS, (size_t)GRID_PAYLOAD_BYTES);
    trace_printf("    value = 3.0 * sin(2 pi (5 x + 3 y)) + 1.5 * cos(2 pi (12 x + 20 y)) + small noise,  x = col/128, y = row/128\n");
    trace_printf("    so the spectrum must show peaks of 3.0*128*128/2 = 24576 at F[3][5] and 1.5*128*128/2 = 12288 at F[20][12]\n");
    trace_stats_d("    all input values", &s_grid[0][0], GRID_ELEMENTS);
    trace_printf("    first %u values of the first row of each worker's row block:\n", 8u);
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        trace_printf("      row %3zu :", w * rows_per_chunk);
        for (unsigned k = 0; k < 8; k++)
            trace_printf(" %9.4f", s_grid[w * rows_per_chunk][k]);
        trace_printf("\n");
    }

    trace_printf("\n[2] Connect: name_open(\"%s\")\n", SERVER_NAME);
    trace_printf("    attempts = %u (ENOENT means the server is not registered yet; retry every %d ms for up to %d s)\n",
                 s_connect_attempts, CONNECT_RETRY_MS, CONNECT_TIMEOUT_SEC);
    trace_printf("    connected after %.1f us, connection id (coid) = %d\n",
                 trace_us(t->t_connected, t->t_start), t->coid);

    trace_printf("\n[3] Completion event\n");
    trace_printf("    ChannelCreate -> private channel id %d,  ConnectAttach -> connection id %d to that channel\n",
                 t->pulse_chid, t->pulse_coid);
    trace_printf("    SIGEV_PULSE_INIT: pulse code %d (FFT_RESULT_PULSE_CODE), value 0, priority inherited\n",
                 (int)FFT_RESULT_PULSE_CODE);
    trace_printf("    MsgRegisterEvent(event, coid %d) done at %.1f us after start: the server may now deliver this one pulse\n",
                 t->coid, trace_us(t->t_registered, t->t_start));

    trace_printf("\n[4] SUBMIT message, sent with MsgSendv() as %u IOV parts\n", NUM_WORKER_THREADS + 1u);
    trace_printf("    header: type = 0x%x (MSG_FFT_SUBMIT), rows = %u, cols = %u, payload_bytes = %u, completion_event\n",
                 (unsigned)t->hdr.type, t->hdr.rows, t->hdr.cols, t->hdr.payload_bytes);
    trace_printf("      part   content                          offset in message   bytes\n");
    trace_printf("      1      header                           %17u   %zu\n", 0u, sizeof(t->hdr));
    for (unsigned i = 0; i < NUM_WORKER_THREADS; i++)
        trace_printf("      %u      grid rows %3zu-%-3zu                %17zu   %zu\n",
                     i + 2, i * rows_per_chunk, (i + 1) * rows_per_chunk - 1,
                     sizeof(t->hdr) + i * rows_per_chunk * GRID_COLS * sizeof(double),
                     rows_per_chunk * GRID_COLS * sizeof(double));
    trace_printf("      total  %zu bytes; the server sees them as one continuous byte stream\n",
                 sizeof(t->hdr) + (size_t)GRID_PAYLOAD_BYTES);

    trace_printf("\n[5] MsgSendv() returned at t = %.1f us (the server acknowledged without doing the FFT)\n",
                 trace_us(t->t_ack, z));
    trace_printf("    reply (1 IOV part, %zu bytes): status = %d (%s), job_id = %u\n",
                 sizeof(t->submit_ack), t->submit_ack.status, strerror(t->submit_ack.status), t->submit_ack.job_id);

    trace_printf("\n[6] MsgReceivePulse() on channel %d: completion pulse arrived at t = %.1f us, code %d\n",
                 t->pulse_chid, trace_us(t->t_pulse, z), t->pulse_code);
    trace_printf("    time from submit to pulse = %.1f us   (the 128 KB copy + the two FFT passes + the notification)\n",
                 trace_us(t->t_pulse, z));

    trace_printf("\n[7] FETCH message: type = 0x%x (MSG_FFT_FETCH), job_id = %u   (1 IOV part, %zu bytes)\n",
                 (unsigned)t->fetch_hdr.type, t->fetch_hdr.job_id, sizeof(t->fetch_hdr));
    trace_printf("    reply received in 3 IOV parts:  ack %zu bytes, real[] %zu bytes, imag[] %zu bytes\n",
                 sizeof(t->fetch_ack), (size_t)GRID_PAYLOAD_BYTES, (size_t)GRID_PAYLOAD_BYTES);
    trace_printf("    MsgSendv() returned at t = %.1f us: status = %d (%s), rows = %u, cols = %u\n",
                 trace_us(t->t_fetch, z), t->fetch_ack.status, strerror(t->fetch_ack.status),
                 t->fetch_ack.rows, t->fetch_ack.cols);

    trace_printf("\n[8] Result\n");
    trace_matrix_d("    F[0][0..7], real part:", s_result_real, GRID_COLS, 0, 0, 1, 8);
    trace_matrix_d("    F[0][0..7], imaginary part:", s_result_imag, GRID_COLS, 0, 0, 1, 8);
    trace_printf("    DC bin F[0][0] = %.4f + %.4fi (the input has no constant offset, so this is about zero)\n",
                 s_result_real[0], s_result_imag[0]);
    trace_top_bins(s_result_real, s_result_imag, GRID_ROWS, GRID_COLS, 4);

    static const struct { uint32_t r, c; double expect; const char *note; } chk[] = {
        { 3,   5,   24576.0, "first sinusoid"          },
        { 125, 123, 24576.0, "its mirror"              },
        { 20,  12,  12288.0, "second sinusoid"         },
        { 108, 116, 12288.0, "its mirror"              },
        { 0,   1,   0.0,     "empty bin (noise only)"  },
    };
    trace_printf("\n    verification against the known input\n");
    trace_printf("      bin           measured    expected    note\n");
    for (unsigned i = 0; i < sizeof(chk) / sizeof(chk[0]); i++)
        trace_printf("      F[%3u][%3u]  %10.1f  %10.1f    %s\n",
                     chk[i].r, chk[i].c, bin_magnitude(chk[i].r, chk[i].c), chk[i].expect, chk[i].note);

    trace_printf("\n[9] Timeline (us since SUBMIT was sent)\n");
    trace_printf("      connected      %10.1f\n", trace_us(t->t_connected, z));
    trace_printf("      event ready    %10.1f\n", trace_us(t->t_registered, z));
    trace_printf("      submit sent    %10.1f\n", 0.0);
    trace_printf("      ack received   %10.1f\n", trace_us(t->t_ack, z));
    trace_printf("      pulse received %10.1f\n", trace_us(t->t_pulse, z));
    trace_printf("      result fetched %10.1f\n", trace_us(t->t_fetch, z));
    trace_flush();
    printf("[client] trace written to %s\n", path);
}

/* CLIENT ENTRY: make grid -> connect -> SUBMIT -> wait for pulse -> FETCH ->
 * verify. */
int main(int argc, char **argv)
{
    int exit_code = EXIT_SUCCESS;
    /* coid = connection to the server; pulse_chid / pulse_coid = our own channel
     * for the completion pulse and our connection to it */
    int coid = -1, pulse_coid = -1, pulse_chid = -1;
    long hold_ms = 0;
    const char *trace_path = NULL;       /* NULL = no trace */
    client_trace_t tr;
    memset(&tr, 0, sizeof(tr));

    /* read options: --hold-ms (delay the FETCH so a second client sees EBUSY),
     * --trace / --trace-file (write a step-by-step text file) */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--hold-ms") == 0 && i + 1 < argc) {
            hold_ms = atol(argv[++i]);
        } else if (strcmp(argv[i], "--trace") == 0) {
            trace_path = DEFAULT_TRACE_FILE;
        } else if (strcmp(argv[i], "--trace-file") == 0 && i + 1 < argc) {
            trace_path = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--hold-ms <milliseconds>] [--trace] [--trace-file <path>]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (trace_path != NULL && trace_open(trace_path) == -1)
        return EXIT_FAILURE;

    /* 1. prepare the input data */
    generate_sensor_grid();

    /* tr.* collects timestamps, ids and message copies for the trace file */
    tr.t_start = trace_now_ns();
    /* 2. connect to the server by name (name_open, retried up to 10 s) */
    coid = connect_with_timeout();
    if (coid == -1) {
        trace_close();
        return EXIT_FAILURE;
    }
    tr.t_connected = trace_now_ns();
    tr.coid = coid;
    printf("[client] connected to \"%s\"\n", SERVER_NAME);

    /* Own channel to receive the async completion pulse on. */
    pulse_chid = ChannelCreate(0);
    if (pulse_chid == -1) {
        fprintf(stderr, "[client] ChannelCreate failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    /* connect to our own channel: the completion pulse is sent through this id */
    pulse_coid = ConnectAttach(0, 0, pulse_chid, _NTO_SIDE_CHANNEL, 0);
    if (pulse_coid == -1) {
        fprintf(stderr, "[client] ConnectAttach failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    tr.pulse_chid = pulse_chid;
    tr.pulse_coid = pulse_coid;

    /* event the server fires when done: a pulse (code FFT_RESULT_PULSE_CODE)
     * sent to our own channel through pulse_coid */
    struct sigevent completion_event;
    SIGEV_PULSE_INIT(&completion_event, pulse_coid, SIGEV_PULSE_PRIO_INHERIT,
                      FFT_RESULT_PULSE_CODE, 0);

    /* Registering (rather than sending a raw sigevent) is required by
     * default on QNX Neutrino 7.1+: MsgDeliverEvent() only accepts events
     * the target has registered with the server that's allowed to fire
     * them, which also stops any other process from spoofing our pulse. */
    if (MsgRegisterEvent(&completion_event, coid) == -1) {
        fprintf(stderr, "[client] MsgRegisterEvent failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    tr.t_registered = trace_now_ns();

    /* Build the SUBMIT request: header + one IOV part per worker's row
     * block, so the split the client sends mirrors exactly how the
     * server's worker pool will partition the grid (requirement #3). */
    fft_submit_hdr_t hdr = {
        .type             = MSG_FFT_SUBMIT,
        .rows             = GRID_ROWS,
        .cols             = GRID_COLS,
        .payload_bytes    = GRID_PAYLOAD_BYTES,
        .completion_event = completion_event,
    };
    tr.hdr = hdr;

    const size_t rows_per_chunk = GRID_ROWS / NUM_WORKER_THREADS;
    /* send list = 5 pieces: the header + 4 grid chunks */
    iov_t siov[NUM_WORKER_THREADS + 1];
    /* piece 0: the header */
    SETIOV(&siov[0], &hdr, sizeof(hdr));
    /* pieces 1..4: 32 rows (32 KB) each, pointed at in place, nothing is copied */
    for (unsigned i = 0; i < NUM_WORKER_THREADS; i++) {
        SETIOV(&siov[i + 1], &s_grid[i * rows_per_chunk][0],
               rows_per_chunk * GRID_COLS * sizeof(double));
    }

    /* reply buffer: the server's ack is received here */
    fft_submit_ack_t submit_ack = {0};
    iov_t riov;
    SETIOV(&riov, &submit_ack, sizeof(submit_ack));

    struct timespec t_submit, t_done;
    clock_gettime(CLOCK_MONOTONIC, &t_submit);      /* latency measurement starts */
    tr.t_send = trace_now_ns();

    /* 3. SUBMIT: header + 4 grid chunks in one message. Blocks only until the
     * server's quick ack, not for the FFT itself. */
    long send_rc = MsgSendv(coid, siov, NUM_WORKER_THREADS + 1, &riov, 1);
    tr.t_ack = trace_now_ns();
    /* -1 = the call itself failed (e.g. the server died) */
    if (send_rc == -1) {
        fprintf(stderr, "[client] MsgSendv (submit) failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    tr.submit_ack = submit_ack;
    /* the call worked but the server refused the job (EBUSY, EINVAL ...) */
    if (submit_ack.status != EOK) {
        fprintf(stderr, "[client] server rejected the job: %s\n", strerror(submit_ack.status));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    printf("[client] job %u accepted, waiting for completion event...\n", submit_ack.job_id);

    /* Block until the server's worker pool finishes (requirement #10). */
    struct _pulse pulse;
    for (;;) {
        /* block until a pulse arrives on our channel */
        int rc = MsgReceivePulse(pulse_chid, &pulse, sizeof(pulse), NULL);
        if (rc == -1) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[client] MsgReceivePulse failed: %s\n", strerror(errno));
            exit_code = EXIT_FAILURE;
            goto cleanup;
        }
        /* our completion pulse: stop waiting (other pulse codes are ignored) */
        if (pulse.code == FFT_RESULT_PULSE_CODE)
            break;
        fprintf(stderr, "[client] ignoring unexpected pulse code %d\n", pulse.code);
    }
    clock_gettime(CLOCK_MONOTONIC, &t_done);        /* latency measurement ends */
    tr.t_pulse    = trace_now_ns();
    tr.pulse_code = pulse.code;

    /* Optional: leave the finished job unfetched for a while so a second
     * client can be tested against the server's EBUSY path. */
    if (hold_ms > 0) {
        printf("[client] holding the result unfetched for %ld ms\n", hold_ms);
        struct timespec hold = { .tv_sec  = hold_ms / 1000,
                                 .tv_nsec = (hold_ms % 1000) * 1000000L };
        while (nanosleep(&hold, &hold) == -1 && errno == EINTR) {
            /* retry with the remaining time */
        }
    }

    /* Fetch the result. The reply is received as 3 IOV parts that mirror
     * the server's MsgReplyv(): ack, real[], imag[]. */
    fft_fetch_hdr_t fetch_hdr = { .type = MSG_FFT_FETCH, .job_id = submit_ack.job_id };
    fft_fetch_ack_t fetch_ack = {0};
    tr.fetch_hdr = fetch_hdr;

    iov_t fetch_siov;
    iov_t fetch_riov[3];
    SETIOV(&fetch_siov,    &fetch_hdr,    sizeof(fetch_hdr));   /* send: FETCH header */
    SETIOV(&fetch_riov[0], &fetch_ack,    sizeof(fetch_ack));   /* recv 1: ack */
    SETIOV(&fetch_riov[1], s_result_real, GRID_PAYLOAD_BYTES);  /* recv 2: real[] (128 KB) */
    SETIOV(&fetch_riov[2], s_result_imag, GRID_PAYLOAD_BYTES);  /* recv 3: imag[] (128 KB) */

    /* send FETCH and block until the server has filled all 3 receive parts */
    if (MsgSendv(coid, &fetch_siov, 1, fetch_riov, 3) == -1) {
        fprintf(stderr, "[client] MsgSendv (fetch) failed: %s\n", strerror(errno));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }
    tr.t_fetch   = trace_now_ns();
    tr.fetch_ack = fetch_ack;
    /* the server refused (unknown job id or job not finished) */
    if (fetch_ack.status != EOK) {
        fprintf(stderr, "[client] server returned an error for FETCH: %s\n",
                strerror(fetch_ack.status));
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    /* 4. report the latency and check the spectrum peaks */
    double elapsed_ms = (t_done.tv_sec - t_submit.tv_sec) * 1000.0
                       + (t_done.tv_nsec - t_submit.tv_nsec) / 1.0e6;
    printf("[client] end-to-end job latency: %.2f ms (submit -> completion event)\n", elapsed_ms);
    printf("[client] DC component: %.4f + %.4fi (input has no DC term, expect a small value)\n",
           s_result_real[0], s_result_imag[0]);

    /* Verification. A real-valued sinusoid of amplitude A over an N x N grid
     * produces two spectral peaks (the bin and its mirror) of magnitude
     * A * N * N / 2. Here N = 128, so:
     *   3.0 * sin(...) at (kx=5,  ky=3)  -> F[3][5]   and F[125][123] = 24576
     *   1.5 * cos(...) at (kx=12, ky=20) -> F[20][12]  and F[108][116] = 12288
     * Row index is the vertical frequency (ky), column index the horizontal
     * one (kx). */
    printf("[client] verification against the known input:\n");
    printf("           F[3][5]     = %10.1f   (expect ~24576)\n", bin_magnitude(3, 5));
    printf("           F[125][123] = %10.1f   (expect ~24576, mirror)\n", bin_magnitude(125, 123));
    printf("           F[20][12]   = %10.1f   (expect ~12288)\n", bin_magnitude(20, 12));
    printf("           F[108][116] = %10.1f   (expect ~12288, mirror)\n", bin_magnitude(108, 116));
    printf("           F[0][1]     = %10.1f   (expect small, noise only)\n", bin_magnitude(0, 1));

    if (trace_enabled())
        client_trace_dump(&tr, trace_path);

/* release everything created above (also reached from any error via goto) */
cleanup:
    if (pulse_coid != -1) ConnectDetach(pulse_coid);
    if (pulse_chid != -1) ChannelDestroy(pulse_chid);
    if (coid != -1) name_close(coid);
    trace_close();
    return exit_code;
}

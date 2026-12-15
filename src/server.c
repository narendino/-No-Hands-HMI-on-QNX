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
 * File: server.c
 * What it does:
 *   fft_server process. The dispatcher thread (main) receives SUBMIT / FETCH
 *   messages; 4 worker threads compute the 2D FFT (rows, barrier, columns,
 *   barrier) and one of them, picked by the barrier, signals the client.
 *   Traced build: --trace also writes a step-by-step text file.
 * =========================================================================*/

/* ============================================================================
 * server.c -- Parallel Matrix Transformation and FFT Acceleration Server
 *
 * Architecture
 * ------------
 *   - One dispatcher thread (main()) owns the QNX channel created by
 *     name_attach() and is the only thread that calls MsgReceive*()/
 *     MsgReply*(). This keeps the message-passing side single-threaded and
 *     race-free by construction.
 *   - A fixed pool of NUM_WORKER_THREADS persistent worker threads perform
 *     the actual FFT. They never touch the channel directly; the dispatcher
 *     hands them work through g_srv (protected by g_srv.lock) and a
 *     condition variable, and they rendezvous through a shared
 *     pthread_barrier_t between the row-pass and column-pass of the 2D FFT.
 *   - Only one job is in flight at a time (see the JOB_IDLE / JOB_RUNNING /
 *     JOB_DONE state machine below). This keeps the concurrency model easy
 *     to reason about; accepting overlapping jobs is a straightforward but
 *     deliberately out-of-scope extension (see the README).
 *
 * Every worker computes BOTH a row-block (phase 1) and a column-block
 * (phase 2) of the SAME job -- the barrier is what stops any worker from
 * starting phase 2 before every worker has finished phase 1, which would
 * otherwise be a race (a column pass reading a row that hasn't been
 * transformed yet).
 *
 * Step-by-step trace (optional, for the demo)
 * -------------------------------------------
 *   fft_server --trace N [--trace-file PATH]
 *
 * writes a detailed text file for the first N jobs: the received message,
 * the input samples, what every worker did and when, the intermediate
 * values after the row pass, and the result. While a job is traced each
 * worker only records its own times and samples in its own slot of
 * g_srv.wtr[] (no printing, no extra locking), and the dispatcher writes
 * the file after the job is finished, so the trace does not disturb the
 * thread interleaving it describes. Without --trace nothing is recorded.
 * ==========================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>     /* ssize_t */
#include <pthread.h>

#include <sys/neutrino.h>
#include <sys/iofunc.h>
#include <sys/dispatch.h>

#include "protocol.h"
#include "fft_kernel.h"
#include "trace.h"

/* TRACE SUPPORT (only active with --trace N): the extra fields and code
 * below record per-worker timings and sample values for the demo. They do
 * not change the FFT. */
#define TRACE_SAMPLES        8u                 /* values printed per sample row   */
#define DEFAULT_TRACE_FILE   "/tmp/fft_server_trace.txt"

/* Job state machine: IDLE (free) -> RUNNING (workers busy) -> DONE (result
 * waiting for FETCH) -> back to IDLE. */
typedef enum { JOB_IDLE, JOB_RUNNING, JOB_DONE } job_state_t;

/* What one worker records about one traced job. Only that worker writes it
 * (while the job runs); the dispatcher reads it after every worker has
 * reported in through trace_done. */
typedef struct {
    uint64_t t_wake;            /* woke up from the condition variable        */
    uint64_t t_rows_begin;      /* first row FFT started                      */
    uint64_t t_rows_end;        /* last row FFT done, about to wait at barrier 1 */
    uint64_t t_b1_out;          /* released by barrier 1                      */
    uint64_t t_cols_end;        /* last column FFT done, about to wait at barrier 2 */
    uint64_t t_b2_out;          /* released by barrier 2                      */
    uint64_t t_deliver_begin;   /* MsgDeliverEvent (only the barrier-2 winner) */
    uint64_t t_deliver_end;
    int      serial1;           /* got PTHREAD_BARRIER_SERIAL_THREAD at barrier 1 */
    int      serial2;           /* ... at barrier 2 (this worker sends the event) */
    int      deliver_rc;        /* 0, or the errno of MsgDeliverEvent         */
    double   before_re[TRACE_SAMPLES];  /* first row of the block, before its FFT */
    double   after_re[TRACE_SAMPLES];   /* same row, after the row FFT             */
    double   after_im[TRACE_SAMPLES];
    double   in_energy;         /* sum of re^2 + im^2 over the block, before  */
    double   out_energy;        /* ... after the row pass                     */
} worker_trace_t;

/* Server state shared by the dispatcher and all 4 workers. 'lock' guards the
 * job fields, 'stage_barrier' synchronises the workers. */
typedef struct {
    job_state_t       state;                        /* IDLE / RUNNING / DONE */
    uint32_t          job_id;                       /* number of the current job (+1 per SUBMIT) */
    double           *grid_real;          /* GRID_ROWS x GRID_COLS, row-major */
    double           *grid_imag;                    /* imaginary parts (zero on input) */
    int               rcvid;              /* saved SUBMIT rcvid; used only as
                                              the handle MsgDeliverEvent() needs
                                              to validate the registered event --
                                              the client is already unblocked
                                              via the SUBMIT ack by the time we
                                              use it */
    struct sigevent   completion_event;             /* client's pulse event, kept for the worker */
    pthread_mutex_t   lock;                         /* protects state, job_id, rcvid, event */
    /* workers sleep on this until a job is posted */
    pthread_cond_t    job_posted_cv;
    pthread_barrier_t stage_barrier;                /* 4 workers meet here: rows -> cols -> done */
    unsigned          generation;         /* bumped on every new job; workers
                                              compare against their own last-
                                              seen value to detect new work   */

    /* ---- trace (all unused unless trace_active) ---- */
    int               trace_active;       /* this job is traced; set under lock */
    unsigned          trace_done;         /* workers that finished recording    */
    pthread_cond_t    trace_done_cv;
    uint64_t          trace_t0;           /* SUBMIT handling started            */
    uint64_t          trace_t_read;       /* MsgReadv finished                  */
    uint64_t          trace_t_ack;        /* MsgReply (ack) finished            */
    ssize_t           trace_read_bytes;
    fft_submit_hdr_t  trace_hdr;          /* copy of the received header        */
    double            trace_in_samples[NUM_WORKER_THREADS][TRACE_SAMPLES];
    worker_trace_t    wtr[NUM_WORKER_THREADS];
} server_state_t;

/* the one global instance used by every thread */
static server_state_t g_srv;

/* argument handed to each worker: which block am I (0..3) */
typedef struct {
    unsigned index;
} worker_ctx_t;

/* Number of jobs to trace (0 = tracing off) and where the file goes. Set once
 * in main() before any thread starts, read-only afterwards. */
static unsigned    g_trace_limit = 0;
static const char *g_trace_path  = DEFAULT_TRACE_FILE;

/* ---------------------------------------------------------------------- */
/* sum of re^2 + im^2 over nrows full rows starting at first_row (trace only) */
static double block_energy(const double *re, const double *im,
                           size_t first_row, size_t nrows)
{
    double e = 0.0;
    for (size_t i = first_row * GRID_COLS; i < (first_row + nrows) * GRID_COLS; i++)
        e += re[i] * re[i] + im[i] * im[i];
    return e;
}

/* ---------------------------------------------------------------------- */
/* WORKER THREAD (4 copies, started in main). Loop: sleep until a new job ->
 * FFT own rows -> barrier -> FFT own columns -> barrier -> one signals done. */
static void *worker_thread_fn(void *arg)
{
    /* my index (0..3) decides which rows and columns are mine */
    worker_ctx_t *ctx = (worker_ctx_t *)arg;
    const unsigned idx = ctx->index;
    unsigned seen_generation = 0;                   /* last job this worker already processed */
    /* 128 rows (and 128 columns) / 4 workers = 32 rows and 32 columns each */
    const size_t rows_per_thread = GRID_ROWS / NUM_WORKER_THREADS;
    const size_t cols_per_thread = GRID_COLS / NUM_WORKER_THREADS;
    /* scratch buffers: a column is not contiguous in memory, so it is copied
     * here, transformed, and copied back */
    double tmp_re[GRID_ROWS];
    double tmp_im[GRID_ROWS];
    /* trace hooks: every 'if (tr)' block in this thread only stores timestamps
     * and sample values in this worker's own slot */
    worker_trace_t *wt = &g_srv.wtr[idx];     /* this worker's own trace slot */

    for (;;) {
        /* take the lock, then sleep until the dispatcher posts a new job */
        pthread_mutex_lock(&g_srv.lock);
        /* no new job yet: cond_wait releases the lock and sleeps; the loop also
         * guards against spurious wake-ups */
        while (g_srv.generation == seen_generation) {
            pthread_cond_wait(&g_srv.job_posted_cv, &g_srv.lock);
        }
        seen_generation = g_srv.generation;         /* remember this job so it is not run twice */
        const int tr = g_srv.trace_active;    /* is THIS job traced? */
        pthread_mutex_unlock(&g_srv.lock);

        if (tr) {
            memset(wt, 0, sizeof(*wt));
            wt->t_wake = trace_now_ns();
        }

        /* ---- Phase 1: 1D FFT along this worker's row block ---- */
        /* first row of my block (worker 2 starts at row 64) */
        const size_t row_start = (size_t)idx * rows_per_thread;
        if (tr) {
            wt->t_rows_begin = trace_now_ns();
            for (size_t k = 0; k < TRACE_SAMPLES; k++)
                wt->before_re[k] = g_srv.grid_real[row_start * GRID_COLS + k];
            wt->in_energy = block_energy(g_srv.grid_real, g_srv.grid_imag,
                                         row_start, rows_per_thread);
        }
        for (size_t r = row_start; r < row_start + rows_per_thread; r++) {
            /* forward FFT (inverse = 0) of row r; a row is contiguous in memory,
             * so it is transformed directly, no copy */
            fft_1d_inplace(&g_srv.grid_real[r * GRID_COLS],
                            &g_srv.grid_imag[r * GRID_COLS],
                            GRID_COLS, 0);
        }
        if (tr) {
            wt->t_rows_end = trace_now_ns();
            for (size_t k = 0; k < TRACE_SAMPLES; k++) {
                wt->after_re[k] = g_srv.grid_real[row_start * GRID_COLS + k];
                wt->after_im[k] = g_srv.grid_imag[row_start * GRID_COLS + k];
            }
            wt->out_energy = block_energy(g_srv.grid_real, g_srv.grid_imag,
                                          row_start, rows_per_thread);
        }

        /* BARRIER 1: wait until all 4 workers have finished their rows */
        int rc1 = pthread_barrier_wait(&g_srv.stage_barrier);
        if (tr) {
            wt->t_b1_out = trace_now_ns();
            wt->serial1  = (rc1 == PTHREAD_BARRIER_SERIAL_THREAD);
        }
        /* 0 and SERIAL_THREAD both mean success; anything else is an error */
        if (rc1 != 0 && rc1 != PTHREAD_BARRIER_SERIAL_THREAD) {
            fprintf(stderr, "[worker %u] pthread_barrier_wait (row stage) failed: %s\n",
                    idx, strerror(rc1));
            continue; /* skip this job's column stage rather than crash the pool */
        }

        /* ---- Phase 2: 1D FFT along this worker's column block ----
         * Columns aren't contiguous in a row-major grid, so each column is
         * gathered into a small temporary buffer, transformed, and
         * scattered back. */
        const size_t col_start = (size_t)idx * cols_per_thread;  /* first column of my block */
        for (size_t c = col_start; c < col_start + cols_per_thread; c++) {
            /* gather: copy column c into the scratch buffers */
            for (size_t r = 0; r < GRID_ROWS; r++) {
                tmp_re[r] = g_srv.grid_real[r * GRID_COLS + c];
                tmp_im[r] = g_srv.grid_imag[r * GRID_COLS + c];
            }
            /* forward FFT of the column */
            fft_1d_inplace(tmp_re, tmp_im, GRID_ROWS, 0);
            /* scatter: write the transformed column back into the grid */
            for (size_t r = 0; r < GRID_ROWS; r++) {
                g_srv.grid_real[r * GRID_COLS + c] = tmp_re[r];
                g_srv.grid_imag[r * GRID_COLS + c] = tmp_im[r];
            }
        }
        if (tr)
            wt->t_cols_end = trace_now_ns();

        /* BARRIER 2: wait until all 4 workers have finished their columns,
         * i.e. the whole 2D FFT is complete */
        int rc2 = pthread_barrier_wait(&g_srv.stage_barrier);
        if (tr) {
            wt->t_b2_out = trace_now_ns();
            wt->serial2  = (rc2 == PTHREAD_BARRIER_SERIAL_THREAD);
        }
        if (rc2 == PTHREAD_BARRIER_SERIAL_THREAD) {
            /* POSIX guarantees exactly one participant gets this return
             * value per barrier round -- that thread becomes the "reducer"
             * that closes out the job and fires the completion event. */
            /* mark the job DONE and copy the client's event while holding the lock */
            pthread_mutex_lock(&g_srv.lock);
            g_srv.state = JOB_DONE;
            struct sigevent ev  = g_srv.completion_event;
            int              rc = g_srv.rcvid;
            unsigned         id = g_srv.job_id;
            pthread_mutex_unlock(&g_srv.lock);

            if (tr)
                wt->t_deliver_begin = trace_now_ns();
            /* send the completion pulse to the client (asynchronous, the client
             * was already unblocked by the SUBMIT ack) */
            int deliver_rc = MsgDeliverEvent(rc, &ev);
            int deliver_errno = errno;
            if (tr) {
                wt->t_deliver_end = trace_now_ns();
                wt->deliver_rc    = (deliver_rc == -1) ? deliver_errno : 0;
            }
            if (deliver_rc == -1) {
                fprintf(stderr, "[worker %u] MsgDeliverEvent failed: %s\n",
                        idx, strerror(deliver_errno));
            } else {
                printf("[server] job %u complete, client notified\n", id);
            }
        } else if (rc2 != 0) {                      /* barrier error (the normal value is 0) */
            fprintf(stderr, "[worker %u] pthread_barrier_wait (col stage) failed: %s\n",
                    idx, strerror(rc2));
        }

        if (tr) {
            /* tell the dispatcher this worker's trace slot is complete */
            pthread_mutex_lock(&g_srv.lock);
            g_srv.trace_done++;
            pthread_cond_signal(&g_srv.trace_done_cv);
            pthread_mutex_unlock(&g_srv.lock);
        }
    }
    return NULL;
}

/* ---------------------------------------------------------------------- */
/* DISPATCHER: handles MSG_FFT_SUBMIT. Validate, pull the grid in with
 * MsgReadv, wake the workers, and reply at once (the FFT runs in background). */
static void handle_submit(int rcvid, const fft_submit_hdr_t *hdr)
{
    fft_submit_ack_t ack = {0};                     /* reply to the client, filled in below */
    /* trace timestamp: start of SUBMIT handling (t = 0 in the trace file) */
    const uint64_t t_entry = trace_now_ns();

    /* --- validate the request (requirement #8: check everything) --- */
    if (hdr->rows != GRID_ROWS || hdr->cols != GRID_COLS ||
        hdr->payload_bytes != (uint32_t)GRID_PAYLOAD_BYTES) {
        fprintf(stderr, "[server] SUBMIT rejected: bad geometry (%u x %u, %u bytes)\n",
                hdr->rows, hdr->cols, hdr->payload_bytes);
        ack.status = EINVAL;                        /* bad geometry: tell the client */
        /* MsgReply unblocks the client's MsgSendv(). The reply data is the ack
         * struct; errors travel in ack.status (the call itself returns EOK). */
        if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
            fprintf(stderr, "[server] MsgReply failed: %s\n", strerror(errno));
        return;
    }

    /* only one job at a time: refuse with EBUSY if one is running or unfetched */
    pthread_mutex_lock(&g_srv.lock);
    if (g_srv.state != JOB_IDLE) {
        pthread_mutex_unlock(&g_srv.lock);
        fprintf(stderr, "[server] SUBMIT rejected: job %u still in progress\n", g_srv.job_id);
        ack.status = EBUSY;                         /* client has to retry later */
        if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
            fprintf(stderr, "[server] MsgReply failed: %s\n", strerror(errno));
        return;
    }
    pthread_mutex_unlock(&g_srv.lock);
    /* Safe to touch grid_real/grid_imag without the lock here: state is
     * still JOB_IDLE, so every worker is parked in pthread_cond_wait() and
     * none of them will read these buffers until we bump `generation`
     * below. */

    /* Is this job traced? Only the dispatcher (this thread) changes job_id,
     * so reading it here without the lock is safe. */
    const int traced = (g_trace_limit > 0 && g_srv.job_id + 1u <= g_trace_limit);

    /* Pull the grid payload straight into the job buffer, picking up right
     * where the header we already received via MsgReceive() left off. */
    iov_t riov;
    SETIOV(&riov, g_srv.grid_real, GRID_PAYLOAD_BYTES);
    /* copy the 128 KB out of the client's message, skipping the header (offset
     * sizeof(*hdr)); the 4 IOV parts arrive here as one continuous byte stream */
    ssize_t n = MsgReadv(rcvid, &riov, 1, sizeof(*hdr));
    const uint64_t t_read = trace_now_ns();
    /* short read or error: reject the job and report why */
    if (n != (ssize_t)GRID_PAYLOAD_BYTES) {
        fprintf(stderr, "[server] MsgReadv short read: got %zd of %zu bytes (%s)\n",
                n, GRID_PAYLOAD_BYTES, (n == -1) ? strerror(errno) : "truncated message");
        ack.status = (n == -1) ? errno : EIO;
        if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
            fprintf(stderr, "[server] MsgReply failed: %s\n", strerror(errno));
        return;
    }
    memset(g_srv.grid_imag, 0, GRID_PAYLOAD_BYTES); /* real sensor samples -> 0 imaginary part */

    if (traced) {
        /* First TRACE_SAMPLES values of the first row of each worker's row
         * block, copied while every worker is still asleep. */
        const size_t rows_per_thread = GRID_ROWS / NUM_WORKER_THREADS;
        for (unsigned w = 0; w < NUM_WORKER_THREADS; w++)
            for (size_t k = 0; k < TRACE_SAMPLES; k++)
                g_srv.trace_in_samples[w][k] = g_srv.grid_real[(w * rows_per_thread) * GRID_COLS + k];
    }

    /* hand the job to the workers: new job id, state RUNNING, bump generation
     * and broadcast the condition variable */
    pthread_mutex_lock(&g_srv.lock);
    g_srv.job_id++;
    g_srv.state           = JOB_RUNNING;
    g_srv.rcvid            = rcvid;
    g_srv.completion_event = hdr->completion_event;
    g_srv.trace_active     = traced;
    if (traced) {
        g_srv.trace_done       = 0;
        g_srv.trace_t0         = t_entry;
        g_srv.trace_t_read     = t_read;
        g_srv.trace_read_bytes = n;
        g_srv.trace_hdr        = *hdr;
    }
    g_srv.generation++;
    ack.status = EOK;
    ack.job_id = g_srv.job_id;
    pthread_cond_broadcast(&g_srv.job_posted_cv);   /* wake the worker pool */
    pthread_mutex_unlock(&g_srv.lock);

    /* Reply right away so the client isn't held blocked for the FFT's
     * duration -- the result is delivered later via an async event
     * (requirement #10), not via this reply. */
    if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
        fprintf(stderr, "[server] MsgReply (submit ack) failed: %s\n", strerror(errno));
    else
        printf("[server] accepted job %u (%u x %u grid, %u bytes)\n",
               ack.job_id, hdr->rows, hdr->cols, hdr->payload_bytes);
    if (traced)
        g_srv.trace_t_ack = trace_now_ns();   /* only the dispatcher uses this */
}

/* ---------------------------------------------------------------------- */
/* Writes the trace of the job that has just been fetched. Called by the
 * dispatcher with g_srv.lock held and the state still JOB_DONE, so no new
 * job can start while the grid buffers are being read. */
static void server_trace_dump(void)
{
    /* Every worker stores its record just after leaving barrier 2; the
     * client's fetch normally arrives long after that, but wait (at most
     * one second) so the trace is never printed half-written. */
    struct timespec limit;
    if (clock_gettime(CLOCK_REALTIME, &limit) == -1) {
        fprintf(stderr, "[server] trace: clock_gettime failed: %s\n", strerror(errno));
    } else {
        limit.tv_sec += 1;
        int wait_rc = 0;
        while (g_srv.trace_done < NUM_WORKER_THREADS && wait_rc == 0)
            wait_rc = pthread_cond_timedwait(&g_srv.trace_done_cv, &g_srv.lock, &limit);
    }

    const uint64_t t0 = g_srv.trace_t0;
    char title[160];
    snprintf(title, sizeof(title), "SERVER TRACE  job %u   (t = 0 is the moment the SUBMIT was handled; times in microseconds)",
             g_srv.job_id);
    trace_heading(title);

    if (g_srv.trace_done < NUM_WORKER_THREADS)
        trace_printf("WARNING: only %u of %u workers had finished recording; their rows below may be zero.\n",
                     g_srv.trace_done, (unsigned)NUM_WORKER_THREADS);

    /* ---- 1. the message that arrived ---- */
    const fft_submit_hdr_t *h = &g_srv.trace_hdr;
    trace_printf("\n[1] SUBMIT message received by MsgReceive() (header part only)\n");
    trace_printf("    type           = 0x%x   (MSG_FFT_SUBMIT = _IO_MAX + 1)\n", (unsigned)h->type);
    trace_printf("    rows x cols    = %u x %u        (server accepts %u x %u)\n",
                 h->rows, h->cols, (unsigned)GRID_ROWS, (unsigned)GRID_COLS);
    trace_printf("    payload_bytes  = %u          (server expects %zu)\n",
                 h->payload_bytes, (size_t)GRID_PAYLOAD_BYTES);
    trace_printf("    completion_event: a pulse the kernel will post to the client's channel\n");
    trace_printf("    header size    = %zu bytes; the grid is read separately from byte offset %zu\n",
                 sizeof(*h), sizeof(*h));

    /* ---- 2. grid read ---- */
    trace_printf("\n[2] Grid copied from the client with MsgReadv()\n");
    trace_printf("    bytes read     = %zd  (expected %zu)   at t = %.1f us\n",
                 g_srv.trace_read_bytes, (size_t)GRID_PAYLOAD_BYTES, trace_us(g_srv.trace_t_read, t0));
    trace_printf("    imaginary part zeroed (the input is real)\n");
    trace_printf("    first %u values of the first row of each worker's row block (input, real part):\n",
                 TRACE_SAMPLES);
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        trace_printf("      row %3zu :", (size_t)w * (GRID_ROWS / NUM_WORKER_THREADS));
        for (size_t k = 0; k < TRACE_SAMPLES; k++)
            trace_printf(" %9.4f", g_srv.trace_in_samples[w][k]);
        trace_printf("\n");
    }

    /* ---- 3. job posted ---- */
    trace_printf("\n[3] Job posted to the worker pool\n");
    trace_printf("    job_id = %u, state IDLE -> RUNNING, generation = %u, condition variable broadcast\n",
                 g_srv.job_id, g_srv.generation);
    trace_printf("    ack (status = EOK, job_id) sent with MsgReply() at t = %.1f us; the client is released here\n",
                 trace_us(g_srv.trace_t_ack, t0));

    /* ---- 4. what each worker did ---- */
    trace_printf("\n[4] What each worker did (times in us since t = 0)\n");
    trace_printf("    worker  rows        columns     woke     rows start  rows done  barrier1 out  cols done  barrier2 out\n");
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        const worker_trace_t *t = &g_srv.wtr[w];
        const size_t rp = GRID_ROWS / NUM_WORKER_THREADS, cp = GRID_COLS / NUM_WORKER_THREADS;
        trace_printf("    %3u     %3zu-%-3zu    %3zu-%-3zu    %8.1f %10.1f %10.1f %12.1f %10.1f %12.1f\n",
                     w, w * rp, (w + 1) * rp - 1, w * cp, (w + 1) * cp - 1,
                     trace_us(t->t_wake, t0), trace_us(t->t_rows_begin, t0),
                     trace_us(t->t_rows_end, t0), trace_us(t->t_b1_out, t0),
                     trace_us(t->t_cols_end, t0), trace_us(t->t_b2_out, t0));
    }

    double rows_avg = 0.0, cols_avg = 0.0;
    int winner1 = -1, winner2 = -1;
    trace_printf("\n    pass durations (us)   worker   row pass   waited at barrier 1   column pass   waited at barrier 2\n");
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        const worker_trace_t *t = &g_srv.wtr[w];
        const double row_us = trace_us(t->t_rows_end, t->t_rows_begin);
        const double col_us = trace_us(t->t_cols_end, t->t_b1_out);
        rows_avg += row_us / NUM_WORKER_THREADS;
        cols_avg += col_us / NUM_WORKER_THREADS;
        if (t->serial1) winner1 = (int)w;
        if (t->serial2) winner2 = (int)w;
        trace_printf("                          %3u    %9.1f   %18.1f   %11.1f   %18.1f\n",
                     w, row_us, trace_us(t->t_b1_out, t->t_rows_end),
                     col_us, trace_us(t->t_b2_out, t->t_cols_end));
    }
    trace_printf("\n    barrier 1 (rows -> columns): every worker waits until all four have finished their rows;\n");
    trace_printf("      the call returned PTHREAD_BARRIER_SERIAL_THREAD to worker %d (the others got 0)\n", winner1);
    trace_printf("    barrier 2 (columns -> done): the call returned PTHREAD_BARRIER_SERIAL_THREAD to worker %d\n", winner2);
    if (winner2 >= 0) {
        const worker_trace_t *t = &g_srv.wtr[winner2];
        trace_printf("      worker %d set state RUNNING -> DONE and called MsgDeliverEvent() for %.1f us, result %s\n",
                     winner2, trace_us(t->t_deliver_end, t->t_deliver_begin),
                     t->deliver_rc == 0 ? "OK (pulse posted to the client)" : strerror(t->deliver_rc));
    }

    /* ---- 5. intermediate data after the row pass ---- */
    trace_printf("\n[5] Intermediate data: the first row of each worker's block, before and after its row FFT\n");
    trace_printf("    (first %u of %u values; the FFT works in place, so the 'before' values are gone afterwards)\n",
                 TRACE_SAMPLES, (unsigned)GRID_COLS);
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        const worker_trace_t *t = &g_srv.wtr[w];
        trace_printf("    worker %u, row %zu\n", w, (size_t)w * (GRID_ROWS / NUM_WORKER_THREADS));
        trace_printf("      before (real)  :");
        for (size_t k = 0; k < TRACE_SAMPLES; k++) trace_printf(" %10.4f", t->before_re[k]);
        trace_printf("\n      after  (real)  :");
        for (size_t k = 0; k < TRACE_SAMPLES; k++) trace_printf(" %10.4f", t->after_re[k]);
        trace_printf("\n      after  (imag)  :");
        for (size_t k = 0; k < TRACE_SAMPLES; k++) trace_printf(" %10.4f", t->after_im[k]);
        trace_printf("\n");
    }
    trace_printf("\n    Energy check (Parseval): for an unnormalised FFT of length N, the sum of |X|^2 over the\n");
    trace_printf("    output equals N times the sum of |x|^2 over the input. Here N = %u, so the ratio must be %u.\n",
                 (unsigned)GRID_COLS, (unsigned)GRID_COLS);
    trace_printf("      worker   energy before   energy after row pass   ratio\n");
    for (unsigned w = 0; w < NUM_WORKER_THREADS; w++) {
        const worker_trace_t *t = &g_srv.wtr[w];
        trace_printf("      %3u     %13.4f   %21.4f   %7.3f\n", w, t->in_energy, t->out_energy,
                     t->in_energy > 0.0 ? t->out_energy / t->in_energy : 0.0);
    }

    /* ---- 6. final result (the buffers are intact until the next SUBMIT) ---- */
    trace_printf("\n[6] Final 2D spectrum, after the column pass (still in the job buffers)\n");
    trace_matrix_d("    F[0][0..7], real part:", g_srv.grid_real, GRID_COLS, 0, 0, 1, TRACE_SAMPLES);
    trace_matrix_d("    F[0][0..7], imaginary part:", g_srv.grid_imag, GRID_COLS, 0, 0, 1, TRACE_SAMPLES);
    trace_top_bins(g_srv.grid_real, g_srv.grid_imag, GRID_ROWS, GRID_COLS, 4);

    trace_printf("\n[7] FETCH: the result is returned with MsgReplyv() as 3 parts: ack (12 bytes), real[] (%zu bytes), imag[] (%zu bytes)\n",
                 (size_t)GRID_PAYLOAD_BYTES, (size_t)GRID_PAYLOAD_BYTES);
    trace_flush();

    printf("[trace] job %u: row pass %.1f us, column pass %.1f us (average per worker), event sent by worker %d; full trace in %s\n",
           g_srv.job_id, rows_avg, cols_avg, winner2, g_trace_path);
}

/* ---------------------------------------------------------------------- */
/* DISPATCHER: handles MSG_FFT_FETCH. Check the job is finished, then reply
 * with ack + real[] + imag[] as one 3-part MsgReplyv(). */
static void handle_fetch(int rcvid, const fft_fetch_hdr_t *hdr)
{
    fft_fetch_ack_t ack = {0};                      /* reply header: status, rows, cols */

    pthread_mutex_lock(&g_srv.lock);

    /* the client asks for a job we do not have */
    if (hdr->job_id != g_srv.job_id) {
        pthread_mutex_unlock(&g_srv.lock);
        fprintf(stderr, "[server] FETCH for unknown job_id %u (current job is %u)\n",
                hdr->job_id, g_srv.job_id);
        ack.status = EINVAL;                        /* unknown job id */
        if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
            fprintf(stderr, "[server] MsgReply failed: %s\n", strerror(errno));
        return;
    }
    if (g_srv.state != JOB_DONE) {
        /* Shouldn't normally happen: the client only fetches after
         * receiving the completion pulse, and the pulse is sent strictly
         * after g_srv.state is set to JOB_DONE. Handled defensively
         * anyway, per requirement #8. */
        pthread_mutex_unlock(&g_srv.lock);
        fprintf(stderr, "[server] FETCH for job %u arrived before it finished\n", hdr->job_id);
        ack.status = EAGAIN;                        /* result not ready yet */
        if (MsgReply(rcvid, EOK, &ack, sizeof(ack)) == -1)
            fprintf(stderr, "[server] MsgReply failed: %s\n", strerror(errno));
        return;
    }

    ack.status = EOK;
    ack.rows   = GRID_ROWS;
    ack.cols   = GRID_COLS;

    /* reply = 3 IOV parts (ack header, real grid, imag grid), sent without
     * copying into a staging buffer */
    iov_t siov[3];
    SETIOV(&siov[0], &ack,            sizeof(ack));         /* part 1: status + size */
    SETIOV(&siov[1], g_srv.grid_real, GRID_PAYLOAD_BYTES);  /* part 2: real[] (128 KB) */
    SETIOV(&siov[2], g_srv.grid_imag, GRID_PAYLOAD_BYTES);  /* part 3: imag[] (128 KB) */

    /* send the 3 parts as one reply; this unblocks the client's MsgSendv() */
    if (MsgReplyv(rcvid, EOK, siov, 3) == -1)
        fprintf(stderr, "[server] MsgReplyv (fetch result) failed: %s\n", strerror(errno));
    else
        printf("[server] job %u fetched, %zu bytes delivered\n",
               hdr->job_id, (size_t)2 * GRID_PAYLOAD_BYTES);

    if (g_srv.trace_active)
        server_trace_dump();     /* lock still held, state still JOB_DONE */

    g_srv.state = JOB_IDLE;  /* ready to accept the next SUBMIT */
    pthread_mutex_unlock(&g_srv.lock);
}

/* ---------------------------------------------------------------------- */
/* Reads the optional --trace N and --trace-file PATH arguments. */
static int parse_args(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(argv[i], "--trace") == 0 && v) {
            g_trace_limit = (unsigned)strtoul(v, NULL, 0);
        } else if (strcmp(argv[i], "--trace-file") == 0 && v) {
            g_trace_path = v;
        } else {
            return -1;
        }
        i++;   /* every option takes a value */
    }
    return 0;
}

/* ---------------------------------------------------------------------- */
/* SERVER ENTRY: init state, start 4 workers, register the name, then loop
 * forever as the dispatcher. */
int main(int argc, char **argv)
{
    /* returned by name_attach: holds the channel id */
    name_attach_t *attach;
    pthread_t      workers[NUM_WORKER_THREADS];
    worker_ctx_t   ctxs[NUM_WORKER_THREADS];

    /* read the optional trace arguments */
    if (parse_args(argc, argv) == -1) {
        fprintf(stderr, "usage: %s [--trace <jobs>] [--trace-file <path>]\n", argv[0]);
        return EXIT_FAILURE;
    }
    /* open the trace file when --trace N was given */
    if (g_trace_limit > 0) {
        if (trace_open(g_trace_path) == -1)
            return EXIT_FAILURE;
        printf("[server] tracing the first %u job(s) to %s\n", g_trace_limit, g_trace_path);
    }

    /* start-up checks: grid sizes must be powers of 2 and divide evenly by 4 */
    if (!fft_is_power_of_two(GRID_ROWS) || !fft_is_power_of_two(GRID_COLS)) {
        fprintf(stderr, "[server] GRID_ROWS/GRID_COLS must be powers of two\n");
        return EXIT_FAILURE;
    }
    if (GRID_ROWS % NUM_WORKER_THREADS != 0 || GRID_COLS % NUM_WORKER_THREADS != 0) {
        fprintf(stderr, "[server] GRID_ROWS/GRID_COLS must divide evenly by NUM_WORKER_THREADS\n");
        return EXIT_FAILURE;
    }

    /* zero the shared state, then allocate the two 128 KB grids */
    memset(&g_srv, 0, sizeof(g_srv));
    g_srv.grid_real = malloc(GRID_PAYLOAD_BYTES);
    g_srv.grid_imag = malloc(GRID_PAYLOAD_BYTES);
    if (!g_srv.grid_real || !g_srv.grid_imag) {
        fprintf(stderr, "[server] malloc failed for grid buffers: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    g_srv.state = JOB_IDLE;

    /* create the mutex, the condition variable and the 4-thread barrier */
    if (pthread_mutex_init(&g_srv.lock, NULL) != 0 ||
        pthread_cond_init(&g_srv.job_posted_cv, NULL) != 0 ||
        pthread_cond_init(&g_srv.trace_done_cv, NULL) != 0 ||
        pthread_barrier_init(&g_srv.stage_barrier, NULL, NUM_WORKER_THREADS) != 0) {
        fprintf(stderr, "[server] failed to initialize synchronization primitives: %s\n",
                strerror(errno));
        return EXIT_FAILURE;
    }

    /* start the 4 persistent workers (they sleep until the first job arrives) */
    for (unsigned i = 0; i < NUM_WORKER_THREADS; i++) {
        ctxs[i].index = i;                          /* worker number 0..3 */
        /* start worker i (pthread_create returns the error code itself) */
        int rc = pthread_create(&workers[i], NULL, worker_thread_fn, &ctxs[i]);
        if (rc != 0) {
            fprintf(stderr, "[server] pthread_create for worker %u failed: %s\n", i, strerror(rc));
            return EXIT_FAILURE;
        }
    }
    printf("[server] %u worker threads started (rows/thread=%u, cols/thread=%u)\n",
           NUM_WORKER_THREADS, GRID_ROWS / NUM_WORKER_THREADS, GRID_COLS / NUM_WORKER_THREADS);

    /* Registers SERVER_NAME under /dev/name/local/ and creates the channel
     * we'll MsgReceive() on -- this is the counterpart to the client's
     * name_open(), per requirement #9. */
    attach = name_attach(NULL, SERVER_NAME, 0);
    if (attach == NULL) {
        fprintf(stderr, "[server] name_attach(\"%s\") failed: %s\n", SERVER_NAME, strerror(errno));
        return EXIT_FAILURE;
    }
    printf("[server] registered as \"%s\", waiting for clients...\n", SERVER_NAME);

    /* DISPATCHER LOOP: take one message at a time and route it by type */
    for (;;) {
        fft_request_t req;

        /* block until a client sends something; rcvid identifies the sender and is
         * needed later to reply */
        int rcvid = MsgReceive(attach->chid, &req, sizeof(req), NULL);
        /* -1 = error: retry if interrupted, otherwise log it and keep serving */
        if (rcvid == -1) {
            if (errno == EINTR) continue;   /* retry, per requirement #8 */
            fprintf(stderr, "[server] MsgReceive failed: %s\n", strerror(errno));
            continue;                        /* keep serving other clients */
        }
        if (rcvid == 0) {
            continue;   /* a pulse landed here; this server doesn't use any
                            pulses on its own channel, so there's nothing
                            to do */
        }

        if (req.type <= _IO_MAX) {
            /* A standard QNX I/O message -- e.g. the _IO_CONNECT that
             * name_open() itself generates on every client connect. This
             * must be acknowledged or the client's name_open() call fails. */
            if (MsgReply(rcvid, EOK, NULL, 0) == -1)
                fprintf(stderr, "[server] MsgReply (IO ack) failed: %s\n", strerror(errno));
            continue;
        }

        /* our two custom message types */
        switch (req.type) {
            case MSG_FFT_SUBMIT:
                handle_submit(rcvid, &req.submit);
                break;
            case MSG_FFT_FETCH:
                handle_fetch(rcvid, &req.fetch);
                break;
            default:
                fprintf(stderr, "[server] unknown message type 0x%x\n", req.type);
                if (MsgError(rcvid, ENOSYS) == -1)
                    fprintf(stderr, "[server] MsgError failed: %s\n", strerror(errno));
        }
    }

    /* Unreachable in this design (the server runs until killed); left here
     * to document proper teardown order if a SHUTDOWN message is ever
     * added. */
    name_detach(attach, 0);
    trace_close();
    return EXIT_SUCCESS;
}

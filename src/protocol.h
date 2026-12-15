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
 * File: protocol.h
 * What it does:
 *   Shared header included by fft_server, fft_client and fft_thermal.
 *   Defines the whole client/server message contract in one place:
 *   server name, grid size, message types, SUBMIT/FETCH structs, pulse code.
 * =========================================================================*/

#ifndef PROTOCOL_H
#define PROTOCOL_H

/* ============================================================================
 * protocol.h -- wire format shared by fft_server and fft_client
 *
 * This is the single source of truth for the client/server contract
 * (requirement #5: message definitions live in one common header). Both
 * binaries #include this file and nothing else defines the message layout.
 *
 * ---------------------------------------------------------------------------
 * Grid geometry
 * ---------------------------------------------------------------------------
 * The server accelerates a 2D real-valued sensor grid of GRID_ROWS x
 * GRID_COLS doubles (131072 bytes > the 64 KB minimum payload requirement)
 * using a row-column decomposed 2D FFT:
 *
 *   Phase 1 (rows)    : each worker runs a 1D FFT along its assigned block
 *                        of rows                      -> intermediate
 *                                                          complex grid
 *                        [ barrier: every worker must finish phase 1 before
 *                          any worker starts phase 2 -- otherwise a column
 *                          pass could read a row that hasn't been
 *                          transformed yet (a race). ]
 *   Phase 2 (columns) : each worker runs a 1D FFT along its assigned block
 *                        of columns of the intermediate result
 *                        -> final 2D frequency-domain grid
 *
 * Both GRID_ROWS and GRID_COLS must be powers of two (required by the
 * radix-2 Cooley-Tukey kernel) and must divide evenly by
 * NUM_WORKER_THREADS, so row/column blocks split without a remainder.
 *
 * ---------------------------------------------------------------------------
 * Message flow (requirement #10: async completion via event, not a long
 * synchronous reply)
 * ---------------------------------------------------------------------------
 *   1. client -> server : MSG_FFT_SUBMIT   (multi-part IOV: header + one
 *                                            part per worker's row block)
 *      server -> client : fft_submit_ack_t (job_id, accepted/rejected)
 *                          -- server replies immediately; the FFT itself
 *                             runs in the background worker pool.
 *   2. server -> client : SIGEV_PULSE, once the worker pool finishes the
 *                          job (delivered via MsgDeliverEvent()).
 *   3. client -> server : MSG_FFT_FETCH    (job_id)
 *      server -> client : fft_fetch_ack_t + multi-part IOV (real[], imag[])
 * ==========================================================================*/

#include <stdint.h>
#include <sys/iomsg.h>      /* _IO_MAX -- keeps our custom message types out
                                of QNX's reserved I/O message-type range   */
#include <sys/neutrino.h>   /* struct sigevent, _PULSE_CODE_MINAVAIL       */

/* ---- server identity ---------------------------------------------------
 * The client connects using name_open() only (requirement #9); the server
 * registers this same name with name_attach().                            */
#define SERVER_NAME               "fft_accel_svr"   /* name the server registers */

/* ---- grid / worker-pool geometry ---------------------------------------*/
/* grid height, a power of 2 (FFT needs it) */
#define GRID_ROWS                 128u
/* grid width, a power of 2 */
#define GRID_COLS                 128u
/* 16384 samples in total */
#define GRID_ELEMENTS             ((size_t)GRID_ROWS * (size_t)GRID_COLS)
#define GRID_PAYLOAD_BYTES        (GRID_ELEMENTS * sizeof(double))  /* 131072 B */
#define NUM_WORKER_THREADS        4u                /* FFT worker threads in the server */

/* ---- client connect timeout (requirement #7) ---------------------------*/
#define CONNECT_TIMEOUT_SEC       10                /* client gives up after this many seconds */
#define CONNECT_RETRY_MS          200               /* pause between name_open() retries */

/* ---- message type codes --------------------------------------------------
 * Offset from _IO_MAX so we can never collide with a reserved QNX I/O
 * message type (e.g. the _IO_CONNECT that name_open() itself generates).  */
#define MSG_FFT_SUBMIT            (_IO_MAX + 1)     /* client -> server: start an FFT job */
#define MSG_FFT_FETCH             (_IO_MAX + 2)     /* client -> server: send me the result */

/* ---- pulse code used for the async completion event ---------------------*/
#define FFT_RESULT_PULSE_CODE     _PULSE_CODE_MINAVAIL  /* pulse code meaning 'FFT job finished' */

/* ---- SUBMIT --------------------------------------------------------------*/
/* SUBMIT request header (client -> server). It is the first IOV part of
 * MsgSendv(); the 128 KB grid follows it as 4 more parts, one per worker's
 * row block. */
typedef struct fft_submit_hdr {
    uint16_t         type;              /* MSG_FFT_SUBMIT                  */
    uint32_t         rows;              /* must equal GRID_ROWS            */
    uint32_t         cols;              /* must equal GRID_COLS            */
    uint32_t         payload_bytes;     /* must equal GRID_PAYLOAD_BYTES   */
    struct sigevent  completion_event;  /* client's registered SIGEV_PULSE;
                                            the server fires this with
                                            MsgDeliverEvent() when the FFT
                                            for this job is done           */
} fft_submit_hdr_t;

/* Server's immediate reply to SUBMIT: a status (EOK / EBUSY / EINVAL) and
 * the job id the client must quote in its FETCH. */
typedef struct fft_submit_ack {
    int32_t          status;   /* EOK, EBUSY (a job is already running),
                                   EINVAL (bad geometry), or an errno from a
                                   failed MsgReadv() on the server          */
    uint32_t         job_id;
} fft_submit_ack_t;

/* ---- FETCH -----------------------------------------------------------------*/
/* FETCH request (client -> server): 'give me the result of job_id'. */
typedef struct fft_fetch_hdr {
    uint16_t         type;      /* MSG_FFT_FETCH                          */
    uint32_t         job_id;    /* the job_id returned by the SUBMIT ack  */
} fft_fetch_hdr_t;

/* Reply to FETCH. This small header comes first; real[] and imag[] follow
 * as the 2nd and 3rd IOV part of the same reply (12 + 2 x 131072 bytes). */
typedef struct fft_fetch_ack {
    int32_t          status;    /* EOK, EINVAL (unknown job_id), EAGAIN
                                    (job not finished yet -- shouldn't
                                    normally happen, since the client only
                                    fetches after the completion pulse)   */
    uint32_t         rows;
    uint32_t         cols;
    /* real[rows*cols] and imag[rows*cols] follow as separate IOV parts  */
} fft_fetch_ack_t;

/* ---- dispatch union --------------------------------------------------------
 * Every request starts with a uint16_t `type` field at offset 0, so the
 * server can MsgReceive() into this union, inspect .type, and then
 * reinterpret the same bytes as the correct variant -- without needing to
 * guess the message size ahead of time. This mirrors the same pattern QNX's
 * own resource-manager framework uses internally for its message union. */
typedef union fft_request {
    uint16_t          type;
    fft_submit_hdr_t  submit;
    fft_fetch_hdr_t   fetch;
} fft_request_t;

#endif /* PROTOCOL_H */

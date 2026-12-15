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
 * File: trace.h
 * What it does:
 *   Interface of the optional trace module: writes human-readable tables
 *   (sensor values, grids, per-worker timings, messages) to a text file
 *   for the demo. Linked into the server and both clients.
 * =========================================================================*/

#ifndef TRACE_H
#define TRACE_H

/* ============================================================================
 * trace.h -- step-by-step trace output for the demo / viva
 *
 * Writes human-readable tables (sensor values, intermediate grids, per-worker
 * timings, message fields) to a text file. Pure C, no QNX calls, so the same
 * module is linked into the server and both clients.
 *
 * The trace is off unless a program opens a file with trace_open(); every
 * other function is then a cheap no-op. Programs only call these functions
 * from ONE thread (the dispatcher or the main thread), never from the FFT
 * workers, so no locking is needed here.
 * ==========================================================================*/

#include <stddef.h>
#include <stdint.h>

/* Monotonic clock in nanoseconds (same clock on every process of the Pi, so
 * client and server traces can be lined up). Returns 0 if the clock fails. */
uint64_t trace_now_ns(void);

/* (later - earlier) in microseconds. */
double trace_us(uint64_t later, uint64_t earlier);

/* Opens (truncates) the trace file. 0 on success, -1 on error (message
 * printed to stderr). */
int  trace_open(const char *path);
void trace_close(void);
int  trace_enabled(void);
void trace_flush(void);

void trace_printf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/* A blank line, a rule of '=' and the title. */
void trace_heading(const char *title);

/* Print a window of a row-major matrix. base points at element
 * (row0, col0); stride is the number of elements per full row. The row and
 * column indices printed are row0.. and col0.. so the numbers can be found
 * in the full grid. */
void trace_matrix_d(const char *label, const double *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols);
void trace_matrix_f(const char *label, const float *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols);
void trace_matrix_i(const char *label, const int *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols);

/* One line: min, max and mean of n values. */
void trace_stats_d(const char *label, const double *v, size_t n);

/* The 'count' largest magnitudes of an rows x cols complex spectrum,
 * excluding the DC bin [0][0], with their row and column index. */
void trace_top_bins(const double *re, const double *im,
                    size_t rows, size_t cols, unsigned count);

#endif /* TRACE_H */

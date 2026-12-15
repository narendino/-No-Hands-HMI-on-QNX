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
 * File: trace.c
 * What it does:
 *   Implementation of the trace module. Every function does nothing unless
 *   trace_open() was called, so normal runs are unaffected.
 * =========================================================================*/

/* ============================================================================
 * trace.c -- see trace.h
 * ==========================================================================*/

#include "trace.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* the trace file; NULL means tracing is off */
static FILE *s_file        = NULL;
static int   s_write_error = 0;

/* report a write error once instead of on every call */
static void note_write_error(void)
{
    if (!s_write_error) {
        s_write_error = 1;
        fprintf(stderr, "[trace] write failed: %s\n", strerror(errno));
    }
}

/* ---------------------------------------------------------------------- */
/* monotonic timestamp in nanoseconds */
uint64_t trace_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == -1)
        return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* difference of two timestamps, in microseconds */
double trace_us(uint64_t later, uint64_t earlier)
{
    return ((double)later - (double)earlier) / 1000.0;
}

/* ---------------------------------------------------------------------- */
/* open (truncate) the trace file */
int trace_open(const char *path)
{
    if (s_file != NULL)
        trace_close();
    s_file = fopen(path, "w");
    if (s_file == NULL) {
        fprintf(stderr, "[trace] cannot open \"%s\": %s\n", path, strerror(errno));
        return -1;
    }
    s_write_error = 0;
    return 0;
}

void trace_close(void)
{
    if (s_file == NULL)
        return;
    if (fclose(s_file) != 0)
        fprintf(stderr, "[trace] close failed: %s\n", strerror(errno));
    s_file = NULL;
}

/* true while a trace file is open */
int trace_enabled(void)
{
    return s_file != NULL;
}

void trace_flush(void)
{
    if (s_file != NULL && fflush(s_file) != 0)
        note_write_error();
}

/* ---------------------------------------------------------------------- */
/* printf into the trace file; does nothing when tracing is off */
void trace_printf(const char *fmt, ...)
{
    if (s_file == NULL)
        return;
    va_list ap;
    va_start(ap, fmt);
    int rc = vfprintf(s_file, fmt, ap);
    va_end(ap);
    if (rc < 0)
        note_write_error();
}

/* blank line, a rule of '=' and the title */
void trace_heading(const char *title)
{
    trace_printf("\n==============================================================================\n");
    trace_printf("%s\n", title);
    trace_printf("==============================================================================\n");
}

/* ---------------------------------------------------------------------- */
/* Print a window of a matrix as a table with row/column labels
 * (double version; the float and int versions below are the same). */
void trace_matrix_d(const char *label, const double *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols)
{
    if (s_file == NULL)
        return;
    /* title line, then the column header c<col0>, c<col0+1>, ... */
    trace_printf("%s\n          ", label);
    for (size_t c = 0; c < cols; c++) {
        char name[24];
        snprintf(name, sizeof(name), "c%zu", col0 + c);
        trace_printf(" %10s", name);
    }
    trace_printf("\n");
    /* one line per row: the row label, then the values */
    for (size_t r = 0; r < rows; r++) {
        trace_printf("    r%-4zu ", row0 + r);
        for (size_t c = 0; c < cols; c++)
            trace_printf(" %10.4f", base[r * stride + c]);
        trace_printf("\n");
    }
}

void trace_matrix_f(const char *label, const float *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols)
{
    if (s_file == NULL)
        return;
    trace_printf("%s\n          ", label);
    for (size_t c = 0; c < cols; c++) {
        char name[24];
        snprintf(name, sizeof(name), "c%zu", col0 + c);
        trace_printf(" %10s", name);
    }
    trace_printf("\n");
    for (size_t r = 0; r < rows; r++) {
        trace_printf("    r%-4zu ", row0 + r);
        for (size_t c = 0; c < cols; c++)
            trace_printf(" %10.3f", (double)base[r * stride + c]);
        trace_printf("\n");
    }
}

void trace_matrix_i(const char *label, const int *base, size_t stride,
                    size_t row0, size_t col0, size_t rows, size_t cols)
{
    if (s_file == NULL)
        return;
    trace_printf("%s\n          ", label);
    for (size_t c = 0; c < cols; c++) {
        char name[24];
        snprintf(name, sizeof(name), "c%zu", col0 + c);
        trace_printf(" %10s", name);
    }
    trace_printf("\n");
    for (size_t r = 0; r < rows; r++) {
        trace_printf("    r%-4zu ", row0 + r);
        for (size_t c = 0; c < cols; c++)
            trace_printf(" %10d", base[r * stride + c]);
        trace_printf("\n");
    }
}

/* ---------------------------------------------------------------------- */
/* one line with min, max and mean of n values */
void trace_stats_d(const char *label, const double *v, size_t n)
{
    if (s_file == NULL || n == 0)
        return;
    double lo = v[0], hi = v[0], sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
        sum += v[i];
    }
    trace_printf("%s: min %.4f  max %.4f  mean %.4f  (%zu values)\n",
                 label, lo, hi, sum / (double)n, n);
}

/* ---------------------------------------------------------------------- */
/* List the 'count' largest spectrum bins (DC excluded): scan every bin and
 * keep a short sorted list of the best ones. */
void trace_top_bins(const double *re, const double *im,
                    size_t rows, size_t cols, unsigned count)
{
    if (s_file == NULL)
        return;
    if (count > 8) count = 8;                       /* the arrays below hold at most 8 */

    double   best_mag[8] = { 0 };                   /* best magnitudes, largest first */
    size_t   best_idx[8] = { 0 };
    unsigned found = 0;

    for (size_t i = 1; i < rows * cols; i++) {            /* i = 0 is DC */
        const double mag = hypot(re[i], im[i]);
        /* insertion sort: find where this magnitude belongs in the list */
        unsigned pos = found;
        while (pos > 0 && best_mag[pos - 1] < mag)
            pos--;
        if (pos >= count)                           /* not among the best: skip it */
            continue;
        const unsigned last = (found < count) ? found : count - 1;
        /* shift the smaller entries down by one place */
        for (unsigned k = last; k > pos; k--) {
            best_mag[k] = best_mag[k - 1];
            best_idx[k] = best_idx[k - 1];
        }
        best_mag[pos] = mag;
        best_idx[pos] = i;
        if (found < count)
            found++;
    }

    trace_printf("largest bins (DC excluded): row = vertical frequency, col = horizontal frequency\n");
    for (unsigned k = 0; k < found; k++)
        trace_printf("    F[%zu][%zu]  magnitude %.1f\n",
                     best_idx[k] / cols, best_idx[k] % cols, best_mag[k]);
}

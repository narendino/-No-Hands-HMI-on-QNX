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
 * File: thermal.c
 * What it does:
 *   Helpers for fft_thermal: fake sensor frames, 8x8 -> 128x128 upsampling,
 *   pre-FFT conditioning, spectrum cropping, JSON and ANSI output. Pure C.
 * =========================================================================*/

/* ============================================================================
 * thermal.c -- see thermal.h
 * ==========================================================================*/

#include "thermal.h"

#include <math.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------------------------------------------------------------- */
/* Fake sensor for the VM: a Gaussian hot spot moving over a 24 C background
 * with a little deterministic noise. */
void thermal_synthetic_frame(float out[THERMAL_PIXELS], unsigned seq)
{
    const double t  = (double)seq * 0.15;           /* time advances with the frame number */
    /* hot-spot centre (cx, cy) wanders around inside the 8x8 area */
    const double cx = 3.5 + 2.5 * sin(t);
    const double cy = 3.5 + 2.0 * sin(0.7 * t + 1.0);
    const double two_sigma_sq = 2.0 * 1.2 * 1.2;    /* 2 * sigma^2, sigma = 1.2 pixels */

    for (unsigned r = 0; r < THERMAL_ROWS; r++) {
        for (unsigned c = 0; c < THERMAL_COLS; c++) {
            const unsigned idx = r * THERMAL_COLS + c;
            const double dx = (double)c - cx;
            const double dy = (double)r - cy;

            /* Small integer hash instead of rand(): same noise on every
             * machine, so host and target output can be compared. */
            uint32_t h = (uint32_t)seq * 2654435761u ^ (idx * 40503u + 12345u);
            h ^= h >> 13;
            h *= 1274126177u;
            h ^= h >> 16;
            /* turn the hash into noise of +-0.15 C */
            const double noise = ((double)(h & 0xFFFFu) / 65535.0 - 0.5) * 0.3;

            /* pixel = 24 C background + 9 C Gaussian hot spot + noise */
            out[idx] = (float)(24.0 + 9.0 * exp(-(dx * dx + dy * dy) / two_sigma_sq)
                               + noise);
        }
    }
}

/* ---------------------------------------------------------------------- */
/* 8x8 -> 128x128 bilinear: for every output pixel, blend the 4 nearest
 * sensor pixels. */
void thermal_upsample(const float src[THERMAL_PIXELS], double *dst,
                      size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        /* map output row r to a position in the 8x8 source: y0 = row above,
         * wy = blend weight (columns are done the same way below) */
        const double fy = (double)r * (THERMAL_ROWS - 1) / (double)(rows - 1);
        size_t y0 = (size_t)fy;
        if (y0 > THERMAL_ROWS - 2) y0 = THERMAL_ROWS - 2;  /* keep y0 + 1 inside the image */
        const double wy = fy - (double)y0;

        for (size_t c = 0; c < cols; c++) {
            const double fx = (double)c * (THERMAL_COLS - 1) / (double)(cols - 1);
            size_t x0 = (size_t)fx;
            if (x0 > THERMAL_COLS - 2) x0 = THERMAL_COLS - 2;
            const double wx = fx - (double)x0;

            /* blend left/right in the upper and lower rows, then vertically */
            const double top = (1.0 - wx) * src[y0 * THERMAL_COLS + x0]
                             +        wx  * src[y0 * THERMAL_COLS + x0 + 1];
            const double bot = (1.0 - wx) * src[(y0 + 1) * THERMAL_COLS + x0]
                             +        wx  * src[(y0 + 1) * THERMAL_COLS + x0 + 1];
            /* vertical blend gives the output pixel */
            dst[r * cols + c] = (1.0 - wy) * top + wy * bot;
        }
    }
}

/* ---------------------------------------------------------------------- */
/* Conditioning before the FFT: subtract the mean (removes the huge DC bin)
 * and apply a 2D Hann window (removes edge leakage). */
void thermal_prepare_for_fft(double *grid, size_t rows, size_t cols)
{
    /* mean of the whole grid */
    double sum = 0.0;
    for (size_t i = 0; i < rows * cols; i++)
        sum += grid[i];
    const double mean = sum / (double)(rows * cols);

    for (size_t r = 0; r < rows; r++) {
        /* Hann weight for this row (column weight wc is done the same way) */
        const double wr = 0.5 - 0.5 * cos(2.0 * M_PI * (double)r / (double)rows);
        for (size_t c = 0; c < cols; c++) {
            const double wc = 0.5 - 0.5 * cos(2.0 * M_PI * (double)c / (double)cols);
            /* centre on 0, then fade the edges to 0 */
            grid[r * cols + c] = (grid[r * cols + c] - mean) * wr * wc;
        }
    }
}

/* ---------------------------------------------------------------------- */
/* Takes the 32x32 block around DC out of the 128x128 server result and
 * converts it to log10(1 + |F|) so it can be displayed. */
void thermal_spectrum_crop(const double *re, const double *im,
                           size_t rows, size_t cols,
                           float out[SPECTRUM_BINS])
{
    for (size_t i = 0; i < SPECTRUM_SIDE; i++) {
        /* i = 0 .. SIDE-1  ->  frequency -HALF .. HALF-1; negative
         * frequencies live at the far end of the FFT output. */
        const size_t row = (i + rows - SPECTRUM_HALF) % rows;
        for (size_t j = 0; j < SPECTRUM_SIDE; j++) {
            const size_t col = (j + cols - SPECTRUM_HALF) % cols;  /* same shift for the column */
            const size_t k = row * cols + col;
            /* log scale: log10(1 + |F|) */
            out[i * SPECTRUM_SIDE + j] = (float)log10(1.0 + hypot(re[k], im[k]));
        }
    }
}

/* ---------------------------------------------------------------------- */
/* min / max / mean of the 8x8 frame (colour scale and status line) */
void thermal_frame_stats(const float temps[THERMAL_PIXELS],
                         float *min_c, float *max_c, float *mean_c)
{
    float lo = temps[0], hi = temps[0];
    double sum = 0.0;
    for (unsigned i = 0; i < THERMAL_PIXELS; i++) {
        if (temps[i] < lo) lo = temps[i];
        if (temps[i] > hi) hi = temps[i];
        sum += temps[i];
    }
    *min_c  = lo;
    *max_c  = hi;
    *mean_c = (float)(sum / THERMAL_PIXELS);
}

/* ---------------------------------------------------------------------- */
/* Output 1: one JSON line per frame (frame no., latency, ambient, 64 temps,
 * 1024 spectrum bins). viewer.py reads this. */
void thermal_print_json(FILE *out, unsigned long seq, double latency_ms,
                        float ambient_c,
                        const float temps[THERMAL_PIXELS],
                        const float spectrum[SPECTRUM_BINS])
{
    /* start of the JSON object: seq, latency, ambient (null if unknown) */
    fprintf(out, "{\"seq\":%lu,\"lat_ms\":%.3f,\"ambient\":", seq, latency_ms);
    if (isnan(ambient_c))
        fputs("null", out);
    else
        fprintf(out, "%.2f", (double)ambient_c);

    /* the 64 sensor temperatures */
    fputs(",\"t\":[", out);
    for (unsigned i = 0; i < THERMAL_PIXELS; i++)
        fprintf(out, "%s%.2f", i ? "," : "", (double)temps[i]);

    /* the 1024 spectrum values (32 x 32) */
    fputs("],\"s\":[", out);
    for (unsigned i = 0; i < SPECTRUM_BINS; i++)
        fprintf(out, "%s%.2f", i ? "," : "", (double)spectrum[i]);

    fputs("]}\n", out);
    fflush(out);   /* the viewer is on the other end of a pipe (ssh) */
}

/* ---------------------------------------------------------------------- */
/* Output 2: 8x8 colour heat map in the terminal (ANSI 256 colours). */
void thermal_print_ansi(FILE *out, unsigned long seq, double latency_ms,
                        const float temps[THERMAL_PIXELS], int redraw)
{
    /* 256-colour palette, dark to bright: black, blue, purple, red, orange,
     * yellow, white. */
    static const unsigned char heat[] = {
        16, 17, 53, 89, 125, 161, 197, 202, 208, 214, 220, 226, 229, 231
    };
    const int levels = (int)(sizeof(heat) / sizeof(heat[0]));

    float lo, hi, mean;
    /* the colour scale runs from the frame's minimum to its maximum */
    thermal_frame_stats(temps, &lo, &hi, &mean);
    float span = hi - lo;
    if (span < 2.0f) span = 2.0f;   /* do not blow sensor noise up to full scale */

    /* move the cursor up so this frame overwrites the previous one */
    if (redraw)
        fprintf(out, "\x1b[%uA", THERMAL_ROWS + 1u);

    for (unsigned r = 0; r < THERMAL_ROWS; r++) {
        for (unsigned c = 0; c < THERMAL_COLS; c++) {
            /* scale this pixel to a palette index 0..13 */
            int level = (int)((temps[r * THERMAL_COLS + c] - lo) / span
                              * (float)(levels - 1) + 0.5f);
            if (level < 0) level = 0;
            if (level > levels - 1) level = levels - 1;
            /* print 4 spaces with the palette colour as background = one coloured cell */
            fprintf(out, "\x1b[48;5;%um    \x1b[0m", (unsigned)heat[level]);
        }
        fputs("\x1b[K\n", out);                     /* clear to end of line, next row */
    }
    /* status line: frame number, latency, min / max / mean */
    fprintf(out, "frame %lu  FFT round trip %.2f ms  min %.1f  max %.1f  mean %.1f C\x1b[K\n",
            seq, latency_ms, (double)lo, (double)hi, (double)mean);
    fflush(out);
}

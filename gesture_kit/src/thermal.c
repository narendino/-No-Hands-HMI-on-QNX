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
void thermal_synthetic_frame(float out[THERMAL_PIXELS], unsigned seq)
{
    const double t  = (double)seq * 0.15;
    const double cx = 3.5 + 2.5 * sin(t);
    const double cy = 3.5 + 2.0 * sin(0.7 * t + 1.0);
    const double two_sigma_sq = 2.0 * 1.2 * 1.2;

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
            const double noise = ((double)(h & 0xFFFFu) / 65535.0 - 0.5) * 0.3;

            out[idx] = (float)(24.0 + 9.0 * exp(-(dx * dx + dy * dy) / two_sigma_sq)
                               + noise);
        }
    }
}

/* ---------------------------------------------------------------------- */
void thermal_upsample(const float src[THERMAL_PIXELS], double *dst,
                      size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const double fy = (double)r * (THERMAL_ROWS - 1) / (double)(rows - 1);
        size_t y0 = (size_t)fy;
        if (y0 > THERMAL_ROWS - 2) y0 = THERMAL_ROWS - 2;
        const double wy = fy - (double)y0;

        for (size_t c = 0; c < cols; c++) {
            const double fx = (double)c * (THERMAL_COLS - 1) / (double)(cols - 1);
            size_t x0 = (size_t)fx;
            if (x0 > THERMAL_COLS - 2) x0 = THERMAL_COLS - 2;
            const double wx = fx - (double)x0;

            const double top = (1.0 - wx) * src[y0 * THERMAL_COLS + x0]
                             +        wx  * src[y0 * THERMAL_COLS + x0 + 1];
            const double bot = (1.0 - wx) * src[(y0 + 1) * THERMAL_COLS + x0]
                             +        wx  * src[(y0 + 1) * THERMAL_COLS + x0 + 1];
            dst[r * cols + c] = (1.0 - wy) * top + wy * bot;
        }
    }
}

/* ---------------------------------------------------------------------- */
void thermal_prepare_for_fft(double *grid, size_t rows, size_t cols)
{
    double sum = 0.0;
    for (size_t i = 0; i < rows * cols; i++)
        sum += grid[i];
    const double mean = sum / (double)(rows * cols);

    for (size_t r = 0; r < rows; r++) {
        const double wr = 0.5 - 0.5 * cos(2.0 * M_PI * (double)r / (double)rows);
        for (size_t c = 0; c < cols; c++) {
            const double wc = 0.5 - 0.5 * cos(2.0 * M_PI * (double)c / (double)cols);
            grid[r * cols + c] = (grid[r * cols + c] - mean) * wr * wc;
        }
    }
}

/* ---------------------------------------------------------------------- */
void thermal_spectrum_crop(const double *re, const double *im,
                           size_t rows, size_t cols,
                           float out[SPECTRUM_BINS])
{
    for (size_t i = 0; i < SPECTRUM_SIDE; i++) {
        /* i = 0 .. SIDE-1  ->  frequency -HALF .. HALF-1; negative
         * frequencies live at the far end of the FFT output. */
        const size_t row = (i + rows - SPECTRUM_HALF) % rows;
        for (size_t j = 0; j < SPECTRUM_SIDE; j++) {
            const size_t col = (j + cols - SPECTRUM_HALF) % cols;
            const size_t k = row * cols + col;
            out[i * SPECTRUM_SIDE + j] = (float)log10(1.0 + hypot(re[k], im[k]));
        }
    }
}

/* ---------------------------------------------------------------------- */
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
void thermal_print_json(FILE *out, unsigned long seq, double latency_ms,
                        float ambient_c,
                        const float temps[THERMAL_PIXELS],
                        const float spectrum[SPECTRUM_BINS])
{
    fprintf(out, "{\"seq\":%lu,\"lat_ms\":%.3f,\"ambient\":", seq, latency_ms);
    if (isnan(ambient_c))
        fputs("null", out);
    else
        fprintf(out, "%.2f", (double)ambient_c);

    fputs(",\"t\":[", out);
    for (unsigned i = 0; i < THERMAL_PIXELS; i++)
        fprintf(out, "%s%.2f", i ? "," : "", (double)temps[i]);

    fputs("],\"s\":[", out);
    for (unsigned i = 0; i < SPECTRUM_BINS; i++)
        fprintf(out, "%s%.2f", i ? "," : "", (double)spectrum[i]);

    fputs("]}\n", out);
    fflush(out);   /* the viewer is on the other end of a pipe (ssh) */
}

/* ---------------------------------------------------------------------- */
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
    thermal_frame_stats(temps, &lo, &hi, &mean);
    float span = hi - lo;
    if (span < 2.0f) span = 2.0f;   /* do not blow sensor noise up to full scale */

    if (redraw)
        fprintf(out, "\x1b[%uA", THERMAL_ROWS + 1u);

    for (unsigned r = 0; r < THERMAL_ROWS; r++) {
        for (unsigned c = 0; c < THERMAL_COLS; c++) {
            int level = (int)((temps[r * THERMAL_COLS + c] - lo) / span
                              * (float)(levels - 1) + 0.5f);
            if (level < 0) level = 0;
            if (level > levels - 1) level = levels - 1;
            fprintf(out, "\x1b[48;5;%um    \x1b[0m", (unsigned)heat[level]);
        }
        fputs("\x1b[K\n", out);
    }
    fprintf(out, "frame %lu  FFT round trip %.2f ms  min %.1f  max %.1f  mean %.1f C\x1b[K\n",
            seq, latency_ms, (double)lo, (double)hi, (double)mean);
    fflush(out);
}

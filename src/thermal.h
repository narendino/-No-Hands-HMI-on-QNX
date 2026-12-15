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
 * File: thermal.h
 * What it does:
 *   Interface of the helper functions used only by fft_thermal: sensor frame ->
 *   128x128 FFT input, FFT result -> something viewable (JSON line / console).
 * =========================================================================*/

#ifndef THERMAL_H
#define THERMAL_H

/* ============================================================================
 * thermal.h -- turns an 8x8 thermal frame into a 128x128 FFT input and the
 *              FFT result into something a person can look at.
 *
 * Pure C, no QNX calls: it can be built and tested on any host. Used by
 * client.c only. The server never sees any of this; it just receives a
 * GRID_ROWS x GRID_COLS grid of doubles like it always did.
 * ==========================================================================*/

#include <stddef.h>
#include <stdio.h>

#define THERMAL_ROWS     8u
#define THERMAL_COLS     8u
#define THERMAL_PIXELS   (THERMAL_ROWS * THERMAL_COLS)

/* The spectrum sent to the viewer is the SPECTRUM_SIDE x SPECTRUM_SIDE block
 * of bins around DC (zero frequency in the middle). An upsampled 8x8 image
 * keeps almost all its energy at low spatial frequencies, so the other
 * ~94% of the 128 x 128 spectrum is empty and not worth sending. */
#define SPECTRUM_HALF    16u
#define SPECTRUM_SIDE    (2u * SPECTRUM_HALF)
#define SPECTRUM_BINS    (SPECTRUM_SIDE * SPECTRUM_SIDE)

/* A warm spot moving across a 24 C background, with a little noise. Stands in
 * for the sensor when none is attached (e.g. on the VM). Deterministic. */
void thermal_synthetic_frame(float out[THERMAL_PIXELS], unsigned seq);

/* Bilinear upsample of the 8x8 frame to rows x cols doubles (row-major).
 * Corners map to corners. Adds no information; it only makes the input big
 * enough to be a meaningful payload and gives a smooth image. */
void thermal_upsample(const float src[THERMAL_PIXELS], double *dst,
                      size_t rows, size_t cols);

/* Removes the mean (otherwise the DC bin, roughly ambient temperature x
 * rows x cols, dwarfs everything else) and applies a 2D Hann window (the
 * image edges are not periodic, so without it the spectrum smears into a
 * bright cross along the axes). In place. */
void thermal_prepare_for_fft(double *grid, size_t rows, size_t cols);

/* log10(1 + |F|) of the bins around DC, arranged so DC is at
 * [SPECTRUM_HALF][SPECTRUM_HALF]. re/im are rows x cols as returned by the
 * server; rows and cols must each be at least SPECTRUM_SIDE. */
void thermal_spectrum_crop(const double *re, const double *im,
                           size_t rows, size_t cols,
                           float out[SPECTRUM_BINS]);

void thermal_frame_stats(const float temps[THERMAL_PIXELS],
                         float *min_c, float *max_c, float *mean_c);

/* One JSON object per line, flushed. This is what viewer.py reads.
 * ambient_c may be NAN, printed as null. */
void thermal_print_json(FILE *out, unsigned long seq, double latency_ms,
                        float ambient_c,
                        const float temps[THERMAL_PIXELS],
                        const float spectrum[SPECTRUM_BINS]);

/* A colour heat map of the 8x8 frame for a plain terminal (ANSI 256 colour).
 * redraw != 0 moves the cursor back up first, so frames overwrite each other. */
void thermal_print_ansi(FILE *out, unsigned long seq, double latency_ms,
                        const float temps[THERMAL_PIXELS], int redraw);

#endif /* THERMAL_H */

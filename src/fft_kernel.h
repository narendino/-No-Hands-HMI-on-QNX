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
 * File: fft_kernel.h
 * What it does:
 *   Interface of the 1D FFT routine. Used only by the server's worker threads.
 * =========================================================================*/

#ifndef FFT_KERNEL_H
#define FFT_KERNEL_H

#include <stddef.h>

/* In-place iterative radix-2 Cooley-Tukey FFT (Decimation-In-Time).
 *
 * re/im   : parallel arrays of length n holding the real / imaginary parts.
 *           On return they hold the transformed (frequency-domain, or
 *           reconstructed time-domain if inverse != 0) values.
 * n       : transform length; MUST be a power of two. Checked once at
 *           server start-up via fft_is_power_of_two() rather than on every
 *           call, since GRID_ROWS/GRID_COLS are fixed for the process's
 *           lifetime.
 * inverse : 0 for a forward DFT, non-zero for an inverse DFT (applies the
 *           1/n scaling). Not used by this project's forward-only server,
 *           but kept general since the cost of supporting it is one branch.
 */
void fft_1d_inplace(double *re, double *im, size_t n, int inverse);

/* Start-up sanity check only. */
int fft_is_power_of_two(size_t n);

#endif /* FFT_KERNEL_H */

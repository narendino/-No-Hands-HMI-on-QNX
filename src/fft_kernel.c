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
 * File: fft_kernel.c
 * What it does:
 *   Radix-2 decimation-in-time FFT, computed in place: bit-reversal reorder,
 *   then log2(n) butterfly stages. Pure maths, no QNX calls. The server's
 *   workers call it once per row and once per column of the grid.
 * =========================================================================*/

/* ============================================================================
 * fft_kernel.c -- standalone 1D FFT kernel, independent of message passing
 *
 * Kept separate from server.c on purpose: this file has zero QNX-specific
 * code in it, so it can be unit-tested or reused on its own. server.c calls
 * fft_1d_inplace() once per row (phase 1) and once per column (phase 2).
 * ==========================================================================*/

#include <math.h>
#include "fft_kernel.h"

/* True when n has exactly one bit set (radix-2 needs n = 2, 4, 8, ...). */
int fft_is_power_of_two(size_t n)
{
    return (n != 0) && ((n & (n - 1)) == 0);
}

/* Classic iterative bit-reversal permutation -- required before the
 * iterative butterfly passes below can run in place. */
static void bit_reverse_permute(double *re, double *im, size_t n)
{
    /* j follows the bit-reversed value of i (a reversed counter that carries
     * towards the lower bits). */
    size_t j = 0;

    /* visit every index i; j is its bit-reversed partner (stepped at the end
     * of each pass) */
    for (size_t i = 0; i < n - 1; i++) {
        /* swap each pair once (only when i < j) so nothing is swapped back */
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        /* step j to the next bit-reversed value: clear the leading 1-bits from the
         * top, then set the first 0-bit (like a binary counter) */
        size_t m = n >> 1;
        while (m >= 1 && (j & m)) {
            j &= ~m;
            m >>= 1;
        }
        j |= m;
    }
}

/* Entry point: n-point FFT of re[] + j*im[], result written back in place. */
void fft_1d_inplace(double *re, double *im, size_t n, int inverse)
{
    /* Step 1: reorder the input into bit-reversed order. */
    bit_reverse_permute(re, im, n);

    /* Iterative butterfly passes: len doubles each round (2, 4, 8, ... n).
     * cur_wr/cur_wi track the twiddle factor W^k incrementally, avoiding a
     * fresh cos()/sin() call per butterfly -- only one per stage. */
    for (size_t len = 2; len <= n; len <<= 1) {
        /* Step 2: stage with block length 'len'. theta/wr/wi = twiddle step
         * (negative angle = forward FFT, positive = inverse). */
        double theta = (inverse ? 2.0 : -2.0) * M_PI / (double)len;
        double wr = cos(theta), wi = sin(theta);

        /* each block of 'len' points is transformed independently */
        for (size_t start = 0; start < n; start += len) {
            double cur_wr = 1.0, cur_wi = 0.0;      /* twiddle for k = 0 is 1 + 0j */

            /* one butterfly per k: pairs point a with partner b = a + len/2 */
            for (size_t k = 0; k < len / 2; k++) {
                size_t a = start + k;               /* upper element of the pair */
                size_t b = a + len / 2;             /* its partner, len/2 further on */

                /* t = twiddle * x[b]   (complex multiply) */
                double tr = re[b] * cur_wr - im[b] * cur_wi;
                double ti = re[b] * cur_wi + im[b] * cur_wr;

                /* butterfly output: x[b] = x[a] - t,  x[a] = x[a] + t */
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;

                /* advance the twiddle factor to the next power */
                double next_wr = cur_wr * wr - cur_wi * wi;
                double next_wi = cur_wr * wi + cur_wi * wr;
                cur_wr = next_wr;
                cur_wi = next_wi;
            }
        }
    }

    /* inverse FFT only: scale by 1/n (not used by this project) */
    if (inverse) {
        for (size_t i = 0; i < n; i++) {
            re[i] /= (double)n;
            im[i] /= (double)n;
        }
    }
}

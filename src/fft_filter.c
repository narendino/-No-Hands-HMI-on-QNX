/* ==========================================================================
 * fft_filter.c -- see fft_filter.h. Uses fft_1d_inplace() (fft_kernel.c)
 * as a sliding-window low-pass filter, one 1D FFT per pixel per frame.
 * =========================================================================*/
#include <string.h>

#include "fft_filter.h"
#include "fft_kernel.h"

void fft_filter_init(fft_filter_t *f, unsigned cutoff_bin)
{
    memset(f, 0, sizeof(*f));
    f->cutoff_bin = cutoff_bin;
}

int fft_filter_push(fft_filter_t *f, const float raw[AMG8833_PIXELS],
                     float out[AMG8833_PIXELS])
{
    for (unsigned px = 0; px < AMG8833_PIXELS; px++)
        f->buf[px][f->head] = raw[px];
    f->head = (f->head + 1) % FFT_FILTER_WIN;
    if (f->count < FFT_FILTER_WIN) f->count++;
    if (f->count < FFT_FILTER_WIN) return 0;

    double re[FFT_FILTER_WIN], im[FFT_FILTER_WIN];
    for (unsigned px = 0; px < AMG8833_PIXELS; px++) {
        /* unroll the circular buffer into oldest-first order */
        for (unsigned t = 0; t < FFT_FILTER_WIN; t++) {
            unsigned idx = (f->head + t) % FFT_FILTER_WIN;
            re[t] = (double)f->buf[px][idx];
            im[t] = 0.0;
        }

        fft_1d_inplace(re, im, FFT_FILTER_WIN, 0);

        /* zero every bin above the cutoff, and its mirror (bins k and
         * N-k carry the same real-signal frequency) -- a simple low-pass */
        for (unsigned k = f->cutoff_bin + 1; k < FFT_FILTER_WIN - f->cutoff_bin; k++) {
            re[k] = 0.0;
            im[k] = 0.0;
        }

        fft_1d_inplace(re, im, FFT_FILTER_WIN, 1);

        /* most recent sample is the last one in oldest-first order */
        out[px] = (float)re[FFT_FILTER_WIN - 1];
    }
    return 1;
}

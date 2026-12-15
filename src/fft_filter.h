/* ==========================================================================
 * fft_filter.h -- optional frequency-domain low-pass filter for the gesture
 * pipeline, built directly on the project's original fft_1d_inplace()
 * kernel (fft_kernel.c/.h), as an alternative to gesture_main.c's 3-tap
 * causal moving-average filter.
 *
 * For each of the 64 pixels, keeps a rolling window of the last
 * FFT_FILTER_WIN background-subtracted raw samples, FFTs that window every
 * frame, zeroes out the high-frequency bins above a cutoff, inverse-FFTs,
 * and reports the most recent reconstructed sample as the filtered value.
 * This is a real (if small) use of the project's FFT kernel inside the
 * live sensing path, instead of only in the offline fft_server demo.
 * =========================================================================*/
#ifndef FFT_FILTER_H
#define FFT_FILTER_H

#include "amg8833.h"

#define FFT_FILTER_WIN   16u   /* power of two, required by fft_1d_inplace */

typedef struct {
    float    buf[AMG8833_PIXELS][FFT_FILTER_WIN];
    unsigned head;             /* next write slot, circular */
    unsigned count;            /* 0..FFT_FILTER_WIN samples seen so far */
    unsigned cutoff_bin;       /* bins (and their mirror) above this index
                                   are zeroed -- smaller = more aggressive
                                   low-pass, filtering out faster/noisier
                                   fluctuations such as sensor jitter or
                                   vehicle vibration */
} fft_filter_t;

void fft_filter_init(fft_filter_t *f, unsigned cutoff_bin);

/* Pushes one background-subtracted raw frame. Returns 1 and fills `out`
 * with the FFT-low-pass-filtered frame once FFT_FILTER_WIN samples of
 * history exist per pixel; returns 0 (out untouched) before that, so the
 * caller can fall back to the raw/3-tap value for the first few frames. */
int fft_filter_push(fft_filter_t *f, const float raw[AMG8833_PIXELS],
                     float out[AMG8833_PIXELS]);

#endif /* FFT_FILTER_H */

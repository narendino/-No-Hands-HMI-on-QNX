/* ============================================================================
 * ml_infer.c -- plain-C forward pass of the gesture MLP. See ml_infer.h.
 *
 * Architecture (from ml_weights.h): ML_IN_DIM -> ML_H1 -> ML_H2 -> ML_N_CLASSES,
 * ReLU after the first two linear layers, raw logits out (softmax applied
 * here too, for the caller's hysteresis logic).
 *
 * No malloc, no libm beyond expf: fixed-size stack buffers sized from the
 * compile-time constants in ml_weights.h.
 * ==========================================================================*/

#include <math.h>
#include <stddef.h>

#include "ml_infer.h"

static void linear_relu(const float *in, int in_dim,
                        const float *W /* [out_dim][in_dim] */,
                        const float *b, int out_dim, float *out, int relu)
{
    for (int o = 0; o < out_dim; o++) {
        float acc = b[o];
        const float *w_row = W + (size_t)o * (size_t)in_dim;
        for (int i = 0; i < in_dim; i++)
            acc += w_row[i] * in[i];
        out[o] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

void ml_infer(const float ml_in[ML_IN_DIM], ml_result_t *out)
{
    float normed[ML_IN_DIM];
    for (int i = 0; i < ML_IN_DIM; i++)
        normed[i] = (ml_in[i] - ML_MU[i]) / ML_SD[i];

    float h1[ML_H1];
    linear_relu(normed, ML_IN_DIM, &ML_W1[0][0], ML_B1, ML_H1, h1, 1);

    float h2[ML_H2];
    linear_relu(h1, ML_H1, &ML_W2[0][0], ML_B2, ML_H2, h2, 1);

    linear_relu(h2, ML_H2, &ML_W3[0][0], ML_B3, ML_N_CLASSES, out->logits, 0);

    float mx = out->logits[0];
    for (int c = 1; c < ML_N_CLASSES; c++)
        if (out->logits[c] > mx) mx = out->logits[c];

    float sum = 0.0f;
    for (int c = 0; c < ML_N_CLASSES; c++) {
        out->probs[c] = expf(out->logits[c] - mx);
        sum += out->probs[c];
    }
    int arg = 0;
    for (int c = 0; c < ML_N_CLASSES; c++) {
        out->probs[c] /= sum;
        if (out->probs[c] > out->probs[arg]) arg = c;
    }
    out->argmax = arg;
}

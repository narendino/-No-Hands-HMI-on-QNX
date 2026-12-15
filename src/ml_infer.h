#ifndef ML_INFER_H
#define ML_INFER_H

/* ============================================================================
 * ml_infer.h -- plain-C forward pass of the gesture MLP exported by
 *               gesture_kit/tools/export_model.py (see ml_weights.h).
 *
 * Input: a 16-frame x 8x8 window, already background-subtracted (median of
 * the first 8 frames) and 3-tap temporally filtered -- the same "P1" pipeline
 * used in training (gesture_kit/tools/preprocess.py, train.py). Flattened
 * frame-major: ml_in[t*64 + row*8 + col], t = 0..15.
 *
 * No malloc: all buffers are fixed-size, sized from ml_weights.h.
 * ==========================================================================*/

#include "ml_weights.h"

typedef struct {
    float logits[ML_N_CLASSES];
    float probs[ML_N_CLASSES];
    int   argmax;
} ml_result_t;

/* ml_in must have ML_IN_DIM (16*64) elements. */
void ml_infer(const float ml_in[ML_IN_DIM], ml_result_t *out);

#endif /* ML_INFER_H */

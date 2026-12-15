/* Host-only parity check: C ml_infer() vs the PyTorch logits recorded in
 * ml_testvec.h. Not part of the QNX build (not listed in the Makefile).
 * Build: gcc -O2 -o ml_parity_test ml_infer.c ml_parity_test.c -lm
 */
#include <math.h>
#include <stdio.h>

#include "ml_infer.h"
#include "ml_testvec.h"

int main(void)
{
    float max_abs_err = 0.0f;
    int fails = 0;
    for (int i = 0; i < ML_N_TESTVEC; i++) {
        ml_result_t r;
        ml_infer(ML_TESTVEC_X[i], &r);
        printf("[%d] label=%-12s pred=%-12s  logits:", i, ML_TESTVEC_LABELS[i],
               ML_CLASS_NAMES[r.argmax]);
        for (int c = 0; c < ML_N_CLASSES; c++) {
            float err = fabsf(r.logits[c] - ML_TESTVEC_LOGITS[i][c]);
            if (err > max_abs_err) max_abs_err = err;
            if (err > 1e-4f) fails++;
            printf(" %+.5f(exp %+.5f,err %.2e)", r.logits[c], ML_TESTVEC_LOGITS[i][c], err);
        }
        printf("\n");
    }
    printf("max abs logit error: %.6e   (%d/%d elements over 1e-4)\n",
           max_abs_err, fails, ML_N_TESTVEC * ML_N_CLASSES);
    return fails ? 1 : 0;
}

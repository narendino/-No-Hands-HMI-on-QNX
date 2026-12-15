#ifndef RECORD_FORMAT_H
#define RECORD_FORMAT_H

/* ============================================================================
 * record_format.h -- on-disk format written by amg_record, read by
 *                    tools/amgio.py.  Little-endian (aarch64le and x86_64).
 *
 *   file   = rec_header_t (64 bytes)  +  N x rec_frame_t (272 bytes each)
 *   frames = (file size - 64) / 272          (no footer: Ctrl-C safe)
 * ==========================================================================*/

#include <stdint.h>

#define REC_MAGIC        "AMGR"
#define REC_VERSION      1u
#define REC_PIXELS       64u
#define REC_LABEL_LEN    40u

/* rec_frame_t.flags */
#define REC_FLAG_CUE     0x1u   /* the "GO" cue was shown at this frame        */
#define REC_FLAG_DUP     0x2u   /* all 64 pixels identical to the previous
                                   frame: the sensor had not produced a new
                                   frame yet when it was read                  */

typedef struct __attribute__((packed)) {
    char     magic[4];          /* "AMGR"                                      */
    uint32_t version;           /* REC_VERSION                                 */
    uint32_t period_ms;         /* nominal sampling period                     */
    uint32_t record_bytes;      /* sizeof(rec_frame_t), for forward checks     */
    uint32_t cue_period_ms;     /* 0 = recorded without cues                   */
    uint32_t n_pixels;          /* REC_PIXELS                                  */
    char     label[REC_LABEL_LEN];  /* NUL padded, e.g. "swipe_left"           */
} rec_header_t;

typedef struct __attribute__((packed)) {
    uint64_t t_ns;              /* CLOCK_MONOTONIC when the frame was read     */
    float    thermistor_c;      /* on-chip ambient, NaN if the read failed     */
    uint32_t flags;             /* REC_FLAG_*                                  */
    float    px[REC_PIXELS];    /* deg C, row-major, row 0 first               */
} rec_frame_t;

_Static_assert(sizeof(rec_header_t) == 64,  "rec_header_t must be 64 bytes");
_Static_assert(sizeof(rec_frame_t)  == 272, "rec_frame_t must be 272 bytes");

#endif /* RECORD_FORMAT_H */

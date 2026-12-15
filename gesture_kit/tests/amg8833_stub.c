/* Host-only stand-in for amg8833.c (which needs the QNX I2C headers), so
 * amg_record can be built and tested on a normal machine with
 * --source synthetic. Never linked on the target. */
#include <errno.h>
#include "amg8833.h"

int  amg8833_open(amg8833_t *d, const char *p, uint32_t a) { (void)d; (void)p; (void)a; errno = ENODEV; return -1; }
int  amg8833_read_frame(amg8833_t *d, float t[AMG8833_PIXELS]) { (void)d; (void)t; errno = ENODEV; return -1; }
int  amg8833_read_thermistor(amg8833_t *d, float *t)       { (void)d; (void)t; errno = ENODEV; return -1; }
void amg8833_close(amg8833_t *d)                           { (void)d; }
float amg8833_decode_pixel(uint8_t lo, uint8_t hi)         { (void)lo; (void)hi; return 0.0f; }
float amg8833_decode_thermistor(uint8_t lo, uint8_t hi)    { (void)lo; (void)hi; return 0.0f; }

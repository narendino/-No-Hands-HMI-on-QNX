#ifndef AMG8833_H
#define AMG8833_H

/* ============================================================================
 * amg8833.h -- minimal driver for the Panasonic AMG8833 8x8 thermal sensor,
 *              talking to it through the QNX I2C resource manager
 *              (/dev/i2cN, created by i2c-bcm2711 on the Raspberry Pi 4).
 *
 * Only what the project needs: open, read one frame, read the on-chip
 * thermistor, close.
 * ==========================================================================*/

#include <stdint.h>

#define AMG8833_PIXELS        64u
#define AMG8833_I2C_ADDR      0x69u   /* AD_SELECT pin low = 0x68, high = 0x69.
                                         Adafruit boards default to 0x69.     */

typedef struct amg8833 {
    int      fd;      /* open() of /dev/i2cN                                  */
    uint32_t addr;    /* 7-bit slave address                                  */
} amg8833_t;

/* Opens the bus, wakes the sensor, resets it and selects 10 frames/s.
 * Returns 0 on success, -1 on failure with errno set (and a message printed
 * to stderr saying which step failed). */
int amg8833_open(amg8833_t *dev, const char *i2c_path, uint32_t addr);

/* Reads all 64 pixels, in degrees Celsius, row-major (row 0 first).
 * Returns 0 or -1 (errno set). */
int amg8833_read_frame(amg8833_t *dev, float temps_c[AMG8833_PIXELS]);

/* Reads the on-chip thermistor (ambient temperature) in degrees Celsius. */
int amg8833_read_thermistor(amg8833_t *dev, float *temp_c);

void amg8833_close(amg8833_t *dev);

/* Register-value decoders, exposed so they can be unit tested on a host. */
float amg8833_decode_pixel(uint8_t lo, uint8_t hi);        /* 12-bit two's complement, 0.25 C/LSB   */
float amg8833_decode_thermistor(uint8_t lo, uint8_t hi);   /* 12-bit sign + magnitude, 0.0625 C/LSB */

#endif /* AMG8833_H */

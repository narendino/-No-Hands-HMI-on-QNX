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
 * File: amg8833.h
 * What it does:
 *   Interface of the AMG8833 driver: open, read one frame, read thermistor,
 *   close. Used only by fft_thermal.
 * =========================================================================*/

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

/* Same as amg8833_read_frame(), and also returns the 128 raw bytes read from
 * the pixel registers (low byte, then high byte, for each of the 64 pixels),
 * so a trace can show what the sensor actually sent. */
#define AMG8833_RAW_BYTES   (AMG8833_PIXELS * 2u)
int amg8833_read_frame_raw(amg8833_t *dev, uint8_t raw[AMG8833_RAW_BYTES],
                           float temps_c[AMG8833_PIXELS]);

/* The signed 12-bit pixel code (two's complement) before the 0.25 C scaling. */
int amg8833_raw_code(uint8_t lo, uint8_t hi);

/* Reads the on-chip thermistor (ambient temperature) in degrees Celsius. */
int amg8833_read_thermistor(amg8833_t *dev, float *temp_c);

void amg8833_close(amg8833_t *dev);

/* Register-value decoders, exposed so they can be unit tested on a host. */
float amg8833_decode_pixel(uint8_t lo, uint8_t hi);        /* 12-bit two's complement, 0.25 C/LSB   */
float amg8833_decode_thermistor(uint8_t lo, uint8_t hi);   /* 12-bit sign + magnitude, 0.0625 C/LSB */

#endif /* AMG8833_H */

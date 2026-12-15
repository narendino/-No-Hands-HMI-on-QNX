/* ============================================================================
 * amg8833.c -- see amg8833.h
 *
 * I2C access uses devctl() with the commands from <hw/i2c.h>:
 *   DCMD_I2C_SEND      write bytes to the slave
 *   DCMD_I2C_SENDRECV  write bytes, repeated start, then read bytes
 * For both, the argument buffer is a command header immediately followed by
 * the data: for SENDRECV the send bytes come first, and the buffer must be
 * large enough to also hold the received bytes (they overwrite it).
 * ==========================================================================*/

#include "amg8833.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <devctl.h>
#include <hw/i2c.h>

/* ---- AMG8833 registers (datasheet / Adafruit AMG88xx driver) ------------*/
#define REG_PCTL         0x00u   /* power control: 0x00 = normal mode        */
#define REG_RST          0x01u   /* reset: 0x3F = initial reset (clears the
                                    frame buffer and flags)                  */
#define REG_FPSC         0x02u   /* frame rate: 0 = 10 fps, 1 = 1 fps        */
#define REG_INTC         0x03u   /* interrupt control: 0 = interrupt pin off */
#define REG_TTHL         0x0Eu   /* thermistor low byte, high byte at 0x0F   */
#define REG_PIXEL_BASE   0x80u   /* 64 pixels x 2 bytes, low byte first      */

#define PCTL_NORMAL      0x00u
#define RST_INITIAL      0x3Fu
#define FPSC_10FPS       0x00u
#define INTC_DISABLED    0x00u

/* One burst read of the whole 128-byte pixel block is allowed by the chip
 * (the register address auto-increments), but the Adafruit reference driver
 * reads it in 32-byte pieces, so this does the same to stay on the
 * well-trodden path. */
#define READ_CHUNK_BYTES 32u

/* ---- devctl message layouts --------------------------------------------*/
typedef struct {
    i2c_send_t hdr;
    uint8_t    data[2];            /* register, value */
} write_msg_t;

typedef struct {
    i2c_sendrecv_t hdr;
    uint8_t        data[READ_CHUNK_BYTES];   /* send: data[0]; recv: data[0..n-1] */
} read_msg_t;

/* ---------------------------------------------------------------------- */
static void sleep_ms(long ms)
{
    struct timespec req = { .tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000L };
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
        /* retry with the remaining time */
    }
}

static int write_register(amg8833_t *dev, uint8_t reg, uint8_t value)
{
    write_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    msg.hdr.slave.addr = dev->addr;
    msg.hdr.slave.fmt  = I2C_ADDRFMT_7BIT;
    msg.hdr.len        = sizeof(msg.data);
    msg.hdr.stop       = 1;                   /* STOP condition at the end */
    msg.data[0]        = reg;
    msg.data[1]        = value;

    int rc = devctl(dev->fd, DCMD_I2C_SEND, &msg, sizeof(msg), NULL);
    if (rc != EOK) {                          /* devctl returns the errno itself */
        errno = rc;
        return -1;
    }
    return 0;
}

/* Reads len (<= READ_CHUNK_BYTES) bytes starting at register reg. */
static int read_registers(amg8833_t *dev, uint8_t reg, uint8_t *out, size_t len)
{
    if (len == 0 || len > READ_CHUNK_BYTES) {
        errno = EINVAL;
        return -1;
    }

    read_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    msg.hdr.slave.addr = dev->addr;
    msg.hdr.slave.fmt  = I2C_ADDRFMT_7BIT;
    msg.hdr.send_len   = 1;                   /* the register address      */
    msg.hdr.recv_len   = (uint32_t)len;
    msg.hdr.stop       = 1;
    msg.data[0]        = reg;

    int rc = devctl(dev->fd, DCMD_I2C_SENDRECV, &msg, sizeof(msg.hdr) + len, NULL);
    if (rc != EOK) {
        errno = rc;
        return -1;
    }
    memcpy(out, msg.data, len);
    return 0;
}

/* ---------------------------------------------------------------------- */
float amg8833_decode_pixel(uint8_t lo, uint8_t hi)
{
    int raw = ((hi & 0x0F) << 8) | lo;        /* 12 bits */
    if (raw & 0x800)
        raw -= 0x1000;                        /* two's complement */
    return (float)raw * 0.25f;
}

float amg8833_decode_thermistor(uint8_t lo, uint8_t hi)
{
    int raw = ((hi & 0x0F) << 8) | lo;        /* 12 bits: sign bit + 11 magnitude */
    if (raw & 0x800)
        return -(float)(raw & 0x7FF) * 0.0625f;
    return (float)raw * 0.0625f;
}

/* ---------------------------------------------------------------------- */
int amg8833_open(amg8833_t *dev, const char *i2c_path, uint32_t addr)
{
    dev->addr = addr;
    dev->fd   = open(i2c_path, O_RDWR);
    if (dev->fd == -1) {
        fprintf(stderr, "[amg8833] open(%s) failed: %s\n", i2c_path, strerror(errno));
        return -1;
    }

    /* Wake, reset, configure. The delays follow the Adafruit driver; the
     * chip needs a moment after leaving sleep and after reset. */
    if (write_register(dev, REG_PCTL, PCTL_NORMAL) == -1) {
        fprintf(stderr, "[amg8833] wake-up write failed: %s (sensor not answering at 0x%02X?)\n",
                strerror(errno), (unsigned)addr);
        goto fail;
    }
    sleep_ms(50);

    if (write_register(dev, REG_RST, RST_INITIAL) == -1) {
        fprintf(stderr, "[amg8833] reset write failed: %s\n", strerror(errno));
        goto fail;
    }
    sleep_ms(10);

    if (write_register(dev, REG_INTC, INTC_DISABLED) == -1) {
        fprintf(stderr, "[amg8833] interrupt-control write failed: %s\n", strerror(errno));
        goto fail;
    }
    if (write_register(dev, REG_FPSC, FPSC_10FPS) == -1) {
        fprintf(stderr, "[amg8833] frame-rate write failed: %s\n", strerror(errno));
        goto fail;
    }

    sleep_ms(100);    /* let the first frame be produced */
    return 0;

fail:
    {
        int saved = errno;
        close(dev->fd);
        dev->fd = -1;
        errno = saved;
    }
    return -1;
}

/* ---------------------------------------------------------------------- */
int amg8833_read_frame(amg8833_t *dev, float temps_c[AMG8833_PIXELS])
{
    uint8_t raw[AMG8833_PIXELS * 2];

    for (size_t off = 0; off < sizeof(raw); off += READ_CHUNK_BYTES) {
        if (read_registers(dev, (uint8_t)(REG_PIXEL_BASE + off), &raw[off],
                           READ_CHUNK_BYTES) == -1)
            return -1;
    }
    for (unsigned i = 0; i < AMG8833_PIXELS; i++)
        temps_c[i] = amg8833_decode_pixel(raw[2 * i], raw[2 * i + 1]);
    return 0;
}

int amg8833_read_thermistor(amg8833_t *dev, float *temp_c)
{
    uint8_t raw[2];
    if (read_registers(dev, REG_TTHL, raw, sizeof(raw)) == -1)
        return -1;
    *temp_c = amg8833_decode_thermistor(raw[0], raw[1]);
    return 0;
}

void amg8833_close(amg8833_t *dev)
{
    if (dev->fd != -1) {
        close(dev->fd);
        dev->fd = -1;
    }
}

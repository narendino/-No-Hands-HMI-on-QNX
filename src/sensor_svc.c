/* ==========================================================================
 * sensor_svc.c -- owns /dev/i2c1 exclusively and serves AMG8833 frames to
 * any number of clients (gesture_engine, in this project) over a native
 * QNX channel, the same name_attach/MsgReceive/MsgReply pattern server.c
 * uses for the FFT server. A background thread samples the sensor at a
 * fixed period into a mutex-protected latest-frame slot; the main thread
 * does nothing but MsgReceive/MsgReply, so a slow or stuck client can
 * never block the sampler.
 *
 * usage: sensor_svc [--i2c /dev/i2c1] [--addr 0x69] [--period-ms 100]
 * ==========================================================================*/
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <sys/dispatch.h>
#include <sys/neutrino.h>

#include "amg8833.h"
#include "sensor_ipc.h"

static int64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static sensor_reply_t  g_latest;   /* seq==0 until the first frame lands */
static volatile int     g_stop = 0;

typedef struct {
    amg8833_t *dev;
    long       period_ms;
} sampler_args_t;

static void *sampler_thread(void *arg)
{
    sampler_args_t *a = (sampler_args_t *)arg;
    while (!g_stop) {
        float px[AMG8833_PIXELS];
        if (amg8833_read_frame(a->dev, px) == -1) {
            fprintf(stderr, "[sensor_svc] read failed: %s\n", strerror(errno));
            break;
        }
        pthread_mutex_lock(&g_lock);
        g_latest.seq++;
        g_latest.t_ns = (uint64_t)mono_ns();
        memcpy(g_latest.px, px, sizeof(px));
        pthread_mutex_unlock(&g_lock);
        usleep((useconds_t)(a->period_ms * 1000));
    }
    return NULL;
}

int main(int argc, char **argv)
{
    const char *i2c_path = "/dev/i2c1";
    uint32_t addr = AMG8833_I2C_ADDR;
    long period_ms = 100;

    for (int i = 1; i + 1 < argc; i += 2) {
        if      (strcmp(argv[i], "--i2c") == 0)       i2c_path = argv[i + 1];
        else if (strcmp(argv[i], "--addr") == 0)       addr = (uint32_t)strtoul(argv[i + 1], NULL, 0);
        else if (strcmp(argv[i], "--period-ms") == 0)  period_ms = atol(argv[i + 1]);
    }

    amg8833_t sensor = { .fd = -1 };
    if (amg8833_open(&sensor, i2c_path, addr) == -1) {
        fprintf(stderr, "[sensor_svc] amg8833_open failed\n");
        return EXIT_FAILURE;
    }

    name_attach_t *attach = name_attach(NULL, SENSOR_SERVICE_NAME, 0);
    if (attach == NULL) {
        fprintf(stderr, "[sensor_svc] name_attach(\"%s\") failed: %s\n",
                SENSOR_SERVICE_NAME, strerror(errno));
        amg8833_close(&sensor);
        return EXIT_FAILURE;
    }

    sampler_args_t sargs = { .dev = &sensor, .period_ms = period_ms };
    pthread_t tid;
    if (pthread_create(&tid, NULL, sampler_thread, &sargs) != 0) {
        fprintf(stderr, "[sensor_svc] pthread_create failed\n");
        return EXIT_FAILURE;
    }

    printf("[sensor_svc] serving \"%s\" from %s@0x%02x, period=%ldms\n",
           SENSOR_SERVICE_NAME, i2c_path, addr, period_ms);

    for (;;) {
        sensor_req_t req;
        int rcvid = MsgReceive(attach->chid, &req, sizeof(req), NULL);
        if (rcvid == -1) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[sensor_svc] MsgReceive failed: %s\n", strerror(errno));
            break;
        }
        if (rcvid == 0) continue;   /* pulse, not a client request -- ignore */

        /* Short long-poll: wait up to ~250ms for a frame newer than the
         * one the client already has, instead of replying immediately
         * with something it has already processed. */
        sensor_reply_t snap;
        for (int tries = 0; tries < 50; tries++) {
            pthread_mutex_lock(&g_lock);
            snap = g_latest;
            pthread_mutex_unlock(&g_lock);
            if (snap.seq != req.last_seq || req.last_seq == 0) break;
            usleep(5000);
        }
        if (MsgReply(rcvid, EOK, &snap, sizeof(snap)) == -1)
            fprintf(stderr, "[sensor_svc] MsgReply failed: %s\n", strerror(errno));
    }

    g_stop = 1;
    pthread_join(tid, NULL);
    name_detach(attach, 0);
    amg8833_close(&sensor);
    return EXIT_SUCCESS;
}

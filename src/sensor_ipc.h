/* ==========================================================================
 * sensor_ipc.h -- wire format shared by sensor_svc and gesture_engine.
 *
 * A second, smaller example of this project's native QNX message-passing
 * architecture (the same name_attach/MsgReceive/MsgReply pattern as
 * server.c/client.c), applied to the gesture pipeline: instead of one
 * process owning both the sensor and the classifier, sensor_svc owns
 * /dev/i2c1 exclusively and gesture_engine gets frames over a channel,
 * with no direct hardware access of its own. Either can crash/restart
 * independently.
 * =========================================================================*/
#ifndef SENSOR_IPC_H
#define SENSOR_IPC_H

#include <stdint.h>
#include "amg8833.h"

#define SENSOR_SERVICE_NAME  "gesture_sensor"

/* Client -> server: "send me the frame after sequence number last_seq"
 * (0 means "send whatever you have now"). The server long-polls briefly
 * for a newer frame instead of replying immediately with a stale one, so
 * the client doesn't have to busy-poll at a tighter period than the
 * sensor itself samples at. */
typedef struct {
    uint32_t last_seq;
} sensor_req_t;

/* Server -> client: one frame. seq==0 means "no frame yet" (background
 * collection not finished, or sensor open failed). */
typedef struct {
    uint32_t seq;
    uint64_t t_ns;
    float    px[AMG8833_PIXELS];
} sensor_reply_t;

#endif /* SENSOR_IPC_H */

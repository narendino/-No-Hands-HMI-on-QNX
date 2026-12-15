# ==========================================================================
# PARALLEL MATRIX TRANSFORMATION AND FFT ACCELERATION SERVER ON QNX NEUTRINO
# with a Real-Time AMG8833 Thermal Sensor Application
# A Report submitted for the course
# 26ELC331 Real Time Operating System using QNX
#
# Brief note:
#   A QNX Neutrino client/server system built on native message passing.
#   fft_server computes 2D FFTs of 128x128 grids with a pool of 4 worker
#   threads. fft_thermal reads an AMG8833 8x8 thermal sensor on a Raspberry
#   Pi 4, sends each frame to the server, fetches the spectrum and shows it
#   on the console and in a PC browser (viewer.py).
#
# Team members:
#   Agharavendan R  -  CB.EN.U4ELC23002
#   Narendharan K   -  CB.EN.U4ELC23022
#   Pradheep N      -  CB.EN.U4ELC23032
#
# Date of evaluation: ____ / ____ / ________
# --------------------------------------------------------------------------
# File: Makefile
# What it does:
#   Builds three executables with qcc: fft_server, fft_client (test client) and
#   fft_thermal (sensor application). PLATFORM selects aarch64le (Raspberry Pi 4)
#   or x86_64 (VM).
#   The traced build also compiles trace.c into all three.
# ==========================================================================

# name of the Momentics project / output
ARTIFACT = Project_parallel_fft

#Build architecture: aarch64le = Raspberry Pi 4, x86_64 = VM
#Plain '=' on purpose: Momentics sets PLATFORM in its environment and '?=' would lose to it.
#No trailing spaces or comment on the next line (make keeps them in the value).
PLATFORM = aarch64le

#Build profile, possible values: release, debug, profile, coverage
BUILD_PROFILE ?= debug

CONFIG_NAME ?= $(PLATFORM)-$(BUILD_PROFILE)
OUTPUT_DIR = build/$(CONFIG_NAME)

#Compiler definitions
# QNX compiler driver; -V selects the target architecture
CC = qcc -Vgcc_nto$(PLATFORM)
CXX = q++ -Vgcc_nto$(PLATFORM)_cxx
LD = $(CC)

#User defined include/preprocessor flags and libraries
#INCLUDES += -I/path/to/my/lib/include
# libraries: maths (FFT, log10) and sockets (TCP to the viewer)
LIBS += -lm -lsocket

#Compiler flags for build profiles
CCFLAGS_release += -O2
CCFLAGS_debug += -g -O0 -fno-builtin
CCFLAGS_coverage += -g -O0 -ftest-coverage -fprofile-arcs
LDFLAGS_coverage += -ftest-coverage -fprofile-arcs
CCFLAGS_profile += -g -O0 -finstrument-functions
LIBS_profile += -lprofilingS

#Generic compiler flags (which include build type flags)
CCFLAGS_all += -Wall -fmessage-length=0
CCFLAGS_all += $(CCFLAGS_$(BUILD_PROFILE))
LDFLAGS_all += $(LDFLAGS_$(BUILD_PROFILE))
LIBS_all += $(LIBS_$(BUILD_PROFILE))
# also write .d dependency files so a header change triggers a rebuild
DEPS = -Wp,-MMD,$(@:%.o=%.d),-MT,$@

# Source files of each executable
SERVER_SRCS = src/server.c src/fft_kernel.c src/trace.c
CLIENT_SRCS = src/client.c src/trace.c
THERMAL_SRCS = src/thermal_client.c src/thermal.c src/amg8833.c src/trace.c
RECORD_SRCS = src/record_main.c src/thermal.c src/amg8833.c
GESTURE_SRCS = src/gesture_main.c src/thermal.c src/amg8833.c src/ml_infer.c src/fft_filter.c src/fft_kernel.c
SENSOR_SVC_SRCS = src/sensor_svc.c src/amg8833.c
GESTURE_ENGINE_SRCS = src/gesture_engine.c src/fft_filter.c src/fft_kernel.c

# each .c becomes an object file under build/<arch>-<profile>/
SERVER_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(SERVER_SRCS))))
CLIENT_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(CLIENT_SRCS))))
THERMAL_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(THERMAL_SRCS))))
RECORD_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(RECORD_SRCS))))
GESTURE_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(GESTURE_SRCS))))
SENSOR_SVC_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(SENSOR_SVC_SRCS))))
GESTURE_ENGINE_OBJS = $(addprefix $(OUTPUT_DIR)/,$(addsuffix .o, $(basename $(GESTURE_ENGINE_SRCS))))

# the three output executables
SERVER_TARGET = $(OUTPUT_DIR)/fft_server
CLIENT_TARGET = $(OUTPUT_DIR)/fft_client
THERMAL_TARGET = $(OUTPUT_DIR)/fft_thermal
RECORD_TARGET = $(OUTPUT_DIR)/amg_record
GESTURE_TARGET = $(OUTPUT_DIR)/gesture_live
SENSOR_SVC_TARGET = $(OUTPUT_DIR)/sensor_svc
GESTURE_ENGINE_TARGET = $(OUTPUT_DIR)/gesture_engine

#Compiling rule (shared -- doesn't matter which binary an object ends up in)
# One compile rule shared by all objects
COMPILE_CMD = $(CC) -c $(DEPS) -o $@ $(INCLUDES) $(CCFLAGS_all) $(CCFLAGS)
$(OUTPUT_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(COMPILE_CMD) $(word 1,$^)

#Linking rules -- one per binary
# One link rule per executable
$(SERVER_TARGET): $(SERVER_OBJS)
	$(LD) -o $(SERVER_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(SERVER_OBJS) $(LIBS_all) $(LIBS)

$(CLIENT_TARGET): $(CLIENT_OBJS)
	$(LD) -o $(CLIENT_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(CLIENT_OBJS) $(LIBS_all) $(LIBS)

$(THERMAL_TARGET): $(THERMAL_OBJS)
	$(LD) -o $(THERMAL_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(THERMAL_OBJS) $(LIBS_all) $(LIBS)

$(RECORD_TARGET): $(RECORD_OBJS)
	$(LD) -o $(RECORD_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(RECORD_OBJS) $(LIBS_all) $(LIBS)

$(GESTURE_TARGET): $(GESTURE_OBJS)
	$(LD) -o $(GESTURE_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(GESTURE_OBJS) $(LIBS_all) $(LIBS)

$(SENSOR_SVC_TARGET): $(SENSOR_SVC_OBJS)
	$(LD) -o $(SENSOR_SVC_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(SENSOR_SVC_OBJS) $(LIBS_all) $(LIBS)

$(GESTURE_ENGINE_TARGET): $(GESTURE_ENGINE_OBJS)
	$(LD) -o $(GESTURE_ENGINE_TARGET) $(LDFLAGS_all) $(LDFLAGS) $(GESTURE_ENGINE_OBJS) $(LIBS_all) $(LIBS)

# default target: build all executables
all: $(SERVER_TARGET) $(CLIENT_TARGET) $(THERMAL_TARGET) $(RECORD_TARGET) $(GESTURE_TARGET) $(SENSOR_SVC_TARGET) $(GESTURE_ENGINE_TARGET)

# delete the whole build folder
clean:
	rm -fr $(OUTPUT_DIR)

# clean, then build everything again
rebuild: clean all

# pull in the generated dependency files
-include $(SERVER_OBJS:%.o=%.d) $(CLIENT_OBJS:%.o=%.d) $(THERMAL_OBJS:%.o=%.d) $(RECORD_OBJS:%.o=%.d) $(GESTURE_OBJS:%.o=%.d) $(SENSOR_SVC_OBJS:%.o=%.d) $(GESTURE_ENGINE_OBJS:%.o=%.d)

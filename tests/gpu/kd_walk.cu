// test_optix.cpp's kd walk in an OptiX raygen (kd_walk.h), one query a launch index.
#include "kd_walk.h"

#include <optix_device.h>

extern "C" __constant__ Walks params;

extern "C" __global__ void __raygen__walk() {
    params(optixGetLaunchIndex().x);
}

// The tree walk of tree_walk.h in an OptiX raygen, one query per launch index (test_optix.cpp).
#include <optix_device.h>

#include "tree_walk.h"

extern "C" __constant__ Walks params;

extern "C" __global__ void __raygen__walk() {
    params(optixGetLaunchIndex().x);
}

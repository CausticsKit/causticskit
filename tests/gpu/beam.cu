// The beam test's programs (test_optix.cpp): a raygen tracing each query's window, and an
// intersection program that gathers, as mr-sanders' beam programs do with any-hit disabled.
#include "programs.h"

#include <optix_device.h>

extern "C" __constant__ BeamParams params;

extern "C" __global__ void __raygen__beam() {
    oc::beam::Query const q = params.queries[optixGetLaunchIndex().x];
    optixTrace(params.handle, make_float3(q.origin.x, q.origin.y, q.origin.z),
               make_float3(q.dir.x, q.dir.y, q.dir.z), q.t_near, q.t_far, 0.0f, 0xFF,
               OPTIX_RAY_FLAG_NONE, 0, 1, 0);
}

extern "C" __global__ void __intersection__beam() {
    uint32_t const i = optixGetPrimitiveIndex(), q = optixGetLaunchIndex().x;
    oc::beam::Hit h;
    if (oc::beam::hit(params.headers[i], params.queries[q], h))
        params.sets[q * params.words + i / 32] |= 1u << i % 32;
}

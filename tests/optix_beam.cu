// Programs of the beam tests (test_optix.cpp). One raygen traces the window of each beam query,
// the other a lookup ray at each point. Each has an intersection program that adds to the sum in
// the payload.
#include <causticskit/optix_programs.h>

#include "optix_params.h"

extern "C" __constant__ BeamParams params;

extern "C" __global__ void __raygen__beam() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::beam::Query const q = params.queries[i];
    uint64_t* const sum = params.sums + 3 * i;
    unsigned p[6];
    for (int c = 0; c < 3; ++c) {
        p[2 * c] = unsigned(sum[c]);
        p[2 * c + 1] = unsigned(sum[c] >> 32);
    }
    optixTrace(params.handle, make_float3(q.origin.x, q.origin.y, q.origin.z),
               make_float3(q.dir.x, q.dir.y, q.dir.z), q.t_near, q.t_far, 0.0f, 0xFF,
               OPTIX_RAY_FLAG_NONE, 0, 1, 0, p[0], p[1], p[2], p[3], p[4], p[5]);
    for (int c = 0; c < 3; ++c)
        sum[c] = uint64_t(p[2 * c]) | uint64_t(p[2 * c + 1]) << 32;
}

extern "C" __global__ void __raygen__beam_point() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::Query const q = params.points[i];
    uint64_t* const sum = params.sums + 3 * i;
    unsigned p[6];
    for (int c = 0; c < 3; ++c) {
        p[2 * c] = unsigned(sum[c]);
        p[2 * c + 1] = unsigned(sum[c] >> 32);
    }
    optixTrace(params.handle, make_float3(q.x.x, q.x.y, q.x.z), make_float3(0.0f, 0.0f, 1.0f), 0.0f,
               FLT_MIN, 0.0f, 0xFF, OPTIX_RAY_FLAG_NONE, 0, 1, 0, p[0], p[1], p[2], p[3], p[4],
               p[5]);
    for (int c = 0; c < 3; ++c)
        sum[c] = uint64_t(p[2 * c]) | uint64_t(p[2 * c + 1]) << 32;
}

extern "C" __global__ void __intersection__beam_point() {
    uint32_t const p = csk::optix::beam_primitive(params.map), q = optixGetLaunchIndex().x;
    csk::beam::PointHit h;
    if (!params.map.hit(p, params.points[q], h))
        return;
    uint32_t const i = params.map.beam(p);
    params.sets[q * params.words + i / 32] |= 1u << i % 32;
    csk::FixedSum<3> s = csk::optix::fixed_sum_payload();
    for (int c = 0; c < 3; ++c)
        s.add(c, params.map[i].flux[c] * h.k);
    csk::optix::set_fixed_sum_payload(s);
}

extern "C" __global__ void __intersection__beam() {
    uint32_t const p = csk::optix::beam_primitive(params.map), q = optixGetLaunchIndex().x;
    csk::beam::Hit h;
    if (!params.map.hit(p, params.queries[q], h))
        return;
    uint32_t const i = params.map.beam(p);
    params.sets[q * params.words + i / 32] |= 1u << i % 32;
    csk::FixedSum<3> s = csk::optix::fixed_sum_payload();
    for (int c = 0; c < 3; ++c)
        s.add(c, params.map[i].flux[c] * h.k);
    csk::optix::set_fixed_sum_payload(s);
}

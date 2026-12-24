// Programs of test_optix_pick.cpp: picks over one map (PickParams, optix_params.h).
#include <causticskit/optix_programs.h>

#include "optix_params.h"

extern "C" __constant__ PickParams params;

extern "C" __global__ void __intersection__hero() {
    csk::optix::photon_intersection(params.map, csk::Kernel::Cone, HeroLuminance{});
}
extern "C" __global__ void __intersection__shaded() {
    csk::optix::photon_intersection<Shading>(params.map, csk::Kernel::Cone, HeroLuminance{},
                                             FacesAgree{params.normals});
}
extern "C" __global__ void __anyhit__pick() {
    csk::optix::photon_anyhit();
}

extern "C" __global__ void __raygen__pick() {
    uint32_t const i = optixGetLaunchIndex().x;
    PickInput const in = params.in[i];
    HeroLuminance const weight;
    PickOutput o;
    o.hero = csk::optix::pick(params.map, in.q, in.s.hero, weight, {0});
    o.shaded = csk::optix::pick<Shading>(params.map, in.q, in.s, weight, {1});
    params.out[i] = o;
}

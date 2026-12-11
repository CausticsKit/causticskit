// test_optix_guide.cpp's raygen: a photon's guided emission by the library (guide::sample, then
// aim or aim_infinite) over one uploaded guide.
#include <optix.h>

#include "optix_params.h"

extern "C" __constant__ GuideParams params;

extern "C" __global__ void __raygen__guide() {
    uint32_t const i = optixGetLaunchIndex().x;
    GuideInput const in = params.in[i];
    csk::guide::GuideView const& g = params.view;
    GuideOutput o{};
    o.s = csk::guide::sample(g, i, in.u_point, in.u_dir);
    if (o.s && g.kind == csk::guide::Kind::Pairs) {
        o.a = o.s.infinite
                  ? csk::guide::aim_infinite(g, o.s, in.light_dir, params.center, params.radius)
                  : csk::guide::aim(g, o.s, in.light_point);
    }
    params.out[i] = o;
}

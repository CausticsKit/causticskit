// test_optix_guide.cpp's raygen: a photon's guided emission by the library (guide::sample, then
// aim or aim_infinite) and by mr-sanders (sample_guided_emission) over one uploaded guide.
#include "programs.h"

#include <optix.h>

extern "C" __constant__ GuideParams params;

extern "C" __global__ void __raygen__guide() {
    uint32_t const i = optixGetLaunchIndex().x;
    GuideInput const in = params.in[i];
    csk::guide::GuideView const& g = params.view;
    GuideOutput o{};
    o.s = csk::guide::sample(g, i, in.u_point, in.u_dir);
    if (o.s && g.kind == csk::guide::Kind::Pairs) {
        csk::Vec3f const center{params.sphere.center.x, params.sphere.center.y,
                                params.sphere.center.z};
        o.a = o.s.infinite
                  ? csk::guide::aim_infinite(g, o.s, in.light_dir, center, params.sphere.radius)
                  : csk::guide::aim(g, o.s, in.light_point);
    }
    auto const to_mrs = [](csk::Vec3f v) { return mrs::Vec3f{v.x, v.y, v.z}; };
    auto const e = mrs::sample_guided_emission(params.mrs, params.sphere, {in.u_dir.x, in.u_dir.y},
                                               to_mrs(in.light_dir), to_mrs(in.light_point));
    o.mrs_found = e.has_value();
    if (e)
        o.mrs = *e;
    params.out[i] = o;
}

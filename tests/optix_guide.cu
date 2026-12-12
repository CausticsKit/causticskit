// test_optix_guide.cpp's raygens: a photon's guided emission by the library (guide::sample, then
// aim or aim_infinite) over one uploaded guide, and a credit to its feedback.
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

// Credit i to cell i % n, on the surface channel in even rounds of n and the beam's in odd ones.
extern "C" __global__ void __raygen__credit() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::guide::FeedbackView const& f = params.feedback;
    csk::guide::credit(f, i / f.n % 2 ? csk::guide::Channel::Beam : csk::guide::Channel::Surface,
                       i % f.n, params.credit[i]);
}

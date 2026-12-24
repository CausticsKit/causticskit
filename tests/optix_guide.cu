// Raygen programs of test_optix_guide.cpp: the guided emission of a photon (guide::sample, then
// aim or aim_infinite) over one uploaded guide, and a credit to the guide's feedback.
#include <optix.h>

#include "optix_params.h"

extern "C" __constant__ GuideParams params;

extern "C" __global__ void __raygen__guide() {
    uint32_t const i = optixGetLaunchIndex().x;
    GuideInput const in = params.in[i];
    csk::guide::GuideView const& g = params.view;
    GuideOutput o{};
    o.s = csk::guide::sample(g, in.u_point, in.u_dir);
    if (o.s && g.kind == csk::guide::Kind::Pairs) {
        o.a = o.s.infinite
                  ? csk::guide::aim_infinite(g, o.s, in.light_dir, params.center, params.radius)
                  : csk::guide::aim(g, o.s, in.light_point);
    }
    params.out[i] = o;
}

// Credit i goes to cell i % n: the surface channel in even rounds of n, the beam channel in odd.
extern "C" __global__ void __raygen__credit() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::guide::FeedbackView const& f = params.feedback;
    csk::guide::credit(f, i / f.n % 2 ? csk::guide::Channel::Beam : csk::guide::Channel::Surface,
                       i % f.n, params.credit[i]);
}

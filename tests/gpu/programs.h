// The launch params of the OptiX tests' pipelines and what their modules share, for the host
// and the device.
#pragma once

#include <opencaustics/beam.h>
#include <opencaustics/gpu.h>
#include <opencaustics/guide.h>

#include <cstdint>

#include "../mrs/core_ref.h"

OC_NAMESPACE_USE

// The two-module link test: link_raygen.cu's raygen picks and gathers through link_hit.cu's
// hit groups, pick's at SBT offset 0 and gather's at 1.
struct LinkVisit {
    uint32_t* set; // a bit per photon
    oc::FixedSum<1> sum;
    OC_HD void operator()(uint32_t i, float w) {
        set[i / 32] |= 1u << i % 32;
        sum.add(0, w);
    }
};

#ifdef __CUDACC__
#define OC_TEST_NOINLINE __noinline__
#else
#define OC_TEST_NOINLINE
#endif
// The pick weight. Out of line, so both modules hold a copy of a header function, as of one
// nvcc does not inline, which the pipeline link must take (external.md 1.4: OptiX error 7251).
struct LinkWeight {
    oc::Luminance lum;
    OC_HD OC_TEST_NOINLINE float operator()(oc::RgbPhoton const& r, uint32_t) const {
        return oc::RecordLuminance<oc::RgbPhoton>{lum}(r);
    }
};

struct LinkParams {
    oc::optix::Photons<oc::RgbPhoton> photons;
    LinkWeight weight;
    oc::Query const* queries;
    oc::Picked* picked;
    uint32_t* sets; // `words` a query
    uint64_t* sums; // its gather's FixedSum
    uint32_t words;
    uint32_t mask; // the rays' visibility mask
};

// The beam test (beam.cu): each query's window traced through a gpu::BeamMap's handle, its
// intersection program marking the beams beam::hit meets.
struct BeamParams {
    oc::beam::Header const* headers;
    oc::beam::Query const* queries;
    uint32_t* sets; // `words` a query
    uint64_t handle;
    uint32_t words;
};

// The canary (canary.cu): one lookup's inputs to mr-sanders' texture_lookup loop.
struct CanaryLookup {
    int interp; // OIIO's InterpMode: Closest, Bilinear, Bicubic, SmartBicubic
    float s, t, aspect, major, minor, theta, blend;
    int lo, hi, nat_s, nat_t;
};
struct CanaryParams {
    uint64_t tex[2][16]; // mr-sanders' DeviceTexture::tex: [bilinear, closest][swrap * 4 + twrap]
    int32_t width, height;
    int wrap;
    CanaryLookup const* lookups;
    float* out; // 4 a lookup
};

// test_optix_guide.cpp's photons (guide.cu): photon i's guide::sample and aim, and mr-sanders'
// sample_guided_emission of the same uniforms and light where the guide has pairs.
struct GuideInput {
    oc::Vec2f u_point, u_dir;
    oc::Vec3f light_point, light_dir;
};
struct GuideOutput {
    oc::guide::Sample s;
    oc::guide::Aim a;
    uint32_t mrs_found;
    mrs::GuidedEmission mrs;
};
struct GuideParams {
    oc::guide::GuideView view;
    mrs::CausticGuidingView mrs; // the same arrays but the pairs, mr-sanders' copy of them
    mrs::SceneSphere sphere;
    GuideInput const* in;
    GuideOutput* out;
};

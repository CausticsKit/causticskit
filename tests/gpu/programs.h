// The launch params of the OptiX tests' pipelines and what their modules share, for the host
// and the device.
#pragma once

#include <opencaustics/beam.h>
#include <opencaustics/gpu.h>
#include <opencaustics/guide.h>
#include <opencaustics/klist.h>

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

// The KList test (klist.cu): query y's KList<3> seeded x, through oc::optix::gather.
struct KListParams {
    oc::optix::Photons<oc::RgbPhoton> photons;
    oc::Query const* queries;
    oc::KList<3>* lists;
};

// The beam test (beam.cu): each query's window traced through a gpu::BeamMap's handle, its
// intersection program marking the beams beam::hit meets and adding flux x k to the FixedSum<3>
// in its payload, which the raygen seeds from sums and writes back there.
struct BeamParams {
    oc::beam::Header const* headers;
    oc::RgbBeam const* records;
    oc::beam::Query const* queries;
    uint32_t* sets; // `words` a query
    uint64_t* sums; // 3 a query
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

// The parity kernel (parity.cu): input i to each core_ref.h function a device runs beside its
// library counterpart; check c's results, as bits, at out[i * kChecks + c].
struct ParityInput {
    float pb, pl; // mis
    uint32_t delta;
    oc::PhotonTime time;
    float u;                    // the time kernel's
    float w;                    // quantize's, and FixedSum's weight
    oc::Vec3f before, after, f; // roulette's throughputs, the adjoint's f_over_pdf
    float eta;
    oc::beam::Header beam;
    oc::beam::Query q;
    oc::RgbBeam rec;
    oc::HgMedium med;
    float sigma, u_cull; // the cull's
};
enum ParityCheck : uint32_t {
    kLightWeight,
    kPhotonWeight,
    kPl,
    kTimeKernel,
    kQuantize, // 2 words
    kRoulette = kQuantize + 2,
    kAdjoint, // 3
    kBeamHit = kAdjoint + 3,
    kBeamSeen, // 3
    kCullEnd = kBeamSeen + 3,
    kBeamSum, // 6
    kChecks = kBeamSum + 6
};
struct ParityPair {
    uint32_t lib, mrs;
};
struct ParityParams {
    ParityInput const* in;
    ParityPair* out;
};

// The pick test (pick.cu): query i's photon by mr-sanders' photon_lookup (shade.cu) at SBT
// offset 0, by oc::optix::pick with the hero channel in its host word at 1, and with Shading
// through a pointer and a face-normal test at 2.
struct Shading {
    uint32_t hero; // mr-sanders' int32_t: -1 for none
    oc::Vec3f n;   // the query's face normal
};
// mr-sanders' pick weight: the luminance a camera path's hero channel sees.
struct HeroLuminance {
    OC_HD float operator()(oc::RgbPhoton const& r, uint32_t hero) const {
        return mrs::seen_luminance({r.flux.x, r.flux.y, r.flux.z}, static_cast<int32_t>(hero));
    }
    OC_HD float operator()(oc::RgbPhoton const& r, Shading const& s) const {
        return (*this)(r, s.hero);
    }
};
// Kern et al. 2023 sec. 3.6's test: photon i's face normal is on the query's side.
struct FacesAgree {
    oc::Vec3f const* normals;
    OC_HD bool operator()(uint32_t i, Shading const& s) const {
        return dot(normals[i], s.n) > 0.0f;
    }
};
struct PickInput {
    oc::Query q;
    Shading s;
};
struct PickOutput {
    oc::Picked hero, shaded;
    oc::Vec3f flux; // the hero pick's photon's flux x scale
    mrs::PhotonQuery mrs;
};
struct PickParams {
    oc::optix::Photons<oc::RgbPhoton> map;
    oc::Vec3f const* normals;
    uint64_t photon_accel; // mr-sanders' names: the same map's handle, a copy of it
    mrs::PhotonMapView photons;
    mrs::RenderSpace render_space;
    PickInput const* in;
    PickOutput* out;
};

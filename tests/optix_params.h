// Launch params of the OptiX test pipelines and the types their modules share, for CPU and
// device code.
#pragma once

#include <causticskit/beam.h>
#include <causticskit/gpu.h>
#include <causticskit/guide.h>
#include <causticskit/klist.h>

#include <cstdint>

#include "tree_walk.h"

CSK_NAMESPACE_USE

// The two-module link test: the raygen of optix_link_raygen.cu picks and gathers (LinkVisit,
// tree_walk.h) through the hit groups of optix_link_hit.cu. Pick is at SBT offset 0, gather at 1.
#ifdef __CUDACC__
#define CSK_TEST_NOINLINE __noinline__
#else
#define CSK_TEST_NOINLINE
#endif
// The pick weight. Forced out of line, as nvcc may leave any header function: both modules then
// hold a copy, which the pipeline link must accept (OptiX error 7251).
struct LinkWeight {
    csk::Luminance lum;
    CSK_HD CSK_TEST_NOINLINE float operator()(csk::RgbPhoton const& r, uint32_t) const {
        return csk::RecordLuminance<csk::RgbPhoton>{lum}(r);
    }
};

struct LinkParams {
    csk::optix::Photons<csk::RgbPhoton> photons;
    LinkWeight weight;
    csk::Query const* queries;
    csk::Picked* picked;
    uint32_t* sets; // `words` per query
    uint64_t* sums; // per query: the FixedSum of the gather
    uint32_t words;
    uint32_t mask; // the visibility mask of the rays
};

// The FixedSum test (optix_fixed_sum.cu): sums[i] adds terms[(i n + k) 3 + c] over k < n for each
// channel c, and low[i] is the low word of the guide credit of terms[i]. Every member is
// initialised because the constructor of a __constant__ definition must be constexpr.
struct FixedSumParams {
    float const* terms = nullptr;
    csk::FixedSum<3>* sums = nullptr;
    uint32_t* low = nullptr;
    uint32_t n = 0;
};

// The KList test (optix_klist.cu): the KList<3> of query y with seed x, through csk::optix::gather.
struct KListParams {
    csk::optix::Photons<csk::RgbPhoton> photons;
    csk::Query const* queries;
    csk::KList<3>* lists;
};

// The beam test (optix_beam.cu): the window of each query is traced through the handle of a
// BeamMap. The intersection program marks each beam that the map's hit test accepts and adds
// flux x k to the FixedSum<3> in the payload, which the raygen reads from sums and writes back.
struct BeamParams {
    csk::BeamMapView<csk::RgbBeam> map;
    csk::beam::Query const* queries;
    uint32_t* sets; // `words` per query
    uint64_t* sums; // 3 per query
    uint64_t handle;
    uint32_t words;
    csk::Query const* points; // queries of the point programs
};

// test_optix_guide.cpp (optix_guide.cu): guide::sample and aim of photon i, and credit i by
// guide::credit.
struct GuideInput {
    csk::Vec2f u_point, u_dir;
    csk::Vec3f light_point, light_dir;
};
struct GuideOutput {
    csk::guide::Sample s;
    csk::guide::Aim a;
};
struct GuideParams {
    csk::guide::GuideView view;
    csk::Vec3f center; // the scene's bounding sphere, for aim_infinite
    float radius;
    GuideInput const* in;
    GuideOutput* out;
    csk::guide::FeedbackView feedback;
    float const* credit;
};

// The pick test (optix_pick.cu): csk::optix::pick of query i, at SBT offset 0 with the hero
// channel in the host word, and at offset 1 with Shading through a pointer and a face-normal test.
struct Shading {
    uint32_t hero; // as int32_t, -1 for none
    csk::Vec3f n;  // the query's face normal
};
// The pick weight: the luminance seen by the hero channel of a camera path (-1: every channel).
struct HeroLuminance {
    CSK_HD float operator()(csk::RgbPhoton const& r, uint32_t hero) const {
        csk::Vec3f const f = r.flux;
        auto const h = static_cast<int32_t>(hero);
        csk::Luminance const lum{{0.2722f, 0.6741f, 0.0537f}}; // ACEScg
        return lum(
            h < 0 ? f : csk::Vec3f{h == 0 ? f.x : 0.0f, h == 1 ? f.y : 0.0f, h == 2 ? f.z : 0.0f});
    }
    CSK_HD float operator()(csk::RgbPhoton const& r, Shading const& s) const {
        return (*this)(r, s.hero);
    }
};
// Face-normal test (Kern et al. 2023 sec. 3.6): photon i's face normal is on the query's side.
struct FacesAgree {
    csk::Vec3f const* normals;
    CSK_HD bool operator()(uint32_t i, Shading const& s) const {
        return dot(normals[i], s.n) > 0.0f;
    }
};
struct PickInput {
    csk::Query q;
    Shading s;
};
struct PickOutput {
    csk::Picked hero, shaded;
};
struct PickParams {
    csk::optix::Photons<csk::RgbPhoton> map;
    csk::Vec3f const* normals;
    PickInput const* in;
    PickOutput* out;
};

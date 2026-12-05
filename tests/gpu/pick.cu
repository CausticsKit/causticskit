// test_optix_mrs.cpp's picks (programs.h PickParams): mr-sanders' photon lookup and the library's
// over one map.
#include "programs.h"

#include <opencaustics/optix_programs.h>

#include <cfloat>

extern "C" __constant__ PickParams params;

extern "C" __global__ void __intersection__hero() {
    oc::optix::photon_intersection(params.map, oc::Kernel::Cone, HeroLuminance{});
}
extern "C" __global__ void __intersection__shaded() {
    oc::optix::photon_intersection<Shading>(params.map, oc::Kernel::Cone, HeroLuminance{},
                                            FacesAgree{params.normals});
}
extern "C" __global__ void __anyhit__pick() {
    oc::optix::photon_anyhit();
}

// mr-sanders' (e081502): core/ray_mask.h's, color.h's device render space as shade.cu:45
// defines it, and shade.cu:349-391 verbatim.
namespace mrs {

namespace RayMask {
constexpr uint32_t All = 0x7Fu;
}

__device__ RenderSpace render_space() {
    return params.render_space;
}

namespace {

// photon_query, traced against the photons' boxes (__intersection__photon).
__forceinline__ __device__ PhotonQuery photon_lookup(Vec3f P, float u_pick, float r_g, float t,
                                                     int32_t hero) {
    unsigned sum = __float_as_uint(0.0f), u = __float_as_uint(u_pick), k = ~0u,
             fp = __float_as_uint(r_g), ft = __float_as_uint(t), h = static_cast<unsigned>(hero);
    optixTrace(params.photon_accel, {P.x, P.y, P.z}, {0.0f, 0.0f, 1.0f}, 0.0f, FLT_MIN, 0.0f,
               OptixVisibilityMask(RayMask::All), OPTIX_RAY_FLAG_NONE,
               /*SBToffset=*/0, /*SBTstride=*/1, /*missSBTIndex=*/0, sum, u, k, fp, ft, h);
    return k == ~0u ? PhotonQuery{}
                    : photon_picked(params.photons.photons[k], __uint_as_float(sum), hero);
}

} // namespace

// A photon lookup is a ray of no length at the lookup point, which each photon
// whose kernel holds it reports with its weight (Evangelou et al. 2021's inverse
// radius search, as Kern et al. 2023 collect photons). The payload is
// photon_query's pick: its sum, its uniform, the photon, r_g, the time and the hero.
extern "C" __global__ void __intersection__photon() {
    unsigned const k = optixGetPrimitiveIndex();
    SurfacePhoton const& p = params.photons.photons[k];
    float3 const o = optixGetObjectRayOrigin(); // one identity instance
    PhotonTime const* t = params.photons.times ? params.photons.times + k : nullptr;
    float const w = photon_pick_weight(p, length_squared(p.pos - Vec3f{o.x, o.y, o.z}),
                                       __uint_as_float(optixGetPayload_3()),
                                       static_cast<int32_t>(optixGetPayload_5())) *
                    time_kernel(t, __uint_as_float(optixGetPayload_4()));
    if (w > 0.0f)
        optixReportIntersection(optixGetRayTmax(), 0, __float_as_uint(w));
}

// Only an any-hit is promised one call a primitive
// (OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL), so it picks.
extern "C" __global__ void __anyhit__photon() {
    StreamPick pick{__uint_as_float(optixGetPayload_0()), __uint_as_float(optixGetPayload_1())};
    if (pick.add(__uint_as_float(optixGetAttribute_0())))
        optixSetPayload_2(optixGetPrimitiveIndex());
    optixSetPayload_0(__float_as_uint(pick.sum));
    optixSetPayload_1(__float_as_uint(pick.u));
    optixIgnoreIntersection();
}

} // namespace mrs

extern "C" __global__ void __raygen__pick() {
    uint32_t const i = optixGetLaunchIndex().x;
    PickInput const in = params.in[i];
    HeroLuminance const weight;
    PickOutput o;
    o.hero = oc::optix::pick(params.map, in.q, in.s.hero, weight, {1});
    o.shaded = oc::optix::pick<Shading>(params.map, in.q, in.s, weight, {2});
    if (o.hero)
        o.flux = params.map.records[o.hero.index].flux * o.hero.scale;
    o.mrs = mrs::photon_lookup({in.q.x.x, in.q.x.y, in.q.x.z}, in.q.u, in.q.r, in.q.time,
                               static_cast<int32_t>(in.s.hero));
    params.out[i] = o;
}

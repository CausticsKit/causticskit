// The library's OptiX module for the finds: each deposit or beam that the matching gather visits
// for a query is appended as a (query, item) pair, which the host credits in its own kernels.
// Compiled to PTX, which OptiX compiles at its default register cap (tested faster than 255).
#include <causticskit/optix_programs.h>

#include <cfloat>
#include <optix_device.h>

#include "beam_cut.h"
#include "gpu_pairs_module.h"

CSK_NAMESPACE_USE
using csk::detail::PairParams;

// Defined here, not declared extern: whole-program compilation, as for a PTX module, refuses an
// extern __constant__ (CUDA C++ Programming Guide, Device Memory Space Specifiers).
extern "C" {
__constant__ PairParams params;
}

namespace {

struct Append {
    uint32_t q;
    __device__ void operator()(uint32_t i, float) const { params.sink.add(q, i); }
};

} // namespace

extern "C" __global__ void __raygen__pairs() {
    uint32_t const q = params.first + optixGetLaunchIndex().x;
    Append visit{q};
    csk::optix::gather(params.map, params.queries[q], visit);
}

extern "C" __global__ void __intersection__pairs() {
    csk::optix::gather_intersection(params.map, csk::Kernel::Uniform);
}

extern "C" __global__ void __anyhit__pairs() {
    csk::optix::gather_anyhit<Append>();
}

extern "C" __global__ void __miss__() {}

// The find of a PerQuery map, by the alternative of [Eva21 3.2]: the balls of the queries are
// boxed and a ray is traced from each deposit. Boxing the deposits would take the largest radius
// [Kern23 3.2]. The paper's objection, atomic updates of per-query lists, does not apply to
// appended pairs. The pairs of a deposit are the queries whose gather visits it (photon.h).
extern "C" __global__ void __raygen__pairs_by_deposit() {
    csk::optix::detail::trace(params.queries_gas, params.map.header(optixGetLaunchIndex().x).pos,
                              {});
}

extern "C" __global__ void __intersection__pairs_by_deposit() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::Query const q = params.queries[params.first + optixGetPrimitiveIndex()];
    csk::PhotonHeader const& n = params.map.header(i);
    float const r = csk::kernel_radius(n.radius, q.r), d2 = csk::length_squared(n.pos - q.x);
    float const w = csk::kernel(csk::Kernel::Uniform, 1.0f, d2, r); // a PerQuery map is untimed
    if (d2 < r * r && w > 0.0f && csk::detail::is_finite(w))
        optixReportIntersection(optixGetRayTmax(), 0);
}

extern "C" __global__ void __anyhit__pairs_by_deposit() {
    params.sink.add(params.first + optixGetPrimitiveIndex(), optixGetLaunchIndex().x);
    optixIgnoreIntersection();
}

// The ray find (cskPhotonMapFindRayPairs): the segment is traced against the boxes of the
// photons, and each photon that gather_ray visits is appended. An OptiX ray starts at tmin >= 0,
// so the part of a segment before its origin (t0 < 0) is traced backwards. Payload 0 names the
// half that the ray reports. A direction of 0 is traced as a point lookup.
namespace {
__forceinline__ __device__ void trace_segment(float3 o, float3 d, float t0, float t1,
                                              uint32_t back) {
    optixTrace(params.map.handle, o, d, t0, t1, 0.0f, OptixVisibilityMask(0xFF),
               OPTIX_RAY_FLAG_NONE, 0, 1, 0, back);
}
} // namespace

extern "C" __global__ void __raygen__ray_pairs() {
    csk::RayQuery const q = params.rays[params.first + optixGetLaunchIndex().x];
    using csk::detail::finite;
    // gather_ray finds nothing over an empty or NaN range, or along a non-finite ray.
    if (!(q.t0 < q.t1) || !finite(q.o) || !finite(q.d) || params.map.n == 0)
        return;
    float3 const o{q.o.x, q.o.y, q.o.z};
    if (q.d.x == 0.0f && q.d.y == 0.0f && q.d.z == 0.0f) {
        trace_segment(o, {0.0f, 0.0f, 1.0f}, 0.0f, FLT_MIN, 0u);
        return;
    }
    if (q.t0 < 0.0f)
        trace_segment(o, {-q.d.x, -q.d.y, -q.d.z}, 0.0f, fminf(-q.t0, FLT_MAX), 1u);
    if (q.t1 > 0.0f)
        trace_segment(o, {q.d.x, q.d.y, q.d.z}, fmaxf(q.t0, 0.0f), fminf(q.t1, FLT_MAX), 0u);
}

extern "C" __global__ void __intersection__ray_pairs() {
    uint32_t const i = optixGetPrimitiveIndex();
    csk::RayQuery const q = params.rays[params.first + optixGetLaunchIndex().x];
    csk::PhotonHeader const& n = params.map.header(i);
    csk::RayVisit const h =
        csk::detail::ray_visit({n.pos, n.radius}, params.map.times ? params.map.times + i : nullptr,
                               i, q, csk::Kernel::Uniform, csk::AcceptAll{});
    if (h.w > 0.0f && (h.t < 0.0f) == (optixGetPayload_0() != 0u))
        optixReportIntersection(optixGetRayTmin(), 0);
}

extern "C" __global__ void __anyhit__ray_pairs() {
    params.sink.add(params.first + optixGetLaunchIndex().x, optixGetPrimitiveIndex());
    optixIgnoreIntersection();
}

// The first search of a window find (gpu_pairs.cpp): each window is traced against the pieces of
// the map. The any-hit program appends the pair, since OptiX calls it once per primitive
// (OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL). Payload 0 counts the tests. Past
// params.beams.cap, hit kind 1 ends the trace and the window is marked.
extern "C" __global__ void __raygen__beam_pairs() {
    uint32_t const j = optixGetLaunchIndex().x;
    csk::beam::Query const q = params.beams.query(params.first + j);
    float const t_max = fminf(q.t_far, FLT_MAX); // OptiX needs a finite tmax
    if (!csk::beam::valid(q) || !(q.t_near <= t_max))
        return;
    unsigned long long const from = csk::detail::counted(params.sink);
    uint32_t tests = 0;
    optixTrace(params.beams.handle, {q.origin.x, q.origin.y, q.origin.z},
               {q.dir.x, q.dir.y, q.dir.z}, q.t_near, t_max, 0.0f, OptixVisibilityMask(0xFF),
               OPTIX_RAY_FLAG_NONE, 0, 1, 0, tests);
    if (tests > params.beams.cap)
        csk::detail::mark(params.beams, params.sink, j, from);
}

extern "C" __global__ void __intersection__beam_pairs() {
    uint32_t const tests = optixGetPayload_0() + 1;
    optixSetPayload_0(tests);
    if (tests > params.beams.cap) {
        optixReportIntersection(optixGetRayTmax(), 1);
        return;
    }
    // One of the two is 0: the unit box of an instance, or a box of a GAS traced directly.
    uint32_t const p = optixGetPrimitiveIndex() + optixGetInstanceIndex();
    csk::beam::Hit h;
    if (params.beams.hit(p, params.beams.query(params.first + optixGetLaunchIndex().x), h))
        optixReportIntersection(h.tc, 0, params.beams.pieces[p].piece.beam);
}

extern "C" __global__ void __anyhit__beam_pairs() {
    if (optixGetHitKind() == 1)
        optixTerminateRay();
    params.sink.add(params.first + optixGetLaunchIndex().x, optixGetAttribute_0());
    optixIgnoreIntersection();
}

// The beams at a point (cskBeamMapFindPointPairs): the lookup ray at the point (optix_programs.h)
// meets every piece whose box holds the point. The piece is tested in world space, also under an
// instance. __anyhit__beam_pairs appends the pair.
extern "C" __global__ void __raygen__beam_point_pairs() {
    csk::Query const q = params.queries[params.first + optixGetLaunchIndex().x];
    if (csk::detail::finite(q.x))
        csk::optix::detail::trace(params.beams.handle, q.x, {});
}

extern "C" __global__ void __intersection__beam_point_pairs() {
    uint32_t const p = optixGetPrimitiveIndex() + optixGetInstanceIndex(); // as in beam_pairs
    csk::beam::PointHit h;
    if (params.beams.hit(p, params.queries[params.first + optixGetLaunchIndex().x], h))
        optixReportIntersection(optixGetRayTmax(), 0, params.beams.pieces[p].piece.beam);
}

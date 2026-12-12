// The library's OptiX module: each deposit csk::optix::gather visits for a query, or each beam
// a window meets, appended as a (query, deposit) pair for the host to credit in its own kernels,
// as pbrt-v4's wavefront splits OptiX's search from CUDA's shading.
// Compiled to PTX, at OptiX's default register cap: beside heavier programs at 255, these took
// 1.8 times as long.
#include <causticskit/optix_programs.h>

#include <cfloat>
#include <optix_device.h>

#include "gpu_pairs_module.h"

CSK_NAMESPACE_USE
using csk::detail::PairParams;

// Defined: whole-program compilation, as a PTX module's, refuses extern __constant__ (CUDA C++
// Programming Guide, device memory space specifiers).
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

// A PerQuery map's find: Evangelou et al. 2021 sec. 3.2's alternative, the queries' balls boxed and
// a ray from each deposit, so that each box takes its query's radius, not the largest (Kern et al.
// 2023 sec. 3.2). The paper's objection, atomic updates of per-query lists, does not hold for
// appended pairs. A deposit's pairs are those whose gather visits it (photon.h). A pipeline of its
// own.
extern "C" __global__ void __raygen__pairs_by_deposit() {
    csk::optix::detail::trace(params.queries_gas, params.map.node(optixGetLaunchIndex().x).pos, {});
}

extern "C" __global__ void __intersection__pairs_by_deposit() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::Query const q = params.queries[params.first + optixGetPrimitiveIndex()];
    csk::PhotonNode const& n = params.map.node(i);
    float const r = csk::kernel_radius(n.radius, q.r), d2 = csk::length_squared(n.pos - q.x);
    float const w = csk::kernel(csk::Kernel::Uniform, 1.0f, d2, r); // a PerQuery map is untimed
    if (d2 < r * r && w > 0.0f && csk::detail::is_finite(w))
        optixReportIntersection(optixGetRayTmax(), 0);
}

extern "C" __global__ void __anyhit__pairs_by_deposit() {
    params.sink.add(params.first + optixGetPrimitiveIndex(), optixGetLaunchIndex().x);
    optixIgnoreIntersection();
}

// A beam's pair is appended by its any-hit, the one program OptiX calls once a primitive
// (OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL), from the beam the intersection program
// reports as attribute 0. A pipeline of its own (gpu_module.cpp).
extern "C" __global__ void __raygen__beam_pairs() {
    csk::beam::Query const q = params.beams.query(params.first + optixGetLaunchIndex().x);
    float const t_max = fminf(q.t_far, FLT_MAX); // OptiX's tmax, finite
    if (!csk::beam::valid(q) || !(q.t_near <= t_max))
        return;
    optixTrace(params.beams.handle, {q.origin.x, q.origin.y, q.origin.z},
               {q.dir.x, q.dir.y, q.dir.z}, q.t_near, t_max, 0.0f, OptixVisibilityMask(0xFF),
               OPTIX_RAY_FLAG_NONE, 0, 1, 0);
}

extern "C" __global__ void __intersection__beam_pairs() {
    uint32_t const p = optixGetPrimitiveIndex();
    csk::beam::Hit h;
    if (params.beams.hit(p, params.beams.query(params.first + optixGetLaunchIndex().x), h))
        optixReportIntersection(h.tc, 0, params.beams.pieces[p].piece.beam);
}

extern "C" __global__ void __anyhit__beam_pairs() {
    params.sink.add(params.first + optixGetLaunchIndex().x, optixGetAttribute_0());
    optixIgnoreIntersection();
}

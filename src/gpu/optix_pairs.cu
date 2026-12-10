// The library's OptiX module (PLAN.md §6, §42): each deposit csk::optix::gather visits for a
// query, appended as a (query, deposit) pair for the host to credit in its own kernels, as
// pbrt-v4's wavefront splits OptiX's search from CUDA's shading (oc-work GN8m's B3).
// Compiled to PTX, at OptiX's default register cap: beside heavier programs at 255, these took
// 1.8 times as long (GN8m amendment 5).
#include <causticskit/optix_programs.h>

#include <optix_device.h>

#include "pairs_module.h"

CSK_NAMESPACE_USE
using csk::detail::PairParams;

// Defined, as a PTX module's are (mr-sanders march.cu): whole-program PTX has no externs.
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

extern "C" __global__ void __miss__pairs() {}

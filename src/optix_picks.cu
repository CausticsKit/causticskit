// The library's OptiX pick (PLAN.md §44): a query's csk::optix::pick, written for the host's
// kernels, its visibility credited here [CK20 6.1]. A module of its own, since OptiX checks each
// of a module's programs against its pipeline's payload words: the pick's six, the pairs' two.
// Compiled to PTX at OptiX's default register cap, as optix_pairs.cu.
#include <causticskit/optix_programs.h>

#include <optix_device.h>

#include "gpu_pairs_module.h"

CSK_NAMESPACE_USE
using csk::detail::PickParams;

// Defined: whole-program compilation, as a PTX module's, refuses extern __constant__ (CUDA C++
// Programming Guide, device memory space specifiers).
extern "C" {
__constant__ PickParams params;
}

namespace {

// pick's host word is its query's credit weight; the energy reads the record.
struct PickEnergy {
    __device__ float operator()(unsigned char const* record, uint32_t) const {
        return params.energy(record);
    }
};

} // namespace

extern "C" __global__ void __raygen__pick() {
    uint32_t const i = params.first + optixGetLaunchIndex().x;
    if (!params.pick.live(i))
        return;
    csk::Query q = params.queries[i];
    q.u = params.pick.u_at(i);
    uint32_t const credit = __float_as_uint(params.pick.sees() ? params.pick.credit_at(i) : 0.0f);
    params.pick.write(i, csk::optix::pick(params.map, q, credit, PickEnergy{}));
}

extern "C" __global__ void __intersection__pick() {
    if (params.pick.sees())
        csk::optix::photon_intersection_seen(params.map, params.kernel, PickEnergy{});
    else
        csk::optix::photon_intersection(params.map, params.kernel, PickEnergy{});
}

extern "C" __global__ void __anyhit__pick() {
    if (params.pick.sees())
        csk::optix::photon_anyhit([](uint32_t d, float w, uint32_t credit) {
            params.pick.see(params.map[d], __uint_as_float(credit) * w);
        });
    else
        csk::optix::photon_anyhit();
}

extern "C" __global__ void __miss__() {}

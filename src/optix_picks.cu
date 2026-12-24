// The library's OptiX pick: csk::optix::pick per query, written for the host's kernels to read,
// with the visibility credited here [CK20 6.1]. A module of its own, because OptiX checks every
// program of a module against the pipeline's payload words: six for the pick, two for the pairs.
#include <causticskit/optix_programs.h>

#include <optix_device.h>

#include "gpu_pairs_module.h"

CSK_NAMESPACE_USE
using csk::detail::PickParams;

// Defined here, not declared extern: whole-program compilation, as for a PTX module, refuses an
// extern __constant__ (CUDA C++ Programming Guide, Device Memory Space Specifiers).
extern "C" {
__constant__ PickParams params;
}

namespace {

// The energy is read from the record: the host word of pick carries the credit weight.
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

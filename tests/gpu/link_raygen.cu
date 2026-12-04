// The two-module link test's raygen program (test_optix.cpp): one module of a
// pipeline whose hit groups are link_hit.cu's, both of them including the OC headers.
#include "programs.h"

#include <opencaustics/optix_programs.h>

extern "C" __constant__ LinkParams params;

extern "C" __global__ void __raygen__link() {
    uint32_t const i = optixGetLaunchIndex().x;
    oc::Query const q = params.queries[i];
    params.picked[i] =
        oc::optix::pick(params.photons, q, 0u, params.weight, {0, 1, 0, params.mask});
    LinkVisit visit{params.sets + i * params.words, {}};
    oc::optix::gather(params.photons, q, visit, {1, 1, 0, params.mask});
    params.sums[i] = visit.sum.fx[0];
}

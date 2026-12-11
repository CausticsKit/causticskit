// The two-module link test's raygen program (test_optix.cpp): one module of a
// pipeline whose hit groups are optix_link_hit.cu's, both of them including the CSK headers.
#include <causticskit/optix_programs.h>

#include "optix_params.h"

extern "C" __constant__ LinkParams params;

extern "C" __global__ void __raygen__link() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::Query const q = params.queries[i];
    params.picked[i] =
        csk::optix::pick(params.photons, q, 0u, params.weight, {0, 1, 0, params.mask});
    LinkVisit visit{params.sets + i * params.words, {}};
    csk::optix::gather(params.photons, q, visit, {1, 1, 0, params.mask});
    params.sums[i] = visit.sum.fx[0];
}

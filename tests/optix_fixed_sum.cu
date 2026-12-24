// Raygen programs of FixedSumsAreTheCpus (test_optix.cpp), compiled to PTX and to OptiX-IR.
#include <optix.h>

#include "optix_params.h"

// Defined, not declared extern: the whole-program compilation of a PTX module refuses
// extern __constant__ (src/optix_pairs.cu).
extern "C" {
__constant__ FixedSumParams params;
}

// Sums the terms of each launch index in place in device memory, as a host's gather sums
// through a payload pointer.
extern "C" __global__ void __raygen__fixed_sum() {
    uint32_t const i = optixGetLaunchIndex().x;
    csk::FixedSum<3>* const s = params.sums + i;
    for (uint32_t k = 0; k < params.n; ++k)
        for (int c = 0; c < 3; ++c)
            s->add(c, params.terms[(i * params.n + k) * 3 + c]);
}

// Stores only the low word of the guide credit of each term.
extern "C" __global__ void __raygen__quantize_low() {
    uint32_t const i = optixGetLaunchIndex().x;
    params.low[i] = static_cast<uint32_t>(csk::guide::quantize(params.terms[i]));
}

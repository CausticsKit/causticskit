// Kernel for test_gpu_maps.cpp: counted tree lookups, one query per thread.
#include "gpu_lookup.h"

namespace {

__global__ void lookup_kernel(csk::PhotonMapView<csk::RgbPhoton> m, csk::Query const* q, uint32_t n,
                              LookupCalls* c) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto const accept = [&](uint32_t) {
        atomicAdd(&c->accept, 1u);
        return true;
    };
    csk::gather(
        m, q[i], csk::Kernel::Uniform, [&](uint32_t, float) { atomicAdd(&c->found, 1u); }, accept);
    csk::Picked const p = csk::pick(
        m, q[i], csk::Kernel::Uniform,
        [&](uint32_t) {
            atomicAdd(&c->weight, 1u);
            return 1.0f;
        },
        accept,
        [&](uint32_t, float w) {
            if (csk::detail::is_finite(w))
                atomicAdd(&c->seen, 1u);
        });
    if (p)
        atomicAdd(&c->picked, 1u);
}

} // namespace

void queue_counted_lookups(csk::PhotonMapView<csk::RgbPhoton> const& m, csk::Query const* queries,
                           uint32_t n, LookupCalls* calls, void* stream) {
    lookup_kernel<<<(n + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(m, queries, n,
                                                                                  calls);
}

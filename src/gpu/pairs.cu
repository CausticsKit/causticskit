// cskGpuPhotonMapFindPairs under NONE, each query's csk::gather in a plain kernel; and the store
// of the library's OptiX launch params.
#include <cuda_runtime_api.h>

#include "pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void pairs_kernel(PhotonMapView<unsigned char> m, QueryArrays q, uint32_t first,
                             uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    gather(m, q[i], Kernel::Uniform, [&](uint32_t d, float) { sink.add(i, d); });
}

__global__ void store_kernel(PairParams* to, PairParams p) {
    *to = p;
}

} // namespace

int find_pairs_kd(PhotonMapView<unsigned char> const& m, QueryArrays const& q, uint32_t first,
                  uint32_t n, PairSink const& sink, void* stream) noexcept {
    pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, q, first, n, sink);
    return cudaPeekAtLastError();
}

int store_params(PairParams* to, PairParams const& p, void* stream) noexcept {
    store_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(to, p);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END

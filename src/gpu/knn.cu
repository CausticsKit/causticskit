#include <cuda_runtime_api.h>

#include "../knn.h"
#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void knn_radii_kernel(PhotonNode const* nodes, uint32_t n, uint32_t N, float cap2,
                                 unsigned char* radii, std::size_t stride) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float d2[kKnnHeap];
    *reinterpret_cast<float*>(radii + i * stride) = sqrtf(knn_radius2(nodes, n, i, N, cap2, d2));
}

} // namespace

int knn_radii(void const* nodes, uint32_t n, uint32_t N, float cap2, float* radii,
              std::size_t stride, void* stream) noexcept {
    knn_radii_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(nodes), n, N, cap2, reinterpret_cast<unsigned char*>(radii),
        stride);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END

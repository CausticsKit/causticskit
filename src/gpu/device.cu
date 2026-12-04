#include <cfloat>
#include <cuda_runtime_api.h>

#include "kernels.h"

OC_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void photon_boxes_kernel(PhotonNode const* nodes, uint32_t n, Box* boxes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode const p = nodes[i];
    Box b;
    for (int a = 0; a < 3; ++a) {
        b.lo[a] = fmaxf(p.pos[a] - p.radius, -FLT_MAX);
        b.hi[a] = fminf(p.pos[a] + p.radius, FLT_MAX);
    }
    boxes[i] = b;
}

__global__ void beam_boxes_kernel(beam::Header const* beams, uint32_t n, Box* boxes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Bounds3f const b = beam::bounds(beams[i]);
    boxes[i] = {{b.lo.x, b.lo.y, b.lo.z}, {b.hi.x, b.hi.y, b.hi.z}};
}

} // namespace

int cuda_device_count(int& n) noexcept {
    return cudaGetDeviceCount(&n);
}

int photon_boxes(void const* nodes, uint32_t n, Box* boxes, void* stream) noexcept {
    uint32_t const block = 256;
    photon_boxes_kernel<<<(n + block - 1) / block, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(nodes), n, boxes);
    return cudaPeekAtLastError();
}

int beam_boxes(void const* beams, uint32_t n, Box* boxes, void* stream) noexcept {
    uint32_t const block = 256;
    beam_boxes_kernel<<<(n + block - 1) / block, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, boxes);
    return cudaPeekAtLastError();
}

} // namespace detail
OC_NAMESPACE_END

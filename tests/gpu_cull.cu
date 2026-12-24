// Kernels for test_gpu_cull.cpp: csk::CullMaskView over the bits of a GPU cull mask.
#include "gpu_cull.h"

namespace {

__global__ void mark_kernel(csk::CullMaskView m, Ball const* b, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        m.mark(b[i].x, b[i].r);
}

__global__ void keeps_kernel(csk::CullMaskView m, csk::Vec3f const* x, uint32_t n, uint8_t* kept) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        kept[i] = m.keeps(x[i]);
}

} // namespace

void queue_marks(csk::CullMaskView const& mask, Ball const* balls, uint32_t n, void* stream) {
    mark_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(mask, balls, n);
}

void queue_keeps(csk::CullMaskView const& mask, csk::Vec3f const* x, uint32_t n, uint8_t* kept,
                 void* stream) {
    keeps_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(mask, x, n, kept);
}

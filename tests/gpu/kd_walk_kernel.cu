// test_optix.cpp's kd walk in a plain CUDA kernel (kd_walk.h), one query a thread.
#include "kd_walk.h"

namespace {

__global__ void walk_kernel(Walks w, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        w(i);
}

} // namespace

void queue_walks(Walks const& w, uint32_t n, void* stream) {
    walk_kernel<<<(n + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(w, n);
}

// test_gpu_deposits.cpp's deposits on the device: DepositSlots::store, one a thread.
#include "deposit.h"

namespace {

__global__ void store_kernel(csk::gpu::DepositSlots<csk::RgbPhoton> s, Stored const* w,
                             uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && w[i].store)
        s.store(i, w[i].d, w[i].record, &w[i].t);
}

} // namespace

void queue_stores(csk::gpu::DepositSlots<csk::RgbPhoton> const& slots, Stored const* wave,
                  uint32_t n, void* stream) {
    store_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(slots, wave, n);
}

// test_gpu_deposits.cpp's deposits on the device: DepositSlots::store or BeamSlots::append, one a
// thread.
#include "deposit.h"

namespace {

__global__ void store_kernel(csk::gpu::DepositSlots<csk::RgbPhoton> s, Stored const* w,
                             uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && w[i].store)
        s.store(i, w[i].d, w[i].record, &w[i].t);
}

__global__ void append_kernel(csk::gpu::BeamSlots<csk::RgbBeam> s, Appended const* w, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && w[i].append)
        s.append(w[i].key, w[i].b, w[i].record, &w[i].t);
}

} // namespace

void queue_stores(csk::gpu::DepositSlots<csk::RgbPhoton> const& slots, Stored const* wave,
                  uint32_t n, void* stream) {
    store_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(slots, wave, n);
}

void queue_appends(csk::gpu::BeamSlots<csk::RgbBeam> const& slots, Appended const* wave, uint32_t n,
                   void* stream) {
    append_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(slots, wave, n);
}

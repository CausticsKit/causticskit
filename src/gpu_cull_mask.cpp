#include "gpu_cull_mask.h"

#include <cuda_runtime_api.h>

CSK_NAMESPACE_BEGIN
namespace detail {

GpuCullMask::GpuCullMask(CSKDeviceImpl* d, float radius) : CSKCullMaskImpl(d, radius) {
    Scope const s(*d->gpu);
    words.allocate(d, kCullCells / 8, alignof(uint32_t), "GPU cull mask");
    bits = static_cast<uint32_t*>(words.get());
    clear();
    check_cuda(cudaStreamSynchronize(stream(*d->gpu)), "cudaStreamSynchronize");
}

void GpuCullMask::clear() {
    Scope const s(*device->gpu);
    check_cuda(cudaMemsetAsync(bits, 0, words.bytes(), stream(*device->gpu)), "cudaMemsetAsync");
}

} // namespace detail
CSK_NAMESPACE_END

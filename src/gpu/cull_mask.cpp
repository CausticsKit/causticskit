#include "cull_mask.h"

#include <causticskit/cull.h>

#include <cuda_runtime_api.h>

CSK_API_NAMESPACE_BEGIN

CSKGpuCullMaskImpl::CSKGpuCullMaskImpl(CSKDeviceImpl* d, float radius)
    : Object(d), inv_cell(0.5f / radius) {
    csk::detail::Gpu const& g = *d->gpu;
    csk::detail::Scope const s(g);
    bits.allocate(d, csk::detail::kCullCells / 8, alignof(uint32_t), "GPU cull mask");
    clear();
    csk::detail::check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(g.desc.stream)),
                            "cudaStreamSynchronize");
}

void CSKGpuCullMaskImpl::clear() {
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    csk::detail::check_cuda(
        cudaMemsetAsync(bits.get(), 0, bits.bytes(), static_cast<cudaStream_t>(g.desc.stream)),
        "cudaMemsetAsync");
}

CSK_API_NAMESPACE_END

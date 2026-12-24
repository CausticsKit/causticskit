// The bits of a cull mask on a GPU device, for csk::CullMaskView in the host's device code.
#pragma once

#include "cull_mask.h"
#include "gpu_device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuCullMask final : CSKCullMaskImpl {
    // Waits for the stream. Throws a Failure.
    GpuCullMask(CSKDeviceImpl* d, float radius);
    // Queued on the device's stream.
    void clear() override;

    DeviceMemory words;
};

} // namespace detail
CSK_NAMESPACE_END

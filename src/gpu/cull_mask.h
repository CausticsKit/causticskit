// A cull mask's bits on a GPU device, for csk::CullMaskView in the host's device code.
#pragma once

#include <causticskit/causticskit_gpu.h>

#include "../object.h"
#include "device.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuCullMaskImpl : csk::detail::Object {
    // CSKCullMaskImpl's cells, unmarked; throws a Failure.
    CSKGpuCullMaskImpl(CSKDeviceImpl* d, float radius);
    // Queues the unmarking of every cell on the device's stream; throws a Failure.
    void clear();

    csk::detail::DeviceMemory bits;
    float const inv_cell;
};

CSK_API_NAMESPACE_END

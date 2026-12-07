// The GPU beam map: a CPU beam map's arrays on the device and the acceleration structure over
// its beams' boxes (plan-m3 2.3-2.5).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include "../object.h"
#include "accel.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuBeamMapImpl : csk::detail::Object {
    CSKGpuBeamMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc);

    // cskGpuBeamMapUpload of the CPU map's data; a failure leaves the map empty.
    void upload(CSKBeamMapData const& cpu);
    void clear() noexcept;
    CSKGpuBeamMapData data() const { return data_; }

  private:
    CSKGpuMapDesc desc_;
    csk::detail::GpuMap map_;
    CSKGpuBeamMapData data_{};
};

CSK_API_NAMESPACE_END

// The GPU beam map: a CPU beam map's arrays on the device and the acceleration structure over
// its beams' boxes (plan-m3 2.3-2.5).
#pragma once

#include <opencaustics/opencaustics_gpu.h>

#include "../object.h"
#include "accel.h"

OC_API_NAMESPACE_BEGIN

struct OCGpuBeamMapImpl : oc::detail::Object {
    OCGpuBeamMapImpl(OCDeviceImpl* d, OCGpuMapDesc const& desc);

    // ocGpuBeamMapUpload of the CPU map's data; a failure leaves the map empty.
    void upload(OCBeamMapData const& cpu);
    void clear() noexcept;
    OCGpuBeamMapData data() const { return data_; }

  private:
    OCGpuMapDesc desc_;
    oc::detail::GpuMap map_;
    OCGpuBeamMapData data_{};
};

OC_API_NAMESPACE_END

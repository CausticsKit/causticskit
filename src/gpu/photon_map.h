// The GPU photon map: a CPU map's arrays on the device and the acceleration structure over its
// deposits' balls (plan-m3 2.3-2.5).
#pragma once

#include <opencaustics/opencaustics_gpu.h>

#include "../object.h"
#include "../photon_map.h"
#include "accel.h"

OC_API_NAMESPACE_BEGIN

struct OCGpuPhotonMapImpl : oc::detail::Object {
    OCGpuPhotonMapImpl(OCDeviceImpl* d, OCGpuMapDesc const& desc);

    // ocGpuPhotonMapUpload after its argument checks; a failure leaves the map empty.
    void upload(OCPhotonMapImpl const& cpu);
    void clear() noexcept;
    OCGpuPhotonMapData data() const { return data_; }

  private:
    OCGpuMapDesc desc_;
    oc::detail::DeviceMemory nodes_, records_, times_;
    oc::detail::BoxAccel accel_;
    OCGpuPhotonMapData data_;
};

OC_API_NAMESPACE_END

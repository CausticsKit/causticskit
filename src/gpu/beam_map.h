// The GPU beam map: a CPU beam map's arrays, or a device store's beams (plan-gm GM1), on the
// device and the acceleration structure over their boxes (plan-m3 2.3-2.5).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <string>

#include "../object.h"
#include "accel.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuBeamMapImpl : csk::detail::Object {
    CSKGpuBeamMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc);

    // cskGpuBeamMapUpload of the CPU map's data; a failure leaves the map empty.
    void upload(CSKBeamMapData const& cpu);
    // cskGpuBeamMapBuild, the map empty; a failure leaves it so.
    void build(CSKGpuBeamArrays const& a, float max_radius, char const* what);
    void clear() noexcept;
    CSKGpuBeamMapData data() const { return data_; }

  private:
    void widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed, float max_radius,
                std::string const& w);

    CSKGpuMapDesc desc_;
    csk::detail::GpuMap map_;
    CSKGpuBeamMapData data_{};
};

CSK_API_NAMESPACE_END

// The GPU beam map: a CPU beam map's arrays, or a device store's beams (plan-gm GM1), on the
// device and the acceleration structure over their pieces (plan-m3 2.3-2.5, GM4).
#pragma once

#include <causticskit/beam.h>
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
    CSKGpuMapDesc const& desc() const { return desc_; }
    // The pieces' GAS, under an IAS too; 0 with NONE or when empty.
    uint64_t gas() const { return map_.accel.gas(); }

  private:
    void widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed, float max_radius,
                std::string const& w);
    void build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what);

    CSKGpuMapDesc desc_;
    csk::detail::GpuMap map_;
    csk::detail::DeviceMemory pieces_;
    CSKGpuBeamMapData data_{};
};

CSK_API_NAMESPACE_END

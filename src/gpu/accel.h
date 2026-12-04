// mr-sanders' OptiX acceleration structures (gpu/accel.h at e081502), built through the host's
// OptiX table on the device's context and stream, in memory charged to the device.
#pragma once

#include <cstdint>
#include <cuda.h>
#include <optix_function_table.h>

#include "device.h"

OC_NAMESPACE_BEGIN
namespace detail {

// A failed OptiX call as a Failure naming it and its result (OC_ERROR_DEVICE).
void check_optix(OptixFunctionTable const& t, OptixResult r, char const* call);

// One GAS, or one IAS over instance inputs, compacted into a second allocation where that is
// smaller (mr-sanders gpu/accel.h:51-66).
class Accel {
  public:
    // Frees the old structure first. Waits for the build; throws a Failure.
    void build(OCDeviceImpl* d, OptixBuildInput const& input, bool compact);
    OptixTraversableHandle handle() const { return handle_; }
    void reset() noexcept {
        storage_.reset();
        handle_ = 0;
    }

  private:
    DeviceMemory storage_;
    OptixTraversableHandle handle_ = 0;
};

// Custom primitives' boxes in a GAS under one identity instance, or the bare GAS (mr-sanders
// gpu/accel.h:68-80, the instance's offset and mask and the GAS's flags the desc's).
class BoxAccel {
  public:
    // Takes n boxes (OptixAabbs) in device memory, freed once the GAS is built.
    void build(OCDeviceImpl* d, DeviceMemory boxes, uint32_t n, OCGpuMapDesc const& desc);
    OptixTraversableHandle handle() const { return ias_.handle() ? ias_.handle() : gas_.handle(); }
    void reset() noexcept {
        ias_.reset();
        gas_.reset();
    }

  private:
    Accel gas_, ias_;
};

} // namespace detail
OC_NAMESPACE_END

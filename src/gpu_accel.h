// OptiX acceleration structures (OptiX Programming Guide 5). They are built through the host's
// OptiX function table on the device's context and stream, in memory charged to the device.
#pragma once

#include <cstdint>
#include <cuda.h>
#include <optix_function_table.h>

#include "gpu_device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct MapDesc : CSKGpuAccelDesc {
    CSKBuildQuality build_quality;
};

// Throws a Failure (CSK_ERROR_DEVICE) that names a failed OptiX call and its result.
void check_optix(OptixFunctionTable const& t, OptixResult r, char const* call);

// One GAS, or one IAS over instances. It is compacted into a second allocation if that is
// smaller (OptiX Programming Guide 5.9).
class Accel {
  public:
    // Frees the old structure, builds, compacts if `flags` allow it and waits. Throws a Failure.
    void build(CSKDeviceImpl* d, OptixBuildInput const& input, unsigned flags);
    OptixTraversableHandle handle() const { return handle_; }
    void reset() noexcept {
        storage_.reset();
        handle_ = 0;
    }

  private:
    DeviceMemory storage_;
    OptixTraversableHandle handle_ = 0;
};

// Either a GAS of custom-primitive boxes, bare or under one identity instance, or the GAS of the
// unit box under one instance per primitive [Wal20].
class BoxAccel {
  public:
    // Takes n boxes (OptixAabbs) in device memory and frees them once the GAS is built.
    void build(CSKDeviceImpl* d, DeviceMemory boxes, uint32_t n, MapDesc const& desc);
    // unit_box builds the GAS over [-1, 1]^3. instances then builds the IAS over n OptixInstances
    // in device memory and frees them once the IAS is built.
    OptixTraversableHandle unit_box(CSKDeviceImpl* d, MapDesc const& desc);
    void instances(CSKDeviceImpl* d, DeviceMemory records, uint32_t n, MapDesc const& desc);
    OptixTraversableHandle handle() const { return ias_.handle() ? ias_.handle() : gas_.handle(); }
    OptixTraversableHandle gas() const { return gas_.handle(); }
    void reset() noexcept {
        ias_.reset();
        gas_.reset();
    }

  private:
    void box_gas(CSKDeviceImpl* d, DeviceMemory const& boxes, uint32_t n, MapDesc const& desc);

    Accel gas_, ias_;
};

// What a GPU photon or beam map holds: the arrays of a CPU map on the device and, unless the
// desc's accel is NONE, the BoxAccel over the boxes of the items.
struct GpuMap {
    // photon_boxes (gpu_kernels.h). Null if the desc's accel is NONE.
    using Boxes = int (*)(void const* items, uint32_t n, Box* boxes, void* stream);

    // With an accel, throws CSK_ERROR_CAPACITY if n is more than an OptiX GAS holds.
    static void check_capacity(Gpu const& g, MapDesc const& desc, char const* what,
                               char const* item, uint32_t n);
    // The map is empty on entry. Copies n items of item_bytes, the records and the times (if
    // any), then calls build. On a Failure, which names `what` and `item`, the map is left empty.
    void upload(CSKDeviceImpl* d, MapDesc const& desc, char const* what, char const* item,
                void const* from, std::size_t item_bytes, void const* records_from,
                uint32_t record_bytes, void const* times_from, uint32_t n, Boxes boxes);
    // Builds the accel over the boxes that `boxes` makes of the n items held, then waits for the
    // stream if n > 0. Throws a Failure that names `what`; the caller then resets the map.
    void build(CSKDeviceImpl* d, MapDesc const& desc, char const* what, uint32_t n, Boxes boxes);
    void reset() noexcept {
        accel.reset();
        items.reset();
        records.reset();
        times.reset();
    }

    DeviceMemory items, records, times;
    BoxAccel accel;
};

} // namespace detail
CSK_NAMESPACE_END

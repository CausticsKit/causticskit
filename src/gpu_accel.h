// OptiX acceleration structures (OptiX Programming Guide 5), built through the host's OptiX
// table on the device's context and stream, in memory charged to the device.
#pragma once

#include <cstdint>
#include <cuda.h>
#include <optix_function_table.h>

#include "gpu_device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// A GPU map's desc: its structure's fields, and a beam map's.
struct MapDesc : CSKGpuAccelDesc {
    CSKBuildQuality build_quality;
    uint32_t np;
    CSKPixelFootprint pixel_footprint;
};

// A failed OptiX call as a Failure naming it and its result (CSK_ERROR_DEVICE).
void check_optix(OptixFunctionTable const& t, OptixResult r, char const* call);

// One GAS, or one IAS over instance inputs, compacted into a second allocation where that is
// smaller (OptiX Programming Guide 5.9).
class Accel {
  public:
    // Frees the old structure first; compacts where `flags` allow it. Waits for the build;
    // throws a Failure.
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

// Custom primitives' boxes in a GAS under one identity instance, or the bare GAS (the
// instance's offset and mask and the GAS's flags the desc's).
class BoxAccel {
  public:
    // Takes n boxes (OptixAabbs) in device memory, freed once the GAS is built.
    void build(CSKDeviceImpl* d, DeviceMemory boxes, uint32_t n, MapDesc const& desc);
    OptixTraversableHandle handle() const { return ias_.handle() ? ias_.handle() : gas_.handle(); }
    OptixTraversableHandle gas() const { return gas_.handle(); }
    void reset() noexcept {
        ias_.reset();
        gas_.reset();
    }

  private:
    Accel gas_, ias_;
};

// What a GPU photon or beam map holds (plan-m3 2.3-2.5): a CPU map's arrays on the device and,
// unless the desc's accel is NONE, the BoxAccel over their items' boxes.
struct GpuMap {
    // photon_boxes (gpu_kernels.h); null where the desc's accel is NONE
    using Boxes = int (*)(void const* items, uint32_t n, Box* boxes, void* stream);

    // Refuses, with an accel, more items than OptiX's GAS holds (critic G15): CSK_ERROR_CAPACITY,
    // `what` (the entry point) and `item` naming them.
    static void check_capacity(Gpu const& g, MapDesc const& desc, char const* what,
                               char const* item, uint32_t n);
    // Empty on entry: copies n items of item_bytes, their records and their times (if any),
    // then build. Throws a Failure, `what` and `item` naming it, and is left empty.
    void upload(CSKDeviceImpl* d, MapDesc const& desc, char const* what, char const* item,
                void const* from, std::size_t item_bytes, void const* records_from,
                uint32_t record_bytes, void const* times_from, uint32_t n, Boxes boxes);
    // Over the n items it holds: the accel over the boxes `boxes` makes, then waits if n > 0.
    // Throws a Failure, `what` naming it; the caller resets.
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

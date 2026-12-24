// The beam slots of a wave on a GPU device and the store that they are compacted into. Appends
// carry a key and are sorted once per wave into the order of a CPU tracer. The slots and the
// store grow as needed.
#pragma once

#include <causticskit/causticskit.h>

#include <cstdint>

#include "gpu_device.h"
#include "gpu_store.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuBeamDeposits final : CSKBeamDepositsImpl {
    // `desc` was checked by cskNewBeamDeposits and has its capacity resolved. Throws a Failure.
    GpuBeamDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& desc);

    // Each throws a Failure.
    void compact();
    bool download(Pass& pass, uint32_t block);
    void clear() override;
    int64_t count() const noexcept override { return count_; }
    int64_t capacity() const noexcept override { return capacity_; }
    bool failed() const noexcept override { return false; }
    CSKDepositsDesc const& desc() const noexcept override { return desc_; }
    // Called after a device build over the store. The arrays are kept for the next compact.
    void empty() noexcept { count_ = 0; }
    CSKGpuBeamSlots slots() const;
    CSKGpuBeamArrays arrays() const;

    CSKDepositsDesc const desc_;

  private:
    // The slots of a wave (beams and keys), and the arrays and scratch of the sort and select.
    struct Slots {
        StoreArrays beams;
        DeviceMemory keys, sorted, iota, order, index, scratch;
        uint32_t n = 0;
    };
    void allocate(StoreArrays& a, uint64_t n, char const* what);
    Slots make_slots(uint32_t n);
    void grow_store(uint64_t n);

    Slots slots_;
    StoreArrays store_;
    DeviceMemory count_word_;
    uint32_t capacity_ = 0; // of the store
    uint32_t count_ = 0;
    OverwriteBuffer<unsigned char> staging_; // host memory, charged to the parent device
};

} // namespace detail
CSK_NAMESPACE_END

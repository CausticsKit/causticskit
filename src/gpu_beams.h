// A wave's beam slots on a GPU device and the store they are compacted into (oc-work plan-gm D1,
// D2): keyed appends, sorted once a wave into the CPU tracer's order, each part grown as it needs.
#pragma once

#include <causticskit/causticskit.h>

#include <cstdint>

#include "gpu_device.h"
#include "gpu_store.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuBeamDeposits final : CSKBeamDepositsImpl {
    // desc as cskNewBeamDeposits checked it, its capacity resolved; throws a Failure.
    GpuBeamDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& desc);

    // Each throws a Failure.
    void compact();
    bool download(Pass& pass, uint32_t block);
    void clear() override;
    int64_t count() const noexcept override { return count_; }
    int64_t capacity() const noexcept override { return capacity_; }
    bool failed() const noexcept override { return false; }
    CSKDepositsDesc const& desc() const noexcept override { return desc_; }
    // After a device build over the store: empty, its arrays kept for the next compact.
    void empty() noexcept { count_ = 0; }
    CSKGpuBeamSlots slots() const;
    CSKGpuBeamArrays arrays() const;

    CSKDepositsDesc const desc_;

  private:
    // A wave's slots: its beams and their keys, and the sort's and the select's arrays and
    // scratch.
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
    uint32_t capacity_ = 0; // the store's
    uint32_t count_ = 0;
    OverwriteBuffer<unsigned char> staging_; // the parent's (critic G15)
};

} // namespace detail
CSK_NAMESPACE_END

// A wave's beam slots on a GPU device and the store they are compacted into (oc-work plan-gm D1,
// D2): keyed appends, sorted once a wave into the CPU tracer's order, each part grown as it needs.
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <cstdint>

#include "../pass.h"
#include "device.h"
#include "store.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuBeamsImpl : csk::detail::Object {
    // desc as cskNewGpuBeams checked it, its capacity resolved; throws a Failure.
    CSKGpuBeamsImpl(CSKDeviceImpl* d, CSKGpuBeamsDesc const& desc);

    // Each throws a Failure; cskGpuBeamsCompact, Download and Clear say what they do.
    void compact();
    bool download(CSKPassImpl& pass, uint32_t block);
    void clear();
    // After a device build over the store: empty, its arrays kept for the next compact.
    void empty() noexcept { count_ = 0; }
    CSKGpuBeamSlots slots() const;
    CSKGpuBeamArrays arrays() const;

    CSKGpuBeamsDesc const desc;

  private:
    // A wave's slots: its beams and their keys, and the sort's and the select's arrays and
    // scratch.
    struct Slots {
        csk::detail::StoreArrays beams;
        csk::detail::DeviceMemory keys, sorted, iota, order, index, scratch;
        uint32_t n = 0;
    };
    void allocate(csk::detail::StoreArrays& a, uint64_t n, char const* what);
    Slots make_slots(uint32_t n);
    void grow_store(uint64_t n);

    Slots slots_;
    csk::detail::StoreArrays store_;
    csk::detail::DeviceMemory count_word_;
    uint32_t capacity_ = 0; // the store's
    uint32_t count_ = 0;
    csk::detail::OverwriteBuffer<unsigned char> staging_; // the parent's (critic G15)
};

CSK_API_NAMESPACE_END

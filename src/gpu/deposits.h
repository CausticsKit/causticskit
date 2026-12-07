// A wave's deposit slots on a GPU device and the store they are compacted into (oc-work plan-m3
// 2.3 Deposits): mr-sanders' photon stage, its compaction and download (gpu/path_pool.cpp:
// 526-536, 781-791, 865-880 at e081502).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <cstdint>

#include "../pass.h"
#include "device.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuDepositsImpl : csk::detail::Object {
    // desc as cskNewGpuDeposits checked it, its capacity resolved; throws a Failure.
    CSKGpuDepositsImpl(CSKDeviceImpl* d, CSKGpuDepositsDesc const& desc);

    // Each throws a Failure; cskGpuDepositsCompact, Download and Clear say what they do.
    void compact(uint32_t count);
    bool download(CSKPassImpl& pass, uint32_t block);
    void clear();
    // A device build's (critic G17): the store's nodes and records moved into `nodes` and
    // `records`, leaving it empty and without arrays, which the next compact allocates.
    void take(csk::detail::DeviceMemory& nodes, csk::detail::DeviceMemory& records);
    CSKGpuDepositSlots slots() const;
    CSKGpuDepositArrays arrays() const;

    CSKGpuDepositsDesc const desc;

  private:
    struct Arrays {
        csk::detail::DeviceMemory nodes, records, times;
    };
    // One buffer an array, as a GPU map holds them, so a device-only build can take the store's
    // (critic G17).
    void allocate(Arrays& a, uint64_t n, char const* what);
    csk::detail::DepositArrays view(Arrays const& a) const;
    void check_failed() const;

    Arrays slots_, store_;
    csk::detail::DeviceMemory stored_;
    csk::detail::DeviceMemory index_; // the select's kept slots, then their count
    csk::detail::DeviceMemory scratch_;
    uint32_t count_ = 0; // the store's
    bool failed_ = false;
    csk::detail::OverwriteBuffer<unsigned char> staging_; // the parent's (critic G15)
};

CSK_API_NAMESPACE_END

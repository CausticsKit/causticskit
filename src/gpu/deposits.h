// A wave's deposit slots on a GPU device and the store they are compacted into (oc-work plan-m3
// 2.3 Deposits): mr-sanders' photon stage, its compaction and download (gpu/path_pool.cpp:
// 526-536, 781-791, 865-880 at e081502).
#pragma once

#include <opencaustics/opencaustics_gpu.h>

#include <cstdint>

#include "../pass.h"
#include "device.h"

OC_API_NAMESPACE_BEGIN

struct OCGpuDepositsImpl : oc::detail::Object {
    // desc as ocNewGpuDeposits checked it, its capacity resolved; throws a Failure.
    OCGpuDepositsImpl(OCDeviceImpl* d, OCGpuDepositsDesc const& desc);

    // Each throws a Failure; ocGpuDepositsCompact, Download and Clear say what they do.
    void compact(uint32_t count);
    bool download(OCPassImpl& pass, uint32_t block);
    void clear();
    // A device build's (critic G17): the store's nodes and records moved into `nodes` and
    // `records`, leaving it empty and without arrays, which the next compact allocates.
    void take(oc::detail::DeviceMemory& nodes, oc::detail::DeviceMemory& records);
    OCGpuDepositSlots slots() const;
    OCGpuDepositArrays arrays() const;

    OCGpuDepositsDesc const desc;

  private:
    struct Arrays {
        oc::detail::DeviceMemory nodes, records, times;
    };
    // One buffer an array, as a GPU map holds them, so a device-only build can take the store's
    // (critic G17).
    void allocate(Arrays& a, uint64_t n, char const* what);
    oc::detail::DepositArrays view(Arrays const& a) const;
    void check_failed() const;

    Arrays slots_, store_;
    oc::detail::DeviceMemory stored_;
    oc::detail::DeviceMemory index_; // the select's kept slots, then their count
    oc::detail::DeviceMemory scratch_;
    uint32_t count_ = 0; // the store's
    bool failed_ = false;
    oc::detail::OverwriteBuffer<unsigned char> staging_; // the parent's (critic G15)
};

OC_API_NAMESPACE_END

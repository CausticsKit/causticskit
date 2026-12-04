// A CPU guide's copy on a GPU device (oc-work plan-m3 2.3 Guide): the emission arrays
// guide::sample and aim read, and the feedback tables guide::credit adds to, which mr-sanders
// allocates, drains and clears in its path pool (path_pool.cpp:146-147, 885-899, 1870-1877).
#pragma once

#include <cstdint>

#include "../guiding.h"
#include "device.h"

OC_API_NAMESPACE_BEGIN

struct OCGpuGuideImpl : oc::detail::Object {
    explicit OCGpuGuideImpl(OCDeviceImpl* d) : Object(d), staging_(d->gpu->parent) {}

    // Each throws a Failure; ocGpuGuideUpload, Collect and Discard say what they do.
    void upload(OCGuideImpl const& cpu, uint32_t parts);
    void collect(OCGuideImpl& cpu, uint32_t channels);
    void discard();
    OCGuideData data() const;

  private:
    OCGuideData emission_data_{}; // device pointers; no feedback
    oc::detail::DeviceMemory emission_;
    // Surface's n cells, then beam's, on the device and in the host's copy.
    uint32_t n_ = 0;
    oc::detail::DeviceMemory feedback_;
    oc::detail::Buffer<uint64_t> staging_; // the parent's, which accounts for it (critic G15)
};

OC_API_NAMESPACE_END

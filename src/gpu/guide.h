// A CPU guide's copy on a GPU device (oc-work plan-m3 2.3 Guide): the emission arrays
// guide::sample and aim read, and the feedback tables guide::credit adds to, which mr-sanders
// allocates, drains and clears in its path pool (path_pool.cpp:146-147, 885-899, 1870-1877);
// and, for a guide that learns on the device, its visibility.
#pragma once

#include <cstdint>

#include "../guiding.h"
#include "device.h"
#include "kernels.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuGuideImpl : csk::detail::Object {
    explicit CSKGpuGuideImpl(CSKDeviceImpl* d) : Object(d), staging_(d->gpu->parent) {}

    // Each throws a Failure; cskGpuGuideUpload, Collect and Discard say what they do.
    void upload(CSKGuideImpl const& cpu, uint32_t parts);
    void collect(CSKGuideImpl& cpu, uint32_t channels);
    void discard();
    void update(uint32_t pass);
    CSKGuideData data() const;

  private:
    // The fold over the emission, the visibility and the feedback tables.
    csk::detail::GuideFold fold() const;

    CSKGuideData emission_data_{}; // device pointers; no feedback
    csk::detail::DeviceMemory emission_;
    // The emission's visibility, each channel's, then the fold's sums, integral and scratch.
    csk::detail::DeviceMemory visibility_;
    std::size_t scratch_bytes_ = 0;
    // Surface's n cells, then beam's, on the device and in the host's copy.
    uint32_t n_ = 0;
    csk::detail::DeviceMemory feedback_;
    csk::detail::Buffer<uint64_t> staging_; // the parent's, which accounts for it (critic G15)
};

CSK_API_NAMESPACE_END

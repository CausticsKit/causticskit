// A CPU guide's copy on a GPU device (oc-work plan-m3 2.3 Guide), or one built there
// (cskGpuGuideBuild): the emission arrays guide::sample and aim read, the feedback tables
// guide::credit adds to and, for a guide that learns on the device, its visibility.
#pragma once

#include <cstdint>

#include "../guiding.h"
#include "device.h"
#include "kernels.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuGuideImpl : csk::detail::Object {
    explicit CSKGpuGuideImpl(CSKDeviceImpl* d) : Object(d), staging_(d->gpu->parent) {}

    // Each throws a Failure; the cskGpuGuide calls say what they do.
    void upload(CSKGuideImpl const& cpu, uint32_t parts);
    void build(CSKGuideDesc const& desc);
    void collect(CSKGuideImpl& cpu, uint32_t channels);
    void discard();
    void update(uint32_t pass);
    void reset();
    CSKGuideData data() const;
    // Empties the copy: cskGpuGuideBuild's first step.
    void clear() noexcept;

  private:
    // Allocates the emission and queues its copy; d's arrays become the copy's, a null one (the
    // table) only allocated.
    void copy_emission(CSKGuideData& d);
    void allocate_feedback(uint32_t n); // zeroed
    void allocate_visibility(CSKGuideData const& h);
    // The fold over the emission, the visibility and the feedback tables.
    csk::detail::GuideFold fold() const;
    // Folds at t, the visibility and feedback zeroed first if `zero`; a new generation. A failure
    // leaves the copy without emission and visibility.
    void fold_table(float t, bool zero);
    void check_foldable(char const* what) const;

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

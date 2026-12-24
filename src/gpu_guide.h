// A guide on a GPU device, copied from a CPU guide or built on the device: the emission arrays,
// the feedback tables that guide::credit adds to, and the visibility that learning needs.
#pragma once

#include <cstdint>

#include "gpu_device.h"
#include "gpu_kernels.h"
#include "guiding.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuGuide final : CSKGuideImpl {
    explicit GpuGuide(CSKDeviceImpl* d) : CSKGuideImpl(d), staging_(d->gpu->parent) {}

    void clear() noexcept override;
    void build(CSKGuideDesc const& desc) override;
    void update(uint32_t pass) override;
    void reset() override;
    CSKGuideData data() const override;
    void upload(CpuGuide const& cpu, uint32_t parts);
    void collect(CpuGuide& cpu, uint32_t channels);
    void discard();

  private:
    // Allocates the emission and queues its copy. The arrays of d become those of the copy. A
    // null array of d (the table) is allocated but not copied.
    void copy_emission(CSKGuideData& d);
    void allocate_feedback(uint32_t n); // zeroed
    void allocate_visibility(CSKGuideData const& h);
    // The fold's arguments: the emission, the visibility and the feedback tables.
    GuideFold fold() const;
    // Folds at t and sets a new generation. With `zero`, the visibility and feedback are zeroed
    // first. A failure leaves the guide without emission and visibility.
    void fold_table(float t, bool zero);
    void check_foldable(char const* what) const;

    CSKGuideData emission_data_{}; // device pointers; no feedback
    DeviceMemory emission_;
    // The visibility per channel, then the sums, integral and scratch of the fold.
    DeviceMemory visibility_;
    std::size_t scratch_bytes_ = 0;
    // n cells of the Surface channel, then n of the Beam channel, also in the host copy.
    uint32_t n_ = 0;
    DeviceMemory feedback_;
    Buffer<uint64_t> staging_; // host memory, charged to the parent device
};

} // namespace detail
CSK_NAMESPACE_END

// A guide on a GPU device, a CPU guide's copy or built there: the emission arrays guide::sample
// and aim read, the feedback tables guide::credit adds to and, to learn there, its visibility.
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
    void upload(CpuGuide const& cpu, uint32_t parts) override;
    void collect(CpuGuide& cpu, uint32_t channels) override;
    void discard() override;

  private:
    // Allocates the emission and queues its copy; d's arrays become the copy's, a null one (the
    // table) only allocated.
    void copy_emission(CSKGuideData& d);
    void allocate_feedback(uint32_t n); // zeroed
    void allocate_visibility(CSKGuideData const& h);
    // The fold over the emission, the visibility and the feedback tables.
    GuideFold fold() const;
    // Folds at t, the visibility and feedback zeroed first if `zero`; a new generation. A failure
    // leaves the copy without emission and visibility.
    void fold_table(float t, bool zero);
    void check_foldable(char const* what) const;

    CSKGuideData emission_data_{}; // device pointers; no feedback
    DeviceMemory emission_;
    // The emission's visibility, each channel's, then the fold's sums, integral and scratch.
    DeviceMemory visibility_;
    std::size_t scratch_bytes_ = 0;
    // Surface's n cells, then beam's, on the device and in the host's copy.
    uint32_t n_ = 0;
    DeviceMemory feedback_;
    Buffer<uint64_t> staging_; // the parent's, which accounts for it (critic G15)
};

} // namespace detail
CSK_NAMESPACE_END

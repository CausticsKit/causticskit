// The deposit slots of a wave on a GPU device, their store, and the download of the store.
#pragma once

#include <causticskit/causticskit.h>

#include <atomic>
#include <cstdint>
#include <optional>

#include "gpu_device.h"
#include "gpu_store.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuPhotonDeposits final : CSKPhotonDepositsImpl {
    // `desc` was checked by cskNewPhotonDeposits and has its capacity resolved. Throws a Failure.
    GpuPhotonDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& desc);

    // Each throws a Failure. compact instead returns false while a run would retry the range,
    // or if the store has already failed.
    bool compact(uint32_t count);
    bool download(Pass& pass, uint32_t block);
    void clear() override;
    int64_t count() const noexcept override { return count_; }
    int64_t capacity() const noexcept override { return desc_.capacity; }
    bool failed() const noexcept override { return failure_.has_value(); }
    CSKDepositsDesc const& desc() const noexcept override { return desc_; }
    // Called after a device build over the store. The arrays are kept for the next compact.
    void empty() noexcept { count_ = 0; }
    CSKGpuPhotonSlots slots() const;
    CSKGpuPhotonArrays arrays() const;
    // For a build, as Pass::take: if the store has failed, clears it and throws the failure.
    void take_failure();

    CSKDepositsDesc const desc_;
    // The photons per build in cskPhotonMapRunPasses, halved by its retries, and whether the
    // host is tracing a range that the run would retry (as in Pass).
    uint64_t run_photons = UINT64_MAX;
    std::atomic<bool> retrying{false};

  private:
    DepositArrays view(StoreArrays const& a) const;
    void check_failed() const;
    bool fail(Failure const& f);

    StoreArrays slots_, store_;
    DeviceMemory stored_;
    DeviceMemory index_; // the slots that the select kept, then their count
    DeviceMemory scratch_;
    uint32_t count_ = 0; // deposits in the store
    std::optional<Failure> failure_;
    OverwriteBuffer<unsigned char> staging_; // host memory, charged to the parent device
};

} // namespace detail
CSK_NAMESPACE_END

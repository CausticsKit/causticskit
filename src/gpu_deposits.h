// A wave's deposit slots on a GPU device, the store they are compacted into and its download.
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
    // desc as cskNewPhotonDeposits checked it, its capacity resolved; throws a Failure.
    GpuPhotonDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& desc);

    // Each throws a Failure, but for compact's false while a run retries its range or the
    // store has failed.
    bool compact(uint32_t count);
    bool download(Pass& pass, uint32_t block);
    void clear() override;
    int64_t count() const noexcept override { return count_; }
    int64_t capacity() const noexcept override { return desc_.capacity; }
    bool failed() const noexcept override { return failure_.has_value(); }
    CSKDepositsDesc const& desc() const noexcept override { return desc_; }
    // After a device build over the store: empty, its arrays kept for the next compact.
    void empty() noexcept { count_ = 0; }
    CSKGpuPhotonSlots slots() const;
    CSKGpuPhotonArrays arrays() const;
    // A build's, as Pass::take: a failed store's failure, thrown after clearing the store.
    void take_failure();

    CSKDepositsDesc const desc_;
    // The host's photons per build in cskPhotonMapRunPasses, halved by its retries, and
    // whether it traces a range it would retry (Pass's).
    uint64_t run_photons = UINT64_MAX;
    std::atomic<bool> retrying{false};

  private:
    DepositArrays view(StoreArrays const& a) const;
    void check_failed() const;
    bool fail(Failure const& f);

    StoreArrays slots_, store_;
    DeviceMemory stored_;
    DeviceMemory index_; // the select's kept slots, then their count
    DeviceMemory scratch_;
    uint32_t count_ = 0; // the store's
    std::optional<Failure> failure_;
    OverwriteBuffer<unsigned char> staging_; // the parent's
};

} // namespace detail
CSK_NAMESPACE_END

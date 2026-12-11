// A wave's deposit slots and their store, which each wave is compacted into (gpu_deposits.cu) and
// which keeps its deposits until a Download, so a host may also compact several waves and use
// them on the device.
#include "gpu_deposits.h"

#include <cuda_runtime_api.h>
#include <new>
#include <string>

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

// Made at load, so a store fails on a refused allocation without allocating.
Failure const kOutOfMemory(CSK_ERROR_OUT_OF_MEMORY, "GPU deposits: out of memory");

} // namespace

GpuPhotonDeposits::GpuPhotonDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& dd)
    : CSKPhotonDepositsImpl(d), desc_(dd), staging_(d->gpu->parent) {
    Gpu const& g = *d->gpu;
    Scope const s(g);
    slots_.allocate(device, desc_.slots, sizeof(csk::PhotonNode), desc_.record_bytes, desc_.timed,
                    "GPU deposit slots");
    stored_.allocate(device, desc_.slots, kStoreAlign, "GPU deposit slots");
    index_.allocate(device, product(uint64_t{desc_.slots} + 1, sizeof(uint32_t)), kStoreAlign,
                    "GPU deposit slots");
    std::size_t bytes = 0;
    check_cuda(select_deposits_bytes(desc_.slots, bytes), "cub::DeviceSelect::If");
    scratch_.allocate(device, bytes, kStoreAlign, "GPU deposit slots' select");
    store_.allocate(device, static_cast<uint64_t>(desc_.capacity), sizeof(csk::PhotonNode),
                    desc_.record_bytes, desc_.timed, "a GPU deposits' store");
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc_.slots, stream(g)), "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

DepositArrays GpuPhotonDeposits::view(StoreArrays const& a) const {
    DepositArrays v = a.view();
    v.stored = static_cast<uint8_t*>(stored_.get());
    return v;
}

void GpuPhotonDeposits::check_failed() const {
    if (failure_)
        throw *failure_;
}

void GpuPhotonDeposits::take_failure() {
    if (!failure_)
        return;
    Failure const f = *failure_;
    clear();
    throw f;
}

// As Pass::fail: the store keeps its first failure, which a build over it throws, and
// reports it once, unless a run would retry the range, whose failure is the run's to report.
bool GpuPhotonDeposits::fail(Failure const& f) {
    failure_ = f;
    if (retrying.load(std::memory_order_relaxed))
        return false;
    throw f;
}

bool GpuPhotonDeposits::compact(uint32_t count) {
    if (count > desc_.slots)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskPhotonDepositsCompact: count past the slots");
    if (failure_)
        return false;
    if (count == 0)
        return true;
    Gpu const& g = *device->gpu;
    Scope const s(g); // a CUDA error pending refuses the call, the store as it was
    try {
        // CUB's scratch, asked of the current device at every call (CUB device_wide.rst).
        std::size_t bytes = 0;
        check_cuda(select_deposits_bytes(count, bytes), "cub::DeviceSelect::If");
        if (bytes > scratch_.bytes())
            scratch_.allocate(device, bytes, kStoreAlign, "GPU deposit slots' select");
        auto* const index = static_cast<uint32_t*>(index_.get());
        check_cuda(select_deposits(view(slots_), count, scratch_.get(), scratch_.bytes(), index,
                                   index + desc_.slots, stream(g)),
                   "cub::DeviceSelect::If");
        check_cuda(cudaMemsetAsync(stored_.get(), 0, count, stream(g)), "cudaMemsetAsync");
        uint32_t kept = 0;
        read_back(device, &kept, index + desc_.slots, sizeof(kept));
        if (kept > desc_.capacity - count_)
            throw Failure(CSK_ERROR_CAPACITY, "GPU deposits: the store outgrew its capacity of " +
                                                  std::to_string(desc_.capacity) + " deposits");
        if (kept) {
            check_cuda(gather_deposits(view(slots_), false, index, kept, view(store_), count_,
                                       desc_.record_bytes, stream(g)),
                       "a GPU deposits' gather");
            check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
        }
        count_ += kept;
        return true;
    } catch (Failure const& f) {
        drain(device);
        return fail(f);
    } catch (std::bad_alloc const&) {
        drain(device);
        return fail(kOutOfMemory);
    }
}

bool GpuPhotonDeposits::download(Pass& pass, uint32_t block) {
    check_failed();
    return store_.download(device, staging_, count_, sizeof(csk::PhotonNode), desc_.record_bytes,
                           desc_.timed, pass, block, "a GPU deposits' download, on the host");
}

void GpuPhotonDeposits::clear() {
    Gpu const& g = *device->gpu;
    Scope const s(g);
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc_.slots, stream(g)), "cudaMemsetAsync");
    count_ = 0;
    failure_.reset();
}

CSKGpuPhotonSlots GpuPhotonDeposits::slots() const {
    DepositArrays const v = view(slots_);
    return {reinterpret_cast<CSKPhotonHeader*>(v.headers), v.records,
            reinterpret_cast<CSKPhotonTime*>(v.times), v.stored, desc_.slots};
}

CSKGpuPhotonArrays GpuPhotonDeposits::arrays() const {
    check_failed();
    DepositArrays const v = view(store_);
    return {sizeof(CSKGpuPhotonArrays),
            reinterpret_cast<CSKPhotonHeader const*>(v.headers),
            v.records,
            reinterpret_cast<CSKPhotonTime const*>(v.times),
            count_,
            desc_.record_bytes};
}

} // namespace detail
CSK_NAMESPACE_END

// A wave's deposit slots and their store. mr-sanders compacts each wave into a kept buffer of the
// slots' size, reads its count and photons back and pushes them into the wave's block
// (gpu/path_pool.cpp:865-880 at e081502). The store is that buffer, which keeps its deposits
// until a Download, so a host may also compact several waves and use them on the device.
#include "deposits.h"

#include <cuda_runtime_api.h>
#include <new>
#include <string>

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::detail::check_cuda;
using csk::detail::Failure;
using csk::detail::kStoreAlign;
using csk::detail::product;
using csk::detail::stream;

// Made at load, so a store fails on a refused allocation without allocating.
Failure const kOutOfMemory(CSK_ERROR_OUT_OF_MEMORY, "GPU deposits: out of memory");

} // namespace

CSKGpuDepositsImpl::CSKGpuDepositsImpl(CSKDeviceImpl* d, CSKGpuDepositsDesc const& dd)
    : Object(d), desc(dd), staging_(d->gpu->parent) {
    csk::detail::Gpu const& g = *d->gpu;
    csk::detail::Scope const s(g);
    slots_.allocate(device, desc.slots, sizeof(csk::PhotonNode), desc.record_bytes, desc.timed,
                    "GPU deposit slots");
    stored_.allocate(device, desc.slots, kStoreAlign, "GPU deposit slots");
    index_.allocate(device, product(uint64_t{desc.slots} + 1, sizeof(uint32_t)), kStoreAlign,
                    "GPU deposit slots");
    std::size_t bytes = 0;
    check_cuda(csk::detail::select_deposits_bytes(desc.slots, bytes), "cub::DeviceSelect::If");
    scratch_.allocate(device, bytes, kStoreAlign, "GPU deposit slots' select");
    store_.allocate(device, desc.capacity, sizeof(csk::PhotonNode), desc.record_bytes, desc.timed,
                    "a GPU deposits' store");
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

csk::detail::DepositArrays CSKGpuDepositsImpl::view(csk::detail::StoreArrays const& a) const {
    csk::detail::DepositArrays v = a.view();
    v.stored = static_cast<uint8_t*>(stored_.get());
    return v;
}

void CSKGpuDepositsImpl::check_failed() const {
    if (failure_)
        throw *failure_;
}

// As CSKPassImpl::fail: the store keeps its first failure, which a build over it throws, and
// reports it once, unless a run would retry the range, whose failure is the run's to report.
bool CSKGpuDepositsImpl::fail(Failure const& f) {
    failure_ = f;
    if (retrying.load(std::memory_order_relaxed))
        return false;
    throw f;
}

bool CSKGpuDepositsImpl::compact(uint32_t count) {
    if (failure_)
        return false;
    if (count == 0)
        return true;
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g); // a CUDA error pending refuses the call, the store as it was
    try {
        // CUB's scratch, asked of the current device at every call (CUB device_wide.rst).
        std::size_t bytes = 0;
        check_cuda(csk::detail::select_deposits_bytes(count, bytes), "cub::DeviceSelect::If");
        if (bytes > scratch_.bytes())
            scratch_.allocate(device, bytes, kStoreAlign, "GPU deposit slots' select");
        auto* const index = static_cast<uint32_t*>(index_.get());
        check_cuda(csk::detail::select_deposits(view(slots_), count, scratch_.get(),
                                                scratch_.bytes(), index, index + desc.slots,
                                                stream(g)),
                   "cub::DeviceSelect::If");
        check_cuda(cudaMemsetAsync(stored_.get(), 0, count, stream(g)), "cudaMemsetAsync");
        uint32_t kept = 0;
        csk::detail::read_back(device, &kept, index + desc.slots, sizeof(kept));
        if (kept > desc.capacity - count_)
            throw Failure(CSK_ERROR_CAPACITY, "GPU deposits: the store outgrew its capacity of " +
                                                  std::to_string(desc.capacity) + " deposits");
        if (kept) {
            check_cuda(csk::detail::gather_deposits(view(slots_), false, index, kept, view(store_),
                                                    count_, desc.record_bytes, stream(g)),
                       "a GPU deposits' gather");
            check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
        }
        count_ += kept;
        return true;
    } catch (Failure const& f) {
        csk::detail::drain(device);
        return fail(f);
    } catch (std::bad_alloc const&) {
        csk::detail::drain(device);
        return fail(kOutOfMemory);
    }
}

bool CSKGpuDepositsImpl::download(CSKPassImpl& pass, uint32_t block) {
    check_failed();
    return store_.download(device, staging_, count_, sizeof(csk::PhotonNode), desc.record_bytes,
                           desc.timed, pass, block, "a GPU deposits' download, on the host");
}

void CSKGpuDepositsImpl::clear() {
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    count_ = 0;
    failure_.reset();
}

CSKGpuDepositSlots CSKGpuDepositsImpl::slots() const {
    csk::detail::DepositArrays const v = view(slots_);
    return {reinterpret_cast<CSKPhotonHeader*>(v.headers), v.records,
            reinterpret_cast<CSKPhotonTime*>(v.times), v.stored, desc.slots};
}

CSKGpuDepositArrays CSKGpuDepositsImpl::arrays() const {
    check_failed();
    csk::detail::DepositArrays const v = view(store_);
    return {sizeof(CSKGpuDepositArrays),
            reinterpret_cast<CSKPhotonHeader const*>(v.headers),
            v.records,
            reinterpret_cast<CSKPhotonTime const*>(v.times),
            count_,
            desc.record_bytes};
}

CSK_API_NAMESPACE_END

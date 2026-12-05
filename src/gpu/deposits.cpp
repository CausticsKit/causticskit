// A wave's deposit slots and their store. mr-sanders compacts each wave into a kept buffer of the
// slots' size, reads its count and photons back and pushes them into the wave's block
// (gpu/path_pool.cpp:865-880 at e081502). The store is that buffer, which keeps its deposits
// until a Download, so a host may also compact several waves and use them on the device.
#include "deposits.h"

#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <utility>

OC_API_NAMESPACE_BEGIN

namespace {

using oc::detail::check_cuda;
using oc::detail::Failure;

cudaStream_t stream(oc::detail::Gpu const& g) {
    return static_cast<cudaStream_t>(g.desc.stream);
}

std::size_t product(uint64_t n, uint64_t bytes) {
    if (bytes && n > std::numeric_limits<std::size_t>::max() / bytes)
        throw Failure(OC_ERROR_OUT_OF_MEMORY, "GPU deposits: too large");
    return static_cast<std::size_t>(n * bytes);
}

// Every array at max_align_t's 16 B, a record's most (is_record).
constexpr std::size_t kAlign = 16;

} // namespace

OCGpuDepositsImpl::OCGpuDepositsImpl(OCDeviceImpl* d, OCGpuDepositsDesc const& dd)
    : Object(d), desc(dd), staging_(d->gpu->parent) {
    oc::detail::Gpu const& g = *d->gpu;
    oc::detail::Scope const s(g);
    allocate(slots_, desc.slots, "GPU deposit slots");
    stored_.allocate(device, desc.slots, kAlign, "GPU deposit slots");
    index_.allocate(device, product(uint64_t{desc.slots} + 1, sizeof(uint32_t)), kAlign,
                    "GPU deposit slots");
    std::size_t bytes = 0;
    check_cuda(oc::detail::select_deposits_bytes(desc.slots, bytes), "cub::DeviceSelect::If");
    scratch_.allocate(device, bytes, kAlign, "GPU deposit slots' select");
    allocate(store_, desc.capacity, "a GPU deposits' store");
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

void OCGpuDepositsImpl::allocate(Arrays& a, uint64_t n, char const* what) {
    a.nodes.allocate(device, product(n, sizeof(oc::PhotonNode)), kAlign, what);
    a.records.allocate(device, product(n, desc.record_bytes), kAlign, what);
    if (desc.timed)
        a.times.allocate(device, product(n, sizeof(oc::PhotonTime)), kAlign, what);
}

oc::detail::DepositArrays OCGpuDepositsImpl::view(Arrays const& a) const {
    oc::detail::DepositArrays v;
    v.nodes = static_cast<oc::PhotonNode*>(a.nodes.get());
    v.records = static_cast<unsigned char*>(a.records.get());
    v.times = static_cast<oc::PhotonTime*>(a.times.get());
    v.stored = static_cast<uint8_t*>(stored_.get());
    return v;
}

void OCGpuDepositsImpl::check_failed() const {
    if (failed_)
        throw Failure(OC_ERROR_CAPACITY, "GPU deposits: the store outgrew its capacity of " +
                                             std::to_string(desc.capacity) +
                                             " deposits; ocGpuDepositsClear empties it");
}

void OCGpuDepositsImpl::compact(uint32_t count) {
    check_failed();
    if (count == 0)
        return;
    oc::detail::Gpu const& g = *device->gpu;
    oc::detail::Scope const s(g);
    if (!store_.nodes.get()) { // taken by a build
        Arrays a;
        allocate(a, desc.capacity, "a GPU deposits' store");
        store_ = std::move(a);
    }
    // CUB's scratch, asked of the current device at every call (CUB device_wide.rst).
    std::size_t bytes = 0;
    check_cuda(oc::detail::select_deposits_bytes(count, bytes), "cub::DeviceSelect::If");
    if (bytes > scratch_.bytes())
        scratch_.allocate(device, bytes, kAlign, "GPU deposit slots' select");
    auto* const index = static_cast<uint32_t*>(index_.get());
    check_cuda(oc::detail::select_deposits(view(slots_), count, scratch_.get(), scratch_.bytes(),
                                           index, index + desc.slots, stream(g)),
               "cub::DeviceSelect::If");
    check_cuda(cudaMemsetAsync(stored_.get(), 0, count, stream(g)), "cudaMemsetAsync");
    uint32_t kept = 0;
    check_cuda(
        cudaMemcpyAsync(&kept, index + desc.slots, sizeof(kept), cudaMemcpyDeviceToHost, stream(g)),
        "cudaMemcpyAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    if (kept > desc.capacity - count_) {
        failed_ = true;
        check_failed();
    }
    if (kept) {
        check_cuda(oc::detail::gather_deposits(view(slots_), index, kept, view(store_), count_,
                                               desc.record_bytes, stream(g)),
                   "a GPU deposits' gather");
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    }
    count_ += kept;
}

bool OCGpuDepositsImpl::download(OCPassImpl& pass, uint32_t block) {
    check_failed();
    // A failed pass refuses every append until it is taken, so a kept store could only go
    // into another pass: it is dropped, here and where the append fails.
    if (pass.failed()) {
        count_ = 0;
        return false;
    }
    if (count_ == 0)
        return true;
    oc::detail::Gpu const& g = *device->gpu;
    oc::detail::Scope const s(g);
    // ocPassAppend's arrays, one after another: nodes, times, records.
    std::size_t const n = count_, nb = n * sizeof(oc::PhotonNode),
                      tb = desc.timed ? n * sizeof(oc::PhotonTime) : 0,
                      rb = product(n, desc.record_bytes);
    staging_.resize_for_overwrite(nb + tb + rb, "a GPU deposits' download, on the host");
    unsigned char* const h = staging_.data();
    auto const copy = [&](void* to, oc::detail::DeviceMemory const& from, std::size_t size) {
        if (size)
            check_cuda(cudaMemcpyAsync(to, from.get(), size, cudaMemcpyDeviceToHost, stream(g)),
                       "cudaMemcpyAsync");
    };
    copy(h, store_.nodes, nb);
    copy(h + nb, store_.times, tb);
    copy(h + nb + tb, store_.records, rb);
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    return pass.append(block, h, h + nb + tb,
                       tb ? reinterpret_cast<OCPhotonTime const*>(h + nb) : nullptr,
                       std::exchange(count_, 0u));
}

void OCGpuDepositsImpl::clear() {
    oc::detail::Gpu const& g = *device->gpu;
    oc::detail::Scope const s(g);
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    count_ = 0;
    failed_ = false;
}

void OCGpuDepositsImpl::take(oc::detail::DeviceMemory& nodes, oc::detail::DeviceMemory& records) {
    nodes = std::move(store_.nodes);
    records = std::move(store_.records);
    count_ = 0;
}

OCGpuDepositSlots OCGpuDepositsImpl::slots() const {
    oc::detail::DepositArrays const v = view(slots_);
    return {reinterpret_cast<OCPhotonHeader*>(v.nodes), v.records,
            reinterpret_cast<OCPhotonTime*>(v.times), v.stored, desc.slots};
}

OCGpuDepositArrays OCGpuDepositsImpl::arrays() const {
    check_failed();
    oc::detail::DepositArrays const v = view(store_);
    return {sizeof(OCGpuDepositArrays),
            reinterpret_cast<OCPhotonHeader const*>(v.nodes),
            v.records,
            reinterpret_cast<OCPhotonTime const*>(v.times),
            count_,
            desc.record_bytes};
}

OC_API_NAMESPACE_END

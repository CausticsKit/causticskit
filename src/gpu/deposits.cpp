// A wave's deposit slots and their store. mr-sanders compacts each wave into a kept buffer of the
// slots' size, reads its count and photons back and pushes them into the wave's block
// (gpu/path_pool.cpp:865-880 at e081502). The store is that buffer, which keeps its deposits
// until a Download, so a host may also compact several waves and use them on the device.
#include "deposits.h"

#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <utility>

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::detail::check_cuda;
using csk::detail::Failure;

cudaStream_t stream(csk::detail::Gpu const& g) {
    return static_cast<cudaStream_t>(g.desc.stream);
}

std::size_t product(uint64_t n, uint64_t bytes) {
    if (bytes && n > std::numeric_limits<std::size_t>::max() / bytes)
        throw Failure(CSK_ERROR_OUT_OF_MEMORY, "GPU deposits: too large");
    return static_cast<std::size_t>(n * bytes);
}

// Every array at max_align_t's 16 B, a record's most (is_record).
constexpr std::size_t kAlign = 16;

} // namespace

CSKGpuDepositsImpl::CSKGpuDepositsImpl(CSKDeviceImpl* d, CSKGpuDepositsDesc const& dd)
    : Object(d), desc(dd), staging_(d->gpu->parent) {
    csk::detail::Gpu const& g = *d->gpu;
    csk::detail::Scope const s(g);
    allocate(slots_, desc.slots, "GPU deposit slots");
    stored_.allocate(device, desc.slots, kAlign, "GPU deposit slots");
    index_.allocate(device, product(uint64_t{desc.slots} + 1, sizeof(uint32_t)), kAlign,
                    "GPU deposit slots");
    std::size_t bytes = 0;
    check_cuda(csk::detail::select_deposits_bytes(desc.slots, bytes), "cub::DeviceSelect::If");
    scratch_.allocate(device, bytes, kAlign, "GPU deposit slots' select");
    allocate(store_, desc.capacity, "a GPU deposits' store");
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

void CSKGpuDepositsImpl::allocate(Arrays& a, uint64_t n, char const* what) {
    a.nodes.allocate(device, product(n, sizeof(csk::PhotonNode)), kAlign, what);
    a.records.allocate(device, product(n, desc.record_bytes), kAlign, what);
    if (desc.timed)
        a.times.allocate(device, product(n, sizeof(csk::PhotonTime)), kAlign, what);
}

csk::detail::DepositArrays CSKGpuDepositsImpl::view(Arrays const& a) const {
    csk::detail::DepositArrays v;
    v.nodes = static_cast<csk::PhotonNode*>(a.nodes.get());
    v.records = static_cast<unsigned char*>(a.records.get());
    v.times = static_cast<csk::PhotonTime*>(a.times.get());
    v.stored = static_cast<uint8_t*>(stored_.get());
    return v;
}

void CSKGpuDepositsImpl::check_failed() const {
    if (failed_)
        throw Failure(CSK_ERROR_CAPACITY, "GPU deposits: the store outgrew its capacity of " +
                                              std::to_string(desc.capacity) +
                                              " deposits; cskGpuDepositsClear empties it");
}

void CSKGpuDepositsImpl::compact(uint32_t count) {
    check_failed();
    if (count == 0)
        return;
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    if (!store_.nodes.get()) { // taken by a build
        Arrays a;
        allocate(a, desc.capacity, "a GPU deposits' store");
        store_ = std::move(a);
    }
    // CUB's scratch, asked of the current device at every call (CUB device_wide.rst).
    std::size_t bytes = 0;
    check_cuda(csk::detail::select_deposits_bytes(count, bytes), "cub::DeviceSelect::If");
    if (bytes > scratch_.bytes())
        scratch_.allocate(device, bytes, kAlign, "GPU deposit slots' select");
    auto* const index = static_cast<uint32_t*>(index_.get());
    check_cuda(csk::detail::select_deposits(view(slots_), count, scratch_.get(), scratch_.bytes(),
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
        check_cuda(csk::detail::gather_deposits(view(slots_), index, kept, view(store_), count_,
                                                desc.record_bytes, stream(g)),
                   "a GPU deposits' gather");
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    }
    count_ += kept;
}

bool CSKGpuDepositsImpl::download(CSKPassImpl& pass, uint32_t block) {
    check_failed();
    // A failed pass refuses every append until it is taken, so a kept store could only go
    // into another pass: it is dropped, here and where the append fails.
    if (pass.failed()) {
        count_ = 0;
        return false;
    }
    if (count_ == 0)
        return true;
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    // cskPassAppend's arrays, one after another: nodes, times, records.
    std::size_t const n = count_, nb = n * sizeof(csk::PhotonNode),
                      tb = desc.timed ? n * sizeof(csk::PhotonTime) : 0,
                      rb = product(n, desc.record_bytes);
    staging_.resize_for_overwrite(nb + tb + rb, "a GPU deposits' download, on the host");
    unsigned char* const h = staging_.data();
    auto const copy = [&](void* to, csk::detail::DeviceMemory const& from, std::size_t size) {
        if (size)
            check_cuda(cudaMemcpyAsync(to, from.get(), size, cudaMemcpyDeviceToHost, stream(g)),
                       "cudaMemcpyAsync");
    };
    copy(h, store_.nodes, nb);
    copy(h + nb, store_.times, tb);
    copy(h + nb + tb, store_.records, rb);
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    return pass.append(block, h, h + nb + tb,
                       tb ? reinterpret_cast<CSKPhotonTime const*>(h + nb) : nullptr,
                       std::exchange(count_, 0u));
}

void CSKGpuDepositsImpl::clear() {
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    check_cuda(cudaMemsetAsync(stored_.get(), 0, desc.slots, stream(g)), "cudaMemsetAsync");
    count_ = 0;
    failed_ = false;
}

void CSKGpuDepositsImpl::take(csk::detail::DeviceMemory& nodes,
                              csk::detail::DeviceMemory& records) {
    nodes = std::move(store_.nodes);
    records = std::move(store_.records);
    count_ = 0;
}

CSKGpuDepositSlots CSKGpuDepositsImpl::slots() const {
    csk::detail::DepositArrays const v = view(slots_);
    return {reinterpret_cast<CSKPhotonHeader*>(v.nodes), v.records,
            reinterpret_cast<CSKPhotonTime*>(v.times), v.stored, desc.slots};
}

CSKGpuDepositArrays CSKGpuDepositsImpl::arrays() const {
    check_failed();
    csk::detail::DepositArrays const v = view(store_);
    return {sizeof(CSKGpuDepositArrays),
            reinterpret_cast<CSKPhotonHeader const*>(v.nodes),
            v.records,
            reinterpret_cast<CSKPhotonTime const*>(v.times),
            count_,
            desc.record_bytes};
}

CSK_API_NAMESPACE_END

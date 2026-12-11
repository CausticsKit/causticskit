// A wave's beams on a GPU device and their store (plan-gm GM1). Device code appends each beam
// with a key; once a wave a radix sort by key, then the photon store's select and gather, keep
// them in key order, so a store holds what the host's own pushes would, in their order.
#include "beams.h"

#include <algorithm>
#include <climits>
#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <utility>

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::detail::check_cuda;
using csk::detail::DeviceMemory;
using csk::detail::Failure;
using csk::detail::kStoreAlign;
using csk::detail::product;
using csk::detail::stream;
// count_word_: the wave's appends (8 B), then the select's kept (4 B).
constexpr std::size_t kKept = 8;

} // namespace

CSKGpuBeamsImpl::CSKGpuBeamsImpl(CSKDeviceImpl* d, CSKGpuBeamsDesc const& bd)
    : Object(d), desc(bd), staging_(d->gpu->parent) {
    csk::detail::Gpu const& g = *d->gpu;
    csk::detail::Scope const s(g);
    slots_ = make_slots(desc.slots);
    count_word_.allocate(device, kKept + sizeof(uint32_t), alignof(uint64_t), "GPU beam slots");
    allocate(store_, desc.capacity, "a GPU beams' store");
    capacity_ = static_cast<uint32_t>(desc.capacity);
    check_cuda(cudaMemsetAsync(count_word_.get(), 0, count_word_.bytes(), stream(g)),
               "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

void CSKGpuBeamsImpl::allocate(csk::detail::StoreArrays& a, uint64_t n, char const* what) {
    a.allocate(device, n, sizeof(csk::beam::Header), desc.record_bytes, desc.timed, what);
}

CSKGpuBeamsImpl::Slots CSKGpuBeamsImpl::make_slots(uint32_t n) {
    char const* const what = "GPU beam slots";
    Slots s;
    allocate(s.beams, n, what);
    s.keys.allocate(device, product(n, sizeof(uint64_t)), kStoreAlign, what);
    s.sorted.allocate(device, product(n, sizeof(uint64_t)), kStoreAlign, what);
    s.iota.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    s.order.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    s.index.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    std::size_t bytes = 0;
    check_cuda(csk::detail::order_beams_bytes(n, bytes), "the beams' sort");
    s.scratch.allocate(device, bytes, kStoreAlign, "GPU beam slots' sort");
    check_cuda(
        csk::detail::fill_iota(static_cast<uint32_t*>(s.iota.get()), n, device->gpu->desc.stream),
        "the beams' sort");
    s.n = n;
    return s;
}

// The store at least doubled to hold n beams, its own copied: a refusal leaves it as it was.
void CSKGpuBeamsImpl::grow_store(uint64_t n) {
    constexpr uint64_t kMost = std::numeric_limits<uint32_t>::max();
    if (n > kMost)
        throw Failure(CSK_ERROR_OUT_OF_MEMORY, "GPU beams: too large");
    uint64_t const c = std::min(std::max(n, 2 * uint64_t{capacity_}), kMost);
    csk::detail::StoreArrays grown;
    allocate(grown, c, "a GPU beams' store");
    csk::detail::Gpu const& g = *device->gpu;
    auto const copy = [&](DeviceMemory& to, DeviceMemory const& from, std::size_t bytes) {
        if (bytes)
            check_cuda(
                cudaMemcpyAsync(to.get(), from.get(), bytes, cudaMemcpyDeviceToDevice, stream(g)),
                "cudaMemcpyAsync");
    };
    copy(grown.headers, store_.headers, product(count_, sizeof(csk::beam::Header)));
    copy(grown.records, store_.records, product(count_, desc.record_bytes));
    copy(grown.times, store_.times, desc.timed ? product(count_, sizeof(csk::PhotonTime)) : 0);
    store_ = std::move(grown);
    capacity_ = static_cast<uint32_t>(c);
}

void CSKGpuBeamsImpl::compact() {
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    auto* const word = static_cast<unsigned char*>(count_word_.get());
    uint64_t appended = 0;
    csk::detail::read_back(device, &appended, word, sizeof(appended));
    if (appended == 0)
        return;
    auto const drop = [&] {
        check_cuda(cudaMemsetAsync(word, 0, sizeof(uint64_t), stream(g)), "cudaMemsetAsync");
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    };
    if (appended > slots_.n) {
        // The appends past the slots are lost, so the wave is appended anew in slots that hold it.
        if (appended > static_cast<uint64_t>(INT_MAX))
            throw Failure(CSK_ERROR_OUT_OF_MEMORY, "GPU beams: a wave appended " +
                                                       std::to_string(appended) +
                                                       " beams, more than INT_MAX");
        uint64_t const n = std::min(std::max(appended, 2 * uint64_t{slots_.n}), uint64_t{INT_MAX});
        // Before the wave is dropped, so that running out of memory here changes nothing.
        Failure grew(CSK_ERROR_CAPACITY,
                     "GPU beams: a wave appended " + std::to_string(appended) +
                         " beams, more than its slots, which now hold " + std::to_string(n) +
                         ": append it anew",
                     CSK_SEVERITY_WARNING);
        Slots grown = make_slots(static_cast<uint32_t>(n));
        drop();
        slots_ = std::move(grown);
        throw grew;
    }
    // CUB's scratch, asked of the current device at every call (CUB device_wide.rst).
    auto const m = static_cast<uint32_t>(appended);
    std::size_t bytes = 0;
    check_cuda(csk::detail::order_beams_bytes(m, bytes), "the beams' sort");
    if (bytes > slots_.scratch.bytes())
        slots_.scratch.allocate(device, bytes, kStoreAlign, "GPU beam slots' sort");
    auto* const index = static_cast<uint32_t*>(slots_.index.get());
    auto* const kept_word = reinterpret_cast<uint32_t*>(word + kKept);
    check_cuda(csk::detail::order_beams(
                   slots_.beams.view(), static_cast<uint64_t const*>(slots_.keys.get()),
                   static_cast<uint64_t*>(slots_.sorted.get()),
                   static_cast<uint32_t const*>(slots_.iota.get()),
                   static_cast<uint32_t*>(slots_.order.get()), m, slots_.scratch.get(),
                   slots_.scratch.bytes(), index, kept_word, stream(g)),
               "the beams' sort");
    uint32_t kept = 0;
    csk::detail::read_back(device, &kept, kept_word, sizeof(kept));
    if (kept > capacity_ - count_)
        grow_store(uint64_t{count_} + kept);
    if (kept)
        check_cuda(csk::detail::gather_deposits(slots_.beams.view(), true, index, kept,
                                                store_.view(), count_, desc.record_bytes,
                                                stream(g)),
                   "a GPU beams' gather");
    drop();
    count_ += kept;
}

bool CSKGpuBeamsImpl::download(CSKPassImpl& pass, uint32_t block) {
    return store_.download(device, staging_, count_, sizeof(csk::beam::Header), desc.record_bytes,
                           desc.timed, pass, block, "a GPU beams' download, on the host");
}

void CSKGpuBeamsImpl::clear() {
    csk::detail::Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    check_cuda(cudaMemsetAsync(count_word_.get(), 0, sizeof(uint64_t), stream(g)),
               "cudaMemsetAsync");
    count_ = 0;
}

CSKGpuBeamSlots CSKGpuBeamsImpl::slots() const {
    return {static_cast<CSKBeamHeader*>(slots_.beams.headers.get()),
            slots_.beams.records.get(),
            static_cast<CSKPhotonTime*>(slots_.beams.times.get()),
            static_cast<uint64_t*>(slots_.keys.get()),
            static_cast<uint64_t*>(count_word_.get()),
            slots_.n};
}

CSKGpuBeamArrays CSKGpuBeamsImpl::arrays() const {
    return {sizeof(CSKGpuBeamArrays),
            static_cast<CSKBeamHeader const*>(store_.headers.get()),
            store_.records.get(),
            static_cast<CSKPhotonTime const*>(store_.times.get()),
            count_,
            desc.record_bytes};
}

CSK_API_NAMESPACE_END

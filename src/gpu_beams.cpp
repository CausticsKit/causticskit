// The beams of a wave on a GPU device and their store. Once per wave, a radix sort by key, then
// the select and gather of the photon store, put the kept beams in the store in key order.
#include "gpu_beams.h"

#include <algorithm>
#include <climits>
#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <utility>

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

// count_word_: the number of appends of the wave (8 B), then the number the select kept (4 B).
constexpr std::size_t kKept = 8;

} // namespace

GpuBeamDeposits::GpuBeamDeposits(CSKDeviceImpl* d, CSKDepositsDesc const& bd)
    : CSKBeamDepositsImpl(d), desc_(bd), staging_(d->gpu->parent) {
    Gpu const& g = *d->gpu;
    Scope const s(g);
    slots_ = make_slots(desc_.slots);
    count_word_.allocate(device, kKept + sizeof(uint32_t), alignof(uint64_t), "GPU beam slots");
    allocate(store_, static_cast<uint64_t>(desc_.capacity), "a GPU beams' store");
    capacity_ = static_cast<uint32_t>(desc_.capacity);
    check_cuda(cudaMemsetAsync(count_word_.get(), 0, count_word_.bytes(), stream(g)),
               "cudaMemsetAsync");
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

void GpuBeamDeposits::allocate(StoreArrays& a, uint64_t n, char const* what) {
    a.allocate(device, n, sizeof(csk::beam::Header), desc_.record_bytes, desc_.timed, what);
}

GpuBeamDeposits::Slots GpuBeamDeposits::make_slots(uint32_t n) {
    char const* const what = "GPU beam slots";
    Slots s;
    allocate(s.beams, n, what);
    s.keys.allocate(device, product(n, sizeof(uint64_t)), kStoreAlign, what);
    s.sorted.allocate(device, product(n, sizeof(uint64_t)), kStoreAlign, what);
    s.iota.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    s.order.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    s.index.allocate(device, product(n, sizeof(uint32_t)), kStoreAlign, what);
    std::size_t bytes = 0;
    check_cuda(order_beams_bytes(n, bytes), "the beams' sort");
    s.scratch.allocate(device, bytes, kStoreAlign, "GPU beam slots' sort");
    check_cuda(fill_iota(static_cast<uint32_t*>(s.iota.get()), n, device->gpu->desc.stream),
               "the beams' sort");
    s.n = n;
    return s;
}

// Grows the store to hold n beams, at least doubling it, and copies its beams over. A refused
// allocation leaves the store unchanged.
void GpuBeamDeposits::grow_store(uint64_t n) {
    constexpr uint64_t kMost = std::numeric_limits<uint32_t>::max();
    if (n > kMost)
        throw Failure(CSK_ERROR_OUT_OF_MEMORY, "GPU beams: too large");
    uint64_t const c = std::min(std::max(n, 2 * uint64_t{capacity_}), kMost);
    StoreArrays grown;
    allocate(grown, c, "a GPU beams' store");
    Gpu const& g = *device->gpu;
    auto const copy = [&](DeviceMemory& to, DeviceMemory const& from, std::size_t bytes) {
        if (bytes)
            check_cuda(
                cudaMemcpyAsync(to.get(), from.get(), bytes, cudaMemcpyDeviceToDevice, stream(g)),
                "cudaMemcpyAsync");
    };
    copy(grown.headers, store_.headers, product(count_, sizeof(csk::beam::Header)));
    copy(grown.records, store_.records, product(count_, desc_.record_bytes));
    copy(grown.times, store_.times, desc_.timed ? product(count_, sizeof(csk::PhotonTime)) : 0);
    store_ = std::move(grown);
    capacity_ = static_cast<uint32_t>(c);
}

void GpuBeamDeposits::compact() {
    Gpu const& g = *device->gpu;
    Scope const s(g);
    try {
        auto* const word = static_cast<unsigned char*>(count_word_.get());
        uint64_t appended = 0;
        read_back(device, &appended, word, sizeof(appended));
        if (appended == 0)
            return;
        auto const drop = [&] {
            check_cuda(cudaMemsetAsync(word, 0, sizeof(uint64_t), stream(g)), "cudaMemsetAsync");
            check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
        };
        if (appended > slots_.n) {
            // The appends past the slots are lost. The slots grow to hold the wave, and the host
            // must append it again.
            if (appended > static_cast<uint64_t>(INT_MAX))
                throw Failure(CSK_ERROR_OUT_OF_MEMORY, "GPU beams: a wave appended " +
                                                           std::to_string(appended) +
                                                           " beams, more than INT_MAX");
            uint64_t const n =
                std::min(std::max(appended, 2 * uint64_t{slots_.n}), uint64_t{INT_MAX});
            // Made before the wave is dropped, so that running out of memory here changes nothing.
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
        // CUB sizes its scratch on the current device at every call (CUB device_wide.rst).
        auto const m = static_cast<uint32_t>(appended);
        std::size_t bytes = 0;
        check_cuda(order_beams_bytes(m, bytes), "the beams' sort");
        if (bytes > slots_.scratch.bytes())
            slots_.scratch.allocate(device, bytes, kStoreAlign, "GPU beam slots' sort");
        auto* const index = static_cast<uint32_t*>(slots_.index.get());
        auto* const kept_word = reinterpret_cast<uint32_t*>(word + kKept);
        check_cuda(order_beams(slots_.beams.view(), static_cast<uint64_t const*>(slots_.keys.get()),
                               static_cast<uint64_t*>(slots_.sorted.get()),
                               static_cast<uint32_t const*>(slots_.iota.get()),
                               static_cast<uint32_t*>(slots_.order.get()), m, slots_.scratch.get(),
                               slots_.scratch.bytes(), index, kept_word, stream(g)),
                   "the beams' sort");
        uint32_t kept = 0;
        read_back(device, &kept, kept_word, sizeof(kept));
        if (kept > capacity_ - count_)
            grow_store(uint64_t{count_} + kept);
        if (kept)
            check_cuda(gather_deposits(slots_.beams.view(), true, index, kept, store_.view(),
                                       count_, desc_.record_bytes, stream(g)),
                       "a GPU beams' gather");
        drop();
        count_ += kept;
    } catch (...) {
        drain(device);
        throw;
    }
}

bool GpuBeamDeposits::download(Pass& pass, uint32_t block) {
    return store_.download(device, staging_, count_, sizeof(csk::beam::Header), desc_.record_bytes,
                           desc_.timed, pass, block, "a GPU beams' download, on the host");
}

void GpuBeamDeposits::clear() {
    Gpu const& g = *device->gpu;
    Scope const s(g);
    check_cuda(cudaMemsetAsync(count_word_.get(), 0, sizeof(uint64_t), stream(g)),
               "cudaMemsetAsync");
    count_ = 0;
}

CSKGpuBeamSlots GpuBeamDeposits::slots() const {
    return {static_cast<CSKBeamHeader*>(slots_.beams.headers.get()),
            slots_.beams.records.get(),
            static_cast<CSKPhotonTime*>(slots_.beams.times.get()),
            static_cast<uint64_t*>(slots_.keys.get()),
            static_cast<uint64_t*>(count_word_.get()),
            slots_.n};
}

CSKGpuBeamArrays GpuBeamDeposits::arrays() const {
    return {sizeof(CSKGpuBeamArrays),
            static_cast<CSKBeamHeader const*>(store_.headers.get()),
            store_.records.get(),
            static_cast<CSKPhotonTime const*>(store_.times.get()),
            count_,
            desc_.record_bytes};
}

} // namespace detail
CSK_NAMESPACE_END

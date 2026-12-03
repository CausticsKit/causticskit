#include "pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

OC_API_NAMESPACE_BEGIN

namespace {

// PLAN.md 7: the headroom over a deposit's peak, 3 deposits' bytes: its blocks hold under
// twice its bytes (Buffer::append's doubling), and the join adds a block's copy. At most the
// 2^32 - 1 deposits take() joins, so a pass filled to it can build.
int64_t derived_capacity(OCDeviceImpl const& d, OCPassDesc const& desc, uint32_t header_bytes) {
    int64_t const budget = d.budget();
    if (budget == 0)
        return std::numeric_limits<int64_t>::max();
    int64_t const deposit = int64_t{header_bytes} + desc.record_bytes +
                            (desc.timed ? int64_t{sizeof(OCPhotonTime)} : 0);
    return std::min<int64_t>(std::max(budget - d.bytes(), int64_t{0}) / (3 * deposit),
                             std::numeric_limits<uint32_t>::max());
}

} // namespace

OCPassImpl::OCPassImpl(OCDeviceImpl* d, OCPassDesc const& dd)
    : Object(d), desc(dd),
      header_bytes(dd.kind == OC_PASS_BEAMS ? sizeof(OCBeamHeader) : sizeof(OCPhotonHeader)),
      capacity(dd.capacity > 0 ? dd.capacity : derived_capacity(*d, dd, header_bytes)) {}

bool OCPassImpl::append(uint32_t block, void const* headers, void const* records,
                        OCPhotonTime const* times, uint32_t n) {
    if (failed())
        return false;
    auto const* h = static_cast<uint8_t const*>(headers);
    auto const* r = static_cast<uint8_t const*>(records);
    // The position leads both headers: pos, or p0 then p1.
    std::size_t const coords = desc.kind == OC_PASS_BEAMS ? 6 : 3;
    auto const keep = [&](uint32_t i) {
        float p[6];
        std::memcpy(p, h + std::size_t(i) * header_bytes, coords * sizeof(float));
        for (std::size_t c = 0; c < coords; ++c)
            if (!std::isfinite(p[c]))
                return false;
        return !desc.timed || (std::isfinite(times[i].t) && std::isfinite(times[i].h));
    };
    int64_t kept = 0;
    for (uint32_t i = 0; i < n; ++i)
        kept += keep(i);
    if (kept == 0)
        return true;

    try {
        // Claim the deposits under the capacity before storing them.
        int64_t c = count_.load(std::memory_order_relaxed);
        do {
            if (c + kept > capacity)
                throw oc::detail::Failure(OC_ERROR_CAPACITY,
                                          "ocPassAppend: the pass outgrew its capacity of " +
                                              std::to_string(capacity) + " deposits");
        } while (!count_.compare_exchange_weak(c, c + kept, std::memory_order_relaxed));
        try {
            Block* b;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                b = &blocks_.try_emplace(block, device).first->second;
            }
            // Appends each run of kept deposits [i, j).
            for (uint32_t i = 0, j; i < n; i = j) {
                if (!keep(i)) {
                    j = i + 1;
                    continue;
                }
                for (j = i + 1; j < n && keep(j); ++j) {
                }
                std::size_t const m = j - i;
                b->headers.append(h + i * std::size_t(header_bytes), m * header_bytes,
                                  "pass headers");
                if (desc.record_bytes)
                    b->records.append(r + i * std::size_t(desc.record_bytes), m * desc.record_bytes,
                                      "pass records");
                if (desc.timed)
                    b->times.append(reinterpret_cast<oc::PhotonTime const*>(times) + i, m,
                                    "pass times");
            }
        } catch (...) {
            count_.fetch_sub(kept, std::memory_order_relaxed);
            throw;
        }
    } catch (oc::detail::Failure const& f) {
        return fail(f);
    } catch (std::bad_alloc const&) {
        return fail(oc::detail::Failure(OC_ERROR_OUT_OF_MEMORY, "ocPassAppend: out of memory"));
    }
    return true;
}

oc::detail::Joined OCPassImpl::take() {
    std::map<uint32_t, Block> blocks;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        blocks.swap(blocks_);
        count_.store(0, std::memory_order_relaxed);
        if (failed_.exchange(false, std::memory_order_relaxed))
            throw oc::detail::Failure(std::exchange(failure_code_, OC_ERROR_NONE),
                                      std::exchange(failure_message_, {}));
    }
    std::size_t bytes = 0;
    for (auto const& kv : blocks)
        bytes += kv.second.headers.size();
    std::size_t const n = bytes / header_bytes;
    if (n > std::numeric_limits<uint32_t>::max())
        throw oc::detail::Failure(OC_ERROR_CAPACITY, "a pass holds more than 2^32 - 1 deposits");

    oc::detail::Joined j(device);
    j.n = static_cast<uint32_t>(n);
    j.headers.reserve_uncharged(bytes);
    j.records.reserve_uncharged(n * desc.record_bytes);
    if (desc.timed)
        j.times.reserve_uncharged(n);
    // MRS photon_tracer.cpp join(), freeing each block as it is moved.
    for (auto it = blocks.begin(); it != blocks.end(); it = blocks.erase(it)) {
        Block const& b = it->second;
        j.headers.append(b.headers.data(), b.headers.size(), "pass headers");
        j.records.append(b.records.data(), b.records.size(), "pass records");
        j.times.append(b.times.data(), b.times.size(), "pass times");
    }
    return j;
}

bool OCPassImpl::fail(oc::detail::Failure const& f) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_.load(std::memory_order_relaxed))
            return false;
        failure_code_ = f.code;
        failed_.store(true, std::memory_order_release);
        try {
            failure_message_ = f.what();
        } catch (std::bad_alloc const&) { // the code alone
        }
    }
    device->add_stat("pass.failed", 1.0);
    if (retrying.load(std::memory_order_relaxed))
        return false;
    throw f;
}

OC_API_NAMESPACE_END

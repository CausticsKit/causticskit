#include "pass.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#ifdef __linux__
#include <cerrno>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#ifndef MADV_POPULATE_WRITE // glibc's headers before 2.35; the kernel's value on every arch
#define MADV_POPULATE_WRITE 23
#endif
#endif

OC_API_NAMESPACE_BEGIN

namespace {

// glibc's DEFAULT_MMAP_THRESHOLD_MAX on 64 bits [malloc.c; mallopt(3)]. malloc maps a chunk
// this large whatever its dynamic threshold (unless an arena holds as much free), and its
// free unmaps it without raising the threshold: the deposits never sit in a tracing
// thread's arena, whose heap returns pages only from its top [arena.c heap_trim].
constexpr std::size_t kChunk = std::size_t{32} << 20;

// Made at load, so a pass fails on a refused allocation without allocating.
oc::detail::Failure const kOutOfMemory(OC_ERROR_OUT_OF_MEMORY, "ocPassAppend: out of memory");

// PLAN.md 7: the headroom over a deposit's peak, 3 deposits' bytes: the pass holds under
// twice its bytes (a segment's header), and the join adds its copy. At most the 2^32 - 1
// deposits take() joins, so a pass filled to it can build.
int64_t derived_capacity(OCDeviceImpl const& d, OCPassDesc const& desc, uint32_t header_bytes) {
    int64_t const budget = d.budget();
    if (budget == 0)
        return std::numeric_limits<int64_t>::max();
    int64_t const deposit = int64_t{header_bytes} + desc.record_bytes +
                            (desc.timed ? int64_t{sizeof(OCPhotonTime)} : 0);
    return std::min<int64_t>(std::max(budget - d.bytes(), int64_t{0}) / (3 * deposit),
                             std::numeric_limits<uint32_t>::max());
}

#ifdef MADV_POPULATE_WRITE
constexpr std::uintptr_t kHuge = std::uintptr_t{2} << 20;

// Whether a chunk's 2 MiB steps fault in as huge pages: THP "always" with 2 MiB pages, read
// as glibc's malloc reads them [malloc-hugepages.c], and not disabled for the process [prctl(2)].
bool huge_pages() {
    std::ifstream enabled("/sys/kernel/mm/transparent_hugepage/enabled"),
        pmd("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    std::string mode;
    std::uintptr_t size = 0;
    return prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) == 0 && std::getline(enabled, mode) &&
           mode.find("[always]") != std::string::npos && pmd >> size && size == kHuge;
}
#endif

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
            std::size_t const hb = header_bytes, rb = desc.record_bytes,
                              tb = desc.timed ? sizeof(OCPhotonTime) : 0;
            auto const m = static_cast<std::size_t>(kept);
            constexpr auto kMax = static_cast<std::size_t>(PTRDIFF_MAX) - sizeof(Segment) - 7;
            if (m > kMax / (hb + tb + rb))
                throw oc::detail::Failure(OC_ERROR_OUT_OF_MEMORY, "ocPassAppend: too large");
            std::size_t const bytes = (sizeof(Segment) + m * (hb + tb + rb) + 7) & ~std::size_t{7};
            // Outside the lock: it may call the host's memory function.
            device->reserve(static_cast<int64_t>(bytes), "ocPassAppend");
            Segment* seg;
            try {
                // A chunk holds at most the segment and the budget's headroom, so a small
                // budget is not committed 32 MiB (Windows; Linux without overcommit).
                std::size_t chunk = kChunk;
                if (int64_t const budget = device->budget(); budget > 0) {
                    int64_t const room = std::max<int64_t>(budget - device->bytes(), 0);
                    if (room < static_cast<int64_t>(kChunk))
                        chunk = std::min(kChunk, bytes + static_cast<std::size_t>(room));
                }
                std::lock_guard<std::mutex> lock(mutex_);
                Block& b = blocks_[block];
                seg = ::new (region_.claim(bytes, chunk)) Segment{nullptr, uint32_t(kept)};
                (b.tail ? b.tail->next : b.head) = seg;
                b.tail = seg;
            } catch (...) {
                device->release(static_cast<int64_t>(bytes));
                throw;
            }
            // Copies each run of kept deposits [i, j) into the segment.
            auto* ph = reinterpret_cast<uint8_t*>(seg + 1);
            uint8_t* pt = ph + m * hb;
            uint8_t* pr = pt + m * tb;
            for (uint32_t i = 0, j; i < n; i = j) {
                if (!keep(i)) {
                    j = i + 1;
                    continue;
                }
                for (j = i + 1; j < n && keep(j); ++j) {
                }
                std::size_t const k = j - i;
                std::memcpy(ph, h + i * hb, k * hb);
                ph += k * hb;
                if (tb) {
                    std::memcpy(pt, times + i, k * tb);
                    pt += k * tb;
                }
                if (rb) {
                    std::memcpy(pr, r + i * rb, k * rb);
                    pr += k * rb;
                }
            }
        } catch (...) {
            count_.fetch_sub(kept, std::memory_order_relaxed);
            throw;
        }
    } catch (oc::detail::Failure const& f) {
        return fail(f);
    } catch (std::bad_alloc const&) {
        return fail(kOutOfMemory);
    }
    return true;
}

oc::detail::Joined OCPassImpl::take() {
    Segment* head = nullptr;
    Region region(device); // freed, and its charge released, when take() returns
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // The blocks' segments chained in block order, and the map cleared: a new map to swap
        // with may allocate (MSVC's sentinel node), which could throw before the pass empties.
        Segment** tail = &head;
        for (auto const& kv : blocks_)
            if (kv.second.head) {
                *tail = kv.second.head;
                tail = &kv.second.tail->next;
            }
        blocks_.clear();
        region.swap(region_);
        count_.store(0, std::memory_order_relaxed);
        if (failed_.exchange(false, std::memory_order_relaxed))
            throw oc::detail::Failure(std::exchange(failure_code_, OC_ERROR_NONE),
                                      std::exchange(failure_message_, {}));
    }
    std::size_t n = 0;
    for (Segment const* s = head; s; s = s->next)
        n += s->n;
    if (n > std::numeric_limits<uint32_t>::max())
        throw oc::detail::Failure(OC_ERROR_CAPACITY, "a pass holds more than 2^32 - 1 deposits");

    std::size_t const hb = header_bytes, rb = desc.record_bytes;
    oc::detail::Joined j(device);
    j.n = static_cast<uint32_t>(n);
    j.headers.reserve(n * hb, "pass headers");
    j.records.reserve(n * rb, "pass records");
    if (desc.timed)
        j.times.reserve(n, "pass times");
    // MRS photon_tracer.cpp join(): each block's segments in append order.
    for (Segment const* s = head; s; s = s->next) {
        auto const* p = reinterpret_cast<uint8_t const*>(s + 1);
        j.headers.append(p, s->n * hb, "pass headers");
        p += s->n * hb;
        if (desc.timed) {
            j.times.append(static_cast<oc::PhotonTime const*>(static_cast<void const*>(p)), s->n,
                           "pass times");
            p += s->n * sizeof(OCPhotonTime);
        }
        j.records.append(p, s->n * rb, "pass records");
    }
    // The pass keeps the chunk it claimed from last, at most 32 MiB, for its next fill, as
    // Embree's FastAllocator::reset keeps its blocks: a pass refilled every iteration (as
    // pbrt-v4's SPPM refills its two) writes pages it already has instead of new ones,
    // which the kernel must zero. They are freed with the pass.
    std::lock_guard<std::mutex> lock(mutex_);
    region_.keep(region);
    return j;
}

std::byte* OCPassImpl::Region::claim(std::size_t bytes, std::size_t chunk) {
#ifdef MADV_POPULATE_WRITE
    static std::atomic<bool> populate{huge_pages()}; // before any change: it may throw
#endif
    std::byte* p;
    if (bytes > room_) {
        std::unique_ptr<std::byte[]> c(new std::byte[std::max(bytes, chunk)]);
        p = c.get();
        if (bytes < chunk) {
            if (current_)
                full_.push_back(std::move(current_));
            current_ = std::move(c);
            next_ = p + bytes;
            touched_ = 0;
            room_ = chunk - bytes;
            size_ = chunk;
        } else { // its own, and the current chunk keeps its room
            full_.push_back(std::move(c));
        }
    } else {
        p = next_;
        next_ += bytes;
        room_ -= bytes;
    }
    charged_ += static_cast<int64_t>(bytes);
#ifdef MADV_POPULATE_WRITE
    // With THP, a chunk's fresh pages are zeroed at their first write, a 2 MiB page at a
    // time; tracing threads writing them at once cost ~4x one thread's system time. Under the
    // pass's lock the claim faults them in up to the 2 MiB boundary past next_, so one thread
    // zeroes at a time [madvise(2) MADV_POPULATE_WRITE, Linux 5.14]. Only with huge pages:
    // 4 KiB faults under the lock cost more wall time than the copies' faults in parallel.
    // An older kernel fails it with EINVAL, remembered, and the pages fault in as written. An
    // arena chunk (under a budget) shares its last page, whose contents populating leaves as
    // they are.
    static auto const page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    auto const up = [](std::uintptr_t a, std::uintptr_t m) { return (a + m - 1) & ~(m - 1); };
    auto const begin = reinterpret_cast<std::uintptr_t>(current_.get());
    std::uintptr_t const from = touched_ ? touched_ : up(begin, page);
    std::uintptr_t const to =
        std::min(up(reinterpret_cast<std::uintptr_t>(next_), kHuge), begin + size_);
    if (to > from && populate.load(std::memory_order_relaxed)) {
        if (madvise(reinterpret_cast<void*>(from), to - from, MADV_POPULATE_WRITE) != 0 &&
            errno == EINVAL)
            populate.store(false, std::memory_order_relaxed);
        touched_ = to;
    }
#endif
    return p;
}

void OCPassImpl::Region::swap(Region& o) noexcept {
    std::swap(d_, o.d_);
    full_.swap(o.full_);
    current_.swap(o.current_);
    std::swap(next_, o.next_);
    std::swap(room_, o.room_);
    std::swap(size_, o.size_);
    std::swap(touched_, o.touched_);
    std::swap(charged_, o.charged_);
}

void OCPassImpl::Region::keep(Region& o) noexcept {
    if (current_ || !o.current_)
        return;
    current_ = std::move(o.current_);
    next_ = current_.get();
    room_ = size_ = o.size_;
    touched_ = 0;
    o.next_ = nullptr;
    o.room_ = 0;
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

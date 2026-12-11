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

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// glibc's DEFAULT_MMAP_THRESHOLD_MAX on 64 bits [malloc.c; mallopt(3)]. malloc maps a chunk
// this large whatever its dynamic threshold (unless an arena holds as much free), and its
// free unmaps it without raising the threshold: the deposits never sit in a tracing
// thread's arena, whose heap returns pages only from its top [arena.c heap_trim].
constexpr std::size_t kChunk = std::size_t{32} << 20;

// Made at load, so a pass fails on a refused allocation without allocating.
Failure const kOutOfMemory(CSK_ERROR_OUT_OF_MEMORY, "deposits: out of memory");

// PLAN.md 7: the headroom over a deposit's peak, 3 deposits' bytes: the pass holds under
// twice its bytes (a segment's header), and its photon build adds the map it makes
// (Taken::index). At most the 2^32 - 1 deposits take() takes, so a pass filled to it can
// build.
int64_t derived_capacity(CSKDeviceImpl const& d, CSKDepositsDesc const& desc,
                         uint32_t header_bytes) {
    int64_t const budget = d.budget();
    if (budget == 0)
        return std::numeric_limits<int64_t>::max();
    int64_t const deposit = int64_t{header_bytes} + desc.record_bytes +
                            (desc.timed ? int64_t{sizeof(CSKPhotonTime)} : 0);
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

Pass::Pass(CSKDeviceImpl* d, CSKDepositsDesc const& dd, bool b)
    : device(d), desc(dd), beams(b),
      header_bytes(b ? sizeof(CSKBeamHeader) : sizeof(CSKPhotonHeader)),
      capacity(dd.capacity > 0 ? dd.capacity : derived_capacity(*d, dd, header_bytes)) {}

void check_store(Object const& map, Store const* store, char const* what) {
    if (!store)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, std::string(what) + ": null deposits");
    if (store->device != map.device)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                      std::string(what) + ": the deposits belong to another device");
}

void Pass::clear() noexcept {
    Region freed(device); // freed after the lock
    std::lock_guard<std::mutex> lock(mutex_);
    blocks_.clear();
    freed.swap(region_);
    region_.keep(freed);
    count_.store(0, std::memory_order_relaxed);
    failed_.store(false, std::memory_order_relaxed);
    failure_code_ = CSK_ERROR_NONE;
    failure_message_.clear();
}

bool Pass::append(uint32_t block, void const* headers, void const* records,
                  CSKPhotonTime const* times, uint32_t n) {
    if (failed())
        return false;
    auto const* h = static_cast<uint8_t const*>(headers);
    auto const* r = static_cast<uint8_t const*>(records);
    // The position leads both headers: pos, or p0 then p1.
    std::size_t const coords = beams ? 6 : 3;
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
                throw Failure(CSK_ERROR_CAPACITY, "deposits: the store outgrew its capacity of " +
                                                      std::to_string(capacity) + " deposits");
        } while (!count_.compare_exchange_weak(c, c + kept, std::memory_order_relaxed));
        try {
            std::size_t const hb = header_bytes, rb = desc.record_bytes,
                              tb = desc.timed ? sizeof(CSKPhotonTime) : 0;
            auto const m = static_cast<std::size_t>(kept);
            constexpr auto kMax = static_cast<std::size_t>(PTRDIFF_MAX) - sizeof(Segment) - 7;
            if (m > kMax / (hb + tb + rb))
                throw Failure(CSK_ERROR_OUT_OF_MEMORY, "deposits: too large");
            std::size_t const bytes = (sizeof(Segment) + m * (hb + tb + rb) + 7) & ~std::size_t{7};
            // Outside the lock: it may call the host's memory function.
            device->reserve(static_cast<int64_t>(bytes), "deposits");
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
    } catch (Failure const& f) {
        return fail(f);
    } catch (std::bad_alloc const&) {
        return fail(kOutOfMemory);
    }
    return true;
}

Pass::Taken::Taken(Pass& pass)
    : pass_(pass), hb_(pass.header_bytes), tb_(pass.desc.timed ? sizeof(CSKPhotonTime) : 0),
      rb_(pass.desc.record_bytes), region_(pass.device), one_(pass.device) {
    {
        std::lock_guard<std::mutex> lock(pass.mutex_);
        // The blocks' segments chained in block order, and the map cleared: a new map to swap
        // with may allocate (MSVC's sentinel node), which could throw before the pass empties.
        Segment** tail = &head_;
        for (auto const& kv : pass.blocks_)
            if (kv.second.head) {
                *tail = kv.second.head;
                tail = &kv.second.tail->next;
            }
        pass.blocks_.clear();
        region_.swap(pass.region_);
        pass.count_.store(0, std::memory_order_relaxed);
        if (pass.failed_.exchange(false, std::memory_order_relaxed))
            throw Failure(std::exchange(pass.failure_code_, CSK_ERROR_NONE),
                          std::exchange(pass.failure_message_, {}));
    }
    std::size_t count = 0;
    segments([&](uint8_t*, uint32_t m) { count += m; });
    if (count > std::numeric_limits<uint32_t>::max())
        throw Failure(CSK_ERROR_CAPACITY, "a store holds more than 2^32 - 1 deposits");
    n = static_cast<uint32_t>(count);
}

// f(p, m) for each segment's m deposits at p, in join()'s order.
template <class F> void Pass::Taken::segments(F const& f) const {
    for (Segment* s = head_; s; s = s->next)
        f(reinterpret_cast<uint8_t*>(s + 1), s->n);
}

Joined Pass::Taken::join() const {
    Joined j(pass_.device);
    j.n = n;
    j.headers.reserve(n * hb_, "pass headers");
    j.records.reserve(n * rb_, "pass records");
    if (tb_)
        j.times.reserve(n, "pass times");
    segments([&](uint8_t const* p, uint32_t m) {
        j.headers.append(p, m * hb_, "pass headers");
        p += m * hb_;
        if (tb_) {
            j.times.append(static_cast<csk::PhotonTime const*>(static_cast<void const*>(p)), m,
                           "pass times");
            p += m * tb_;
        }
        j.records.append(p, m * rb_, "pass records");
    });
    return j;
}

void Pass::Taken::index() {
    if (n == 0)
        return;
    std::size_t runs = 0;
    segments([&](uint8_t*, uint32_t) { ++runs; });
    std::size_t const dirs = (std::size_t{n} >> kDir) + 2;
    // PLAN.md 7: read in place, the build holds the pass, the table and its own bytes a
    // deposit: max(d, a node and the split's buffers, under a byte a deposit).
    auto const d = static_cast<int64_t>(hb_ + tb_ + rb_);
    auto const own = std::max(d, static_cast<int64_t>(hb_) + 1);
    auto const table = [&] { return runs * (sizeof(uint8_t*) + 4) + 4 * (1 + dirs); };
    if (region_.bytes() + static_cast<int64_t>(table()) + own * n > 3 * d * n) {
        one_.resize_for_overwrite(n * (hb_ + tb_ + rb_), "pass deposits");
        uint8_t* h = one_.data();
        uint8_t* t = h + n * hb_;
        uint8_t* r = t + n * tb_;
        segments([&](uint8_t const* p, uint32_t m) {
            std::memcpy(h, p, m * hb_);
            std::memcpy(t, p + m * hb_, m * tb_);
            std::memcpy(r, p + m * (hb_ + tb_), m * rb_);
            h += m * hb_;
            t += m * tb_;
            r += m * rb_;
        });
        free_chunks();
        runs = 1;
    }
    // The table dies with the chunks, so it is claimed from their region [Hanson 1990]: from
    // the current chunk's room past the last segment, pages the pass keeps for its next fill,
    // else as a chunk of its own. reset() gives the current chunk back to the pass after the
    // table's last read.
    std::size_t const bytes = table();
    pass_.device->reserve(static_cast<int64_t>(bytes), "pass runs");
    std::byte* t;
    try {
        t = region_.claim(bytes, bytes);
    } catch (...) {
        pass_.device->release(static_cast<int64_t>(bytes));
        throw;
    }
    at_ = reinterpret_cast<uint8_t**>(t); // 8-aligned: chunks are new's, segments 8 B multiples
    first_ = reinterpret_cast<uint32_t*>(at_ + runs);
    dir_ = first_ + runs + 1;
    std::size_t r = 0;
    auto const add = [&](uint8_t* p, uint32_t m) {
        at_[r] = p;
        first_[r + 1] = first_[r] + m;
        ++r;
    };
    first_[0] = 0;
    if (one_.empty())
        segments(add);
    else
        add(one_.data(), n);
    r = 0;
    for (std::size_t j = 0; j < dirs; ++j) {
        auto const i = static_cast<uint32_t>(std::min<std::size_t>(j << kDir, n - 1));
        while (first_[r + 1] <= i)
            ++r;
        dir_[j] = static_cast<uint32_t>(r);
    }
}

void Pass::Taken::free_chunks() noexcept {
    // No pointer outlives the chunks: a table read after reset() faults, where one into the
    // kept chunk would read the pass's next fill unnoticed.
    head_ = nullptr;
    at_ = nullptr;
    first_ = dir_ = nullptr;
    // The pass keeps the chunk it claimed from last, at most 32 MiB, for its next fill, as
    // Embree's FastAllocator::reset keeps its blocks: a pass refilled every iteration (as
    // pbrt-v4's SPPM refills its two) writes pages it already has instead of new ones,
    // which the kernel must zero. They are freed with the pass.
    {
        std::lock_guard<std::mutex> lock(pass_.mutex_);
        pass_.region_.keep(region_);
    }
    Region freed(pass_.device);
    freed.swap(region_);
}

void Pass::Taken::reset() noexcept {
    free_chunks();
    one_.reset();
}

std::byte* Pass::Region::claim(std::size_t bytes, std::size_t chunk) {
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
    // time; tracing threads writing them at once cost ~4x one thread's system time. The claim,
    // made under the pass's lock or by a build in its own Taken, faults them in up to the 2 MiB
    // boundary past next_, so one thread zeroes at a time [madvise(2) MADV_POPULATE_WRITE,
    // Linux 5.14]. Only with huge pages: 4 KiB faults under the lock cost more wall time than
    // the copies' faults in parallel. An older kernel fails it with EINVAL, remembered, and the
    // pages fault in as written. An arena chunk (under a budget) shares its last page, whose
    // contents populating leaves as they are.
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

void Pass::Region::swap(Region& o) noexcept {
    std::swap(d_, o.d_);
    full_.swap(o.full_);
    current_.swap(o.current_);
    std::swap(next_, o.next_);
    std::swap(room_, o.room_);
    std::swap(size_, o.size_);
    std::swap(touched_, o.touched_);
    std::swap(charged_, o.charged_);
}

void Pass::Region::keep(Region& o) noexcept {
    if (current_ || !o.current_)
        return;
    current_ = std::move(o.current_);
    next_ = current_.get();
    room_ = size_ = o.size_;
    touched_ = 0;
    o.next_ = nullptr;
    o.room_ = 0;
}

bool Pass::fail(Failure const& f) {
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
    device->add_stat("deposits.failed", 1.0);
    if (retrying.load(std::memory_order_relaxed))
        return false;
    throw f;
}

} // namespace detail
CSK_NAMESPACE_END

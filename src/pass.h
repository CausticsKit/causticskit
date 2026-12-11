// The stores of deposits and beams; the CPU's, appended by blocks from any threads and taken in
// block order.
#pragma once

#include <causticskit/causticskit.h>
#include <causticskit/photon.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// A pass's deposits joined in block order: n headers of header_bytes, n records of
// record_bytes, and n times if timed.
struct Joined {
    explicit Joined(CSKDeviceImpl* d) : headers(d), records(d), times(d) {}
    Buffer<uint8_t> headers, records;
    Buffer<PhotonTime> times;
    uint32_t n = 0;
};

// The CPU's store of photon deposits or beams.
class Pass {
  public:
    Pass(CSKDeviceImpl* d, CSKDepositsDesc const& desc, bool beams);
    Pass(Pass const&) = delete;
    Pass& operator=(Pass const&) = delete;

    // Appends to `block`, dropping deposits with a non-finite position (beams: either
    // end) or, in a timed pass, a non-finite t or h. Past the capacity or the budget the
    // pass fails as a whole: the append that fails it keeps and throws the failure, and
    // every later one returns false without an error; while `retrying`, the failing one
    // too. A failed pass keeps its deposits until take(), since other blocks may still be
    // appending.
    bool append(uint32_t block, void const* headers, void const* records,
                CSKPhotonTime const* times, uint32_t n);
    // The deposits held: neither dropped nor in a failing append.
    int64_t count() const { return count_.load(std::memory_order_relaxed); }
    bool failed() const { return failed_.load(std::memory_order_acquire); }
    // Empties the pass and ends its failure; keeps a chunk for the next fill.
    void clear() noexcept;

    // Empties the pass for reuse into a Taken, which holds its deposits where they were
    // appended. A failed pass throws its failure (after emptying, keeping nothing); more
    // than 2^32 - 1 deposits throw CSK_ERROR_CAPACITY.
    class Taken;
    Taken take();

    CSKDeviceImpl* const device;
    CSKDepositsDesc const desc;
    bool const beams;
    uint32_t const header_bytes; // sizeof(CSKPhotonHeader) or sizeof(CSKBeamHeader)
    int64_t const capacity;      // desc's, or derived from the budget (CSKDepositsDesc)
    // The host's photons per build in cskPhotonMapRunPasses, halved by its retries.
    uint64_t run_photons = UINT64_MAX;
    // Set by cskPhotonMapRunPasses while it traces a range whose failure it would retry, so
    // that failure is the run's to report.
    std::atomic<bool> retrying{false};

  private:
    // An append's kept deposits follow it: n headers, n times if timed, then n records.
    struct Segment {
        Segment* next;
        uint32_t n;
    };
    struct Block {
        Segment* head = nullptr;
        Segment* tail = nullptr;
    };
    // The pass's segments and a build's run table, claimed from chunks that are freed whole:
    // region allocation [Hanson 1990; Gay and Aiken 1998], as Embree's FastAllocator holds a
    // BVH's nodes. The device is charged each claim's bytes.
    class Region {
      public:
        explicit Region(CSKDeviceImpl* d) : d_(d) {}
        Region(Region const&) = delete;
        Region& operator=(Region const&) = delete;
        ~Region() { d_->release(charged_); }
        // Room for `bytes`, already reserved, which the region charges once it is claimed.
        // A segment never straddles chunks; one of at least `chunk` bytes gets its own.
        std::byte* claim(std::size_t bytes, std::size_t chunk);
        void swap(Region& o) noexcept;
        // Takes o's current chunk, emptied, unless this region has one.
        void keep(Region& o) noexcept;
        int64_t bytes() const { return charged_; }

      private:
        CSKDeviceImpl* d_;
        std::vector<std::unique_ptr<std::byte[]>> full_; // and segments' own chunks
        std::unique_ptr<std::byte[]> current_;
        std::byte* next_ = nullptr;
        std::size_t room_ = 0, size_ = 0; // current_'s
        std::uintptr_t touched_ = 0;      // current_ is populated (or tried) below it; 0: none
        int64_t charged_ = 0;
    };
    // Keeps f if the pass has not failed yet and throws it unless retrying; else false.
    bool fail(Failure const& f);

    std::mutex mutex_; // guards blocks_, region_ and failure_
    std::map<uint32_t, Block> blocks_;
    Region region_{device};
    std::atomic<int64_t> count_{0};
    std::atomic<bool> failed_{false};
    CSKError failure_code_ = CSK_ERROR_NONE;
    std::string failure_message_;
};

// A pass's deposits as take() leaves them, in their segments: the blocks in increasing
// index order, each block's appends in order. Either join() copies them (a beam map keeps
// the copy), or index() lets a photon build read them in place. Its chunks are freed when
// it is reset or destroyed, but for one the pass keeps for its next fill.
class Pass::Taken {
  public:
    explicit Taken(Pass& pass);
    Taken(Taken const&) = delete;
    Taken& operator=(Taken const&) = delete;
    ~Taken() { reset(); }
    void reset() noexcept;

    Joined join() const;

    // Deposits [first, first + n), each part contiguous, as an append's segment holds them.
    struct Run {
        uint8_t* headers;
        uint8_t const* times;
        uint8_t const* records;
        uint32_t first, n;
    };
    // The run table [Blelloch 1990]: run r's headers and first deposit, an exclusive prefix
    // sum of the runs' counts, and every 2^kDir-th deposit's run, which narrows run_of()'s
    // search to the runs that hold the deposits beside it (a sampled index [Jacobson 1989]).
    // Where the table, beside the pass and its build, would not fit in a derived capacity's
    // 3 deposits' bytes a deposit (PLAN.md 7: one-deposit appends of 24-30, 33 or 34 B), the
    // deposits are copied into one run first, and the chunks freed, as the join did.
    void index();
    Run run(uint32_t r) const {
        uint32_t const m = first_[r + 1] - first_[r];
        uint8_t* const h = at_[r];
        return {h, h + m * hb_, h + m * (hb_ + tb_), first_[r], m};
    }
    uint32_t run_of(uint32_t i) const {
        uint32_t const* const f = first_;
        std::size_t const j = i >> kDir;
        return static_cast<uint32_t>(std::upper_bound(f + dir_[j], f + dir_[j + 1] + 1, i) - f - 1);
    }
    // f(run, from, to) for each run's part [from, to) of [lo, hi), in order.
    template <class F> void each(uint32_t lo, uint32_t hi, F const& f) const {
        if (lo >= hi)
            return;
        for (uint32_t r = run_of(lo); lo < hi; ++r) {
            Run const x = run(r);
            uint32_t const end = std::min(hi, x.first + x.n);
            f(x, lo, end);
            lo = end;
        }
    }

    uint32_t n = 0;

  private:
    static constexpr uint32_t kDir = 8;
    template <class F> void segments(F const& f) const;
    void free_chunks() noexcept;

    Pass& pass_;
    std::size_t const hb_, tb_, rb_;
    Segment* head_ = nullptr; // the blocks' segments, chained in block order
    Region region_;
    OverwriteBuffer<uint8_t> one_; // index()'s copy, where it makes one
    uint8_t** at_ = nullptr;
    uint32_t *first_ = nullptr, *dir_ = nullptr;
};

inline Pass::Taken Pass::take() {
    return Taken(*this);
}

} // namespace detail
CSK_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// A store's calls on both devices; each throws a Failure.
struct Store : Object {
    using Object::Object;
    virtual void clear() = 0;
    virtual int64_t count() const = 0;
    virtual int64_t capacity() const = 0;
    virtual bool failed() const = 0;
    virtual CSKDepositsDesc const& desc() const = 0;
    // A CPU store's pass, else null.
    virtual Pass* pass() noexcept { return nullptr; }
};

// A build's store: not null, and on the map's device (CSK_ERROR_INVALID_ARGUMENT).
void check_store(Object const& map, Store const* store, char const* what);

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

// The GPU-only calls refuse on a CPU store.
struct CSKPhotonDepositsImpl : csk::detail::Store {
    using Store::Store;
    virtual CSKGpuPhotonSlots slots() const {
        csk::detail::wrong_device("cskPhotonDepositsGetSlots");
    }
    virtual bool compact(uint32_t) { csk::detail::wrong_device("cskPhotonDepositsCompact"); }
    virtual CSKGpuPhotonArrays arrays() const {
        csk::detail::wrong_device("cskPhotonDepositsGetArrays");
    }
    virtual bool download(csk::detail::Pass&, uint32_t) {
        csk::detail::wrong_device("cskPhotonDepositsDownload");
    }
};

struct CSKBeamDepositsImpl : csk::detail::Store {
    using Store::Store;
    virtual CSKGpuBeamSlots slots() const { csk::detail::wrong_device("cskBeamDepositsGetSlots"); }
    virtual void compact() { csk::detail::wrong_device("cskBeamDepositsCompact"); }
    virtual CSKGpuBeamArrays arrays() const {
        csk::detail::wrong_device("cskBeamDepositsGetArrays");
    }
    virtual bool download(csk::detail::Pass&, uint32_t) {
        csk::detail::wrong_device("cskBeamDepositsDownload");
    }
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// A CPU store; H is its handle type.
template <class H> struct CpuStore final : H {
    CpuStore(CSKDeviceImpl* d, CSKDepositsDesc const& desc)
        : H(d), p(d, desc, std::is_same_v<H, CSKBeamDepositsImpl>) {}
    void clear() override { p.clear(); }
    int64_t count() const override { return p.count(); }
    int64_t capacity() const override { return p.capacity; }
    bool failed() const override { return p.failed(); }
    CSKDepositsDesc const& desc() const override { return p.desc; }
    Pass* pass() noexcept override { return &p; }

    Pass p;
};

} // namespace detail
CSK_NAMESPACE_END

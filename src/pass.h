// The stores of photon deposits and beams. The CPU store is appended to in blocks from any
// thread and taken in block order.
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

// The deposits of a pass joined in block order: n headers, n records, and n times if timed.
struct Joined {
    explicit Joined(CSKDeviceImpl* d) : headers(d), records(d), times(d) {}
    Buffer<uint8_t> headers, records;
    Buffer<PhotonTime> times;
    uint32_t n = 0;
};

class Pass {
  public:
    Pass(CSKDeviceImpl* d, CSKDepositsDesc const& desc, bool beams);
    Pass(Pass const&) = delete;
    Pass& operator=(Pass const&) = delete;

    // Appends to `block`. Drops deposits with a non-finite position (beams: either end) or, in
    // a timed pass, a non-finite t or h. Past the capacity or the budget the whole pass fails:
    // that append throws the failure (or returns false while `retrying`), and later appends
    // return false. A failed pass keeps its deposits until take(), as other blocks may append.
    bool append(uint32_t block, void const* headers, void const* records,
                CSKPhotonTime const* times, uint32_t n);
    // The deposits held. Excludes dropped deposits and those of a failing append.
    int64_t count() const { return count_.load(std::memory_order_relaxed); }
    bool failed() const { return failed_.load(std::memory_order_acquire); }
    // Empties the pass and clears its failure. Keeps one chunk for the next fill.
    void clear() noexcept;

    // Moves the deposits into a Taken without copying and empties the pass for reuse, also when
    // it throws: the failure of a failed pass, or CSK_ERROR_CAPACITY for more than 2^32 - 1
    // deposits.
    class Taken;
    Taken take();

    CSKDeviceImpl* const device;
    CSKDepositsDesc const desc;
    bool const beams;
    uint32_t const header_bytes; // sizeof(CSKPhotonHeader) or sizeof(CSKBeamHeader)
    int64_t const capacity;      // from the desc, or derived from the budget (CSKDepositsDesc)
    // The photons per build in cskPhotonMapRunPasses. Each retry halves it.
    uint64_t run_photons = UINT64_MAX;
    // Set by cskPhotonMapRunPasses while it traces a range it would retry: append does not throw.
    std::atomic<bool> retrying{false};

  private:
    // One append. Its kept deposits follow in memory: n headers, n times if timed, n records.
    struct Segment {
        Segment* next;
        uint32_t n;
    };
    struct Block {
        Segment* head = nullptr;
        Segment* tail = nullptr;
    };
    // A region allocator [Hanson 1990; Gay and Aiken 1998]: segments and run tables are claimed
    // from chunks that are freed whole.
    class Region {
      public:
        explicit Region(CSKDeviceImpl* d) : d_(d) {}
        Region(Region const&) = delete;
        Region& operator=(Region const&) = delete;
        ~Region() { d_->release(charged_); }
        // Returns room for `bytes`, which the caller has reserved with the device and the region
        // releases when destroyed. A claim never straddles chunks; a large one gets its own.
        std::byte* claim(std::size_t bytes, std::size_t chunk);
        void swap(Region& o) noexcept;
        // Takes the current chunk of o, emptied, unless this region already has one.
        void keep(Region& o) noexcept;
        int64_t bytes() const { return charged_; }

      private:
        CSKDeviceImpl* d_;
        std::vector<std::unique_ptr<std::byte[]>> full_; // and chunks that hold one large claim
        std::unique_ptr<std::byte[]> current_;
        std::byte* next_ = nullptr;
        std::size_t room_ = 0, size_ = 0; // of current_
        std::uintptr_t touched_ = 0;      // current_ is populated (or tried) below it; 0: none
        int64_t charged_ = 0;
    };
    // If the pass has not failed yet, stores f and throws it unless retrying. Otherwise false.
    bool fail(Failure const& f);

    std::mutex mutex_; // guards blocks_, region_ and failure_
    std::map<uint32_t, Block> blocks_;
    Region region_{device};
    std::atomic<int64_t> count_{0};
    std::atomic<bool> failed_{false};
    CSKError failure_code_ = CSK_ERROR_NONE;
    std::string failure_message_;
};

// The deposits of a pass after take(), still in their segments: blocks in increasing index
// order, and the appends of each block in order. join() copies them out, or index() lets a
// photon build read them in place. reset() frees the chunks, except one that the pass keeps.
class Pass::Taken {
  public:
    explicit Taken(Pass& pass);
    Taken(Taken const&) = delete;
    Taken& operator=(Taken const&) = delete;
    ~Taken() { reset(); }
    void reset() noexcept;

    // Copies the deposits in order into the buffers, which are emptied first and keep their
    // storage. Untimed, `times` is freed.
    void join(Buffer<uint8_t>& headers, Buffer<uint8_t>& records, Buffer<PhotonTime>& times) const;
    Joined join() const {
        Joined j(pass_.device);
        join(j.headers, j.records, j.times);
        j.n = n;
        return j;
    }

    // Deposits [first, first + n) in the layout of a segment: n headers, n times, n records.
    struct Run {
        uint8_t* headers;
        uint8_t const* times;
        uint8_t const* records;
        uint32_t first, n;
    };
    // Builds the run table: the headers and first deposit of each run, and the run of every
    // 2^kDir-th deposit, which narrows the search of run_of() (a sampled index [Jacobson 1989]).
    // Unless in_place(), the deposits are first copied into one run and the chunks freed.
    void index();
    // Whether a build that reads the deposits in place fits in what a derived capacity allows.
    bool in_place() const;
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
    // Calls f(run, from, to) for the part [from, to) of [lo, hi) in each run, in order.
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
    std::size_t table_bytes(std::size_t runs) const;
    void free_chunks() noexcept;

    Pass& pass_;
    std::size_t const hb_, tb_, rb_;
    std::size_t runs_ = 0;    // the number of segments
    Segment* head_ = nullptr; // the blocks' segments, chained in block order
    Region region_;
    OverwriteBuffer<uint8_t> one_; // the copy that index() makes unless in_place()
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

// The interface that the CPU and GPU stores share. clear throws a Failure.
struct Store : Object {
    using Object::Object;
    virtual void clear() = 0;
    virtual int64_t count() const noexcept = 0;
    virtual int64_t capacity() const noexcept = 0;
    virtual bool failed() const noexcept = 0;
    virtual CSKDepositsDesc const& desc() const noexcept = 0;
};

// Throws CSK_ERROR_INVALID_ARGUMENT unless the store is not null and on the map's device.
void check_store(Object const& map, Store const* store, char const* what);

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKPhotonDepositsImpl : csk::detail::Store {
    using Store::Store;
};

struct CSKBeamDepositsImpl : csk::detail::Store {
    using Store::Store;
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// A CPU store; H is its handle type.
template <class H> struct CpuStore final : H {
    CpuStore(CSKDeviceImpl* d, CSKDepositsDesc const& desc)
        : H(d), p(d, desc, std::is_same_v<H, CSKBeamDepositsImpl>) {}
    void clear() override { p.clear(); }
    int64_t count() const noexcept override { return p.count(); }
    int64_t capacity() const noexcept override { return p.capacity; }
    bool failed() const noexcept override { return p.failed(); }
    CSKDepositsDesc const& desc() const noexcept override { return p.desc; }

    Pass p;
};

} // namespace detail
CSK_NAMESPACE_END

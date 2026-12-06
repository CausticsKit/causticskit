// A pass's deposits, appended by blocks from any threads and joined in block order.
#pragma once

#include <opencaustics/photon.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "object.h"

OC_NAMESPACE_BEGIN
namespace detail {

// A pass's deposits joined in block order: n headers of header_bytes, n records of
// record_bytes, and n times if timed.
struct Joined {
    explicit Joined(OCDeviceImpl* d) : headers(d), records(d), times(d) {}
    Buffer<uint8_t> headers, records;
    Buffer<PhotonTime> times;
    uint32_t n = 0;
};

} // namespace detail
OC_NAMESPACE_END

OC_API_NAMESPACE_BEGIN

struct OCPassImpl : oc::detail::Object {
    OCPassImpl(OCDeviceImpl* d, OCPassDesc const& desc);

    // Appends to `block`, dropping deposits with a non-finite position (beams: either
    // end) or, in a timed pass, a non-finite t or h. Past the capacity or the budget the
    // pass fails as a whole: the append that fails it keeps and throws the failure, and
    // every later one returns false without an error; while `retrying`, the failing one
    // too. A failed pass keeps its deposits until take(), since other blocks may still be
    // appending.
    bool append(uint32_t block, void const* headers, void const* records, OCPhotonTime const* times,
                uint32_t n);
    // The deposits held: neither dropped nor in a failing append.
    int64_t count() const { return count_.load(std::memory_order_relaxed); }
    bool failed() const { return failed_.load(std::memory_order_acquire); }

    // Joins the blocks in increasing index order and empties the pass for reuse; when it
    // returns, the pass's storage is freed but for one chunk kept for its next fill. A
    // failed pass throws its failure (after emptying, keeping nothing); more than 2^32 - 1
    // deposits throw OC_ERROR_CAPACITY.
    oc::detail::Joined take();

    OCPassDesc const desc;
    uint32_t const header_bytes; // sizeof(OCPhotonHeader) or sizeof(OCBeamHeader)
    int64_t const capacity;      // desc's, or derived from the budget (OCPassDesc)
    // The host's photons per build in ocPhotonMapRunPasses, halved by its retries.
    uint64_t run_photons = UINT64_MAX;
    // Set by ocPhotonMapRunPasses while it traces a range whose failure it would retry, so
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
    // The pass's segments, claimed from chunks that are freed whole: region allocation
    // [Hanson 1990; Gay and Aiken 1998], as Embree's FastAllocator holds a BVH's nodes.
    // The device is charged each segment's bytes.
    class Region {
      public:
        explicit Region(OCDeviceImpl* d) : d_(d) {}
        Region(Region const&) = delete;
        Region& operator=(Region const&) = delete;
        ~Region() { d_->release(charged_); }
        // Room for `bytes`, already reserved, which the region charges once it is claimed.
        // A segment never straddles chunks; one of at least `chunk` bytes gets its own.
        std::byte* claim(std::size_t bytes, std::size_t chunk);
        void swap(Region& o) noexcept;
        // Takes o's current chunk, emptied, unless this region has one.
        void keep(Region& o) noexcept;

      private:
        OCDeviceImpl* d_;
        std::vector<std::unique_ptr<std::byte[]>> full_; // and segments' own chunks
        std::unique_ptr<std::byte[]> current_;
        std::byte* next_ = nullptr;
        std::size_t room_ = 0, size_ = 0; // current_'s
        std::uintptr_t touched_ = 0;      // current_ is populated (or tried) below it; 0: none
        int64_t charged_ = 0;
    };
    // Keeps f if the pass has not failed yet and throws it unless retrying; else false.
    bool fail(oc::detail::Failure const& f);

    std::mutex mutex_; // guards blocks_, region_ and failure_
    std::map<uint32_t, Block> blocks_;
    Region region_{device};
    std::atomic<int64_t> count_{0};
    std::atomic<bool> failed_{false};
    OCError failure_code_ = OC_ERROR_NONE;
    std::string failure_message_;
};

OC_API_NAMESPACE_END

// A pass's deposits, appended by blocks from any threads and joined in block order.
#pragma once

#include <opencaustics/photon.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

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

    // Appends to `block`, dropping deposits with a non-finite header or time. Past the
    // capacity or the budget the pass fails: the first failure is kept and thrown, and
    // later appends return false. Its deposits are freed by take(), since other blocks
    // may still be appending. False once failed.
    bool append(uint32_t block, void const* headers, void const* records, OCPhotonTime const* times,
                uint32_t n);
    int64_t count() const { return count_.load(std::memory_order_relaxed); }
    bool failed() const { return failed_.load(std::memory_order_acquire); }

    // Joins the blocks in increasing index order and empties the pass for reuse. A failed
    // pass throws its failure (after emptying); more than 2^32 - 1 deposits throw
    // OC_ERROR_CAPACITY.
    oc::detail::Joined take();

    OCPassDesc const desc;
    uint32_t const header_bytes; // sizeof(OCPhotonHeader) or sizeof(OCBeamHeader)

  private:
    struct Block {
        explicit Block(OCDeviceImpl* d) : headers(d), records(d), times(d) {}
        oc::detail::Buffer<uint8_t> headers, records;
        oc::detail::Buffer<oc::PhotonTime> times;
    };
    void fail(oc::detail::Failure const& f);

    std::mutex mutex_; // guards blocks_' structure and failure_
    std::map<uint32_t, Block> blocks_;
    std::atomic<int64_t> count_{0};
    std::atomic<bool> failed_{false};
    OCError failure_code_ = OC_ERROR_NONE;
    std::string failure_message_;
};

OC_API_NAMESPACE_END

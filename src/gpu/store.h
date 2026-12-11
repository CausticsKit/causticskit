// What the photon store (deposits.h) and the beam store (beams.h) share: their arrays of headers
// (PhotonNode or beam::Header), records and times, and their download.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include "../object.h"
#include "../pass.h"
#include "device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

inline cudaStream_t stream(Gpu const& g) {
    return static_cast<cudaStream_t>(g.desc.stream);
}

// Every array at max_align_t's 16 B, a record's most (is_record).
constexpr std::size_t kStoreAlign = 16;

// n x bytes, or a Failure (CSK_ERROR_OUT_OF_MEMORY) past size_t.
std::size_t product(uint64_t n, uint64_t bytes);

struct StoreArrays {
    DeviceMemory headers, records, times;

    // Frees what they hold, then allocates n of each (times: where timed), or a Failure.
    void allocate(CSKDeviceImpl* d, uint64_t n, std::size_t header_bytes, uint32_t record_bytes,
                  bool timed, char const* what);
    DepositArrays view() const;
    // The first `count` appended to `block` of `pass` as cskPassAppend's arrays through the
    // host copy `staging`, after the work queued on d's stream, then count 0. A failed pass
    // refuses every append until it is taken, so they could only go into another pass: they are
    // dropped (count 0, false). A failed copy is a Failure, count kept for a retry.
    bool download(CSKDeviceImpl* d, OverwriteBuffer<unsigned char>& staging, uint32_t& count,
                  std::size_t header_bytes, uint32_t record_bytes, bool timed, CSKPassImpl& pass,
                  uint32_t block, char const* what) const;
};

} // namespace detail
CSK_NAMESPACE_END

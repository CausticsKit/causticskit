// What the photon store (gpu_deposits.h) and the beam store (gpu_beams.h) share: the arrays of
// headers (PhotonHeader or beam::Header), records and times, and the download.
#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_device.h"
#include "object.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// Every array is aligned to 16 B, the most a record needs (is_record).
constexpr std::size_t kStoreAlign = 16;

// n x bytes. Throws a Failure (CSK_ERROR_OUT_OF_MEMORY) if the product overflows size_t.
std::size_t product(uint64_t n, uint64_t bytes);

struct StoreArrays {
    DeviceMemory headers, records, times;

    // Frees the arrays, then allocates n of each (times only if timed). Throws a Failure.
    void allocate(CSKDeviceImpl* d, uint64_t n, std::size_t header_bytes, uint32_t record_bytes,
                  bool timed, char const* what);
    DepositArrays view() const;
    // Appends the first `count` deposits to `block` of `pass` through the host copy `staging`,
    // after the work queued on the stream of d, then sets count to 0. A failed pass takes no
    // append: count is set to 0 and the call returns false. A failed copy throws a Failure and
    // keeps count for a retry.
    bool download(CSKDeviceImpl* d, OverwriteBuffer<unsigned char>& staging, uint32_t& count,
                  std::size_t header_bytes, uint32_t record_bytes, bool timed, Pass& pass,
                  uint32_t block, char const* what) const;
};

} // namespace detail
CSK_NAMESPACE_END

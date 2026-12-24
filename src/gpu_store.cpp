#include "gpu_store.h"

#include <cuda_runtime_api.h>
#include <limits>
#include <utility>

CSK_NAMESPACE_BEGIN
namespace detail {

std::size_t product(uint64_t n, uint64_t bytes) {
    if (bytes && n > std::numeric_limits<std::size_t>::max() / bytes)
        throw Failure(CSK_ERROR_OUT_OF_MEMORY, "a GPU store: too large");
    return static_cast<std::size_t>(n * bytes);
}

void StoreArrays::allocate(CSKDeviceImpl* d, uint64_t n, std::size_t header_bytes,
                           uint32_t record_bytes, bool timed, char const* what) {
    headers.allocate(d, product(n, header_bytes), kStoreAlign, what);
    records.allocate(d, product(n, record_bytes), kStoreAlign, what);
    if (timed)
        times.allocate(d, product(n, sizeof(PhotonTime)), kStoreAlign, what);
}

DepositArrays StoreArrays::view() const {
    DepositArrays v;
    v.headers = static_cast<unsigned char*>(headers.get());
    v.records = static_cast<unsigned char*>(records.get());
    v.times = static_cast<PhotonTime*>(times.get());
    return v;
}

bool StoreArrays::download(CSKDeviceImpl* d, OverwriteBuffer<unsigned char>& staging,
                           uint32_t& count, std::size_t header_bytes, uint32_t record_bytes,
                           bool timed, Pass& pass, uint32_t block, char const* what) const {
    if (pass.failed()) {
        count = 0;
        return false;
    }
    if (count == 0)
        return true;
    Gpu const& g = *d->gpu;
    Scope const s(g);
    // The arrays of an Append, one after another: headers, times, records.
    std::size_t const n = count, hb = product(n, header_bytes),
                      tb = timed ? product(n, sizeof(PhotonTime)) : 0,
                      rb = product(n, record_bytes);
    staging.resize_for_overwrite(hb + tb + rb, what);
    unsigned char* const h = staging.data();
    auto const copy = [&](void* to, DeviceMemory const& from, std::size_t size) {
        if (size)
            check_cuda(cudaMemcpyAsync(to, from.get(), size, cudaMemcpyDeviceToHost, stream(g)),
                       "cudaMemcpyAsync");
    };
    copy(h, headers, hb);
    copy(h + hb, times, tb);
    copy(h + hb + tb, records, rb);
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    return pass.append(block, h, h + hb + tb,
                       tb ? reinterpret_cast<CSKPhotonTime const*>(h + hb) : nullptr,
                       std::exchange(count, 0u));
}

} // namespace detail
CSK_NAMESPACE_END

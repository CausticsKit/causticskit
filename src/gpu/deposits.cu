// A wave's deposits compacted in slot order, as mr-sanders' photon_compact (gpu/kernel/path.cu:
// 347-385 at e081502) with CUB's stable select (device_select.cuh: "maintain their original
// relative ordering"). Records have the host's size, which no typed select takes, so the select
// lists the kept slots and one kernel copies each.
#include <cub/device/device_select.cuh>
#include <cuda_runtime_api.h>
#include <thrust/iterator/counting_iterator.h>

#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// What cskPassAppend keeps (CSKPassImpl::append), of what the host stored.
struct Keep {
    PhotonNode const* nodes;
    PhotonTime const* times;
    uint8_t const* stored;

    __device__ bool operator()(uint32_t i) const {
        if (!stored[i])
            return false;
        Vec3f const p = nodes[i].pos;
        return is_finite(p.x) && is_finite(p.y) && is_finite(p.z) &&
               (!times || (is_finite(times[i].t) && is_finite(times[i].h)));
    }
};

cudaError_t select_kept(void* scratch, std::size_t& bytes, Keep const& keep, uint32_t* index,
                        uint32_t* kept, uint32_t n, cudaStream_t stream) {
    return cub::DeviceSelect::If(scratch, bytes, thrust::counting_iterator<uint32_t>(0), index,
                                 kept, static_cast<int>(n), keep, stream);
}

template <class W>
__global__ void gather_kernel(DepositArrays slots, uint32_t const* index, uint32_t n,
                              DepositArrays store, uint32_t at, uint32_t words) {
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    std::size_t const i = index[k], j = std::size_t{at} + k;
    store.nodes[j] = slots.nodes[i];
    if (slots.times)
        store.times[j] = slots.times[i];
    auto const* from = reinterpret_cast<W const*>(slots.records) + i * words;
    auto* const to = reinterpret_cast<W*>(store.records) + j * words;
    for (uint32_t w = 0; w < words; ++w)
        to[w] = from[w];
}

} // namespace

int select_deposits_bytes(uint32_t n, std::size_t& bytes) noexcept {
    bytes = 0;
    return select_kept(nullptr, bytes, Keep{}, nullptr, nullptr, n, nullptr);
}

int select_deposits(DepositArrays const& slots, uint32_t n, void* scratch, std::size_t bytes,
                    uint32_t* index, uint32_t* kept, void* stream) noexcept {
    return select_kept(scratch, bytes, Keep{slots.nodes, slots.times, slots.stored}, index, kept,
                       n, static_cast<cudaStream_t>(stream));
}

int gather_deposits(DepositArrays const& slots, uint32_t const* index, uint32_t n,
                    DepositArrays const& store, uint32_t at, uint32_t record_bytes,
                    void* stream) noexcept {
    uint32_t const block = 256, grid = (n + block - 1) / block;
    auto const s = static_cast<cudaStream_t>(stream);
    // Records by words where every record starts on one (the arrays are 16 B aligned).
    if (record_bytes % 4 == 0)
        gather_kernel<uint32_t>
            <<<grid, block, 0, s>>>(slots, index, n, store, at, record_bytes / 4);
    else
        gather_kernel<unsigned char>
            <<<grid, block, 0, s>>>(slots, index, n, store, at, record_bytes);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END

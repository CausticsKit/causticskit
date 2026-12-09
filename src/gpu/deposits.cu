// A wave's deposits compacted in slot order, as mr-sanders' photon_compact (gpu/kernel/path.cu:
// 347-385 at e081502) with CUB's stable select (device_select.cuh: "maintain their original
// relative ordering"), and a wave's beams in key order (plan-gm D1) by CUB's radix sort first.
// Records have the host's size, which no typed select takes, so the select lists the kept slots
// and one kernel copies each.
#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime_api.h>
#include <thrust/iterator/counting_iterator.h>
#include <type_traits>

#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// What cskPassAppend keeps (CSKPassImpl::append) of the slots the host filled, a photon store's
// flagged ones or each beam a store's count reached: the position leads both headers, pos or p0
// then p1.
template <class H> struct Keep {
    H const* headers;
    PhotonTime const* times;
    uint8_t const* stored; // a photon store's

    __device__ bool operator()(uint32_t i) const {
        if (stored && !stored[i])
            return false;
        auto const* p = reinterpret_cast<float const*>(headers + i);
        for (int c = 0; c < (std::is_same_v<H, beam::Header> ? 6 : 3); ++c)
            if (!is_finite(p[c]))
                return false;
        return !times || (is_finite(times[i].t) && is_finite(times[i].h));
    }
};

// The kept of the slots `in` lists, in its order.
template <class H, class In>
cudaError_t select_kept(void* scratch, std::size_t& bytes, DepositArrays const& slots, In in,
                        uint32_t* index, uint32_t* kept, uint32_t n, cudaStream_t stream) {
    Keep<H> const keep{reinterpret_cast<H const*>(slots.headers), slots.times, slots.stored};
    return cub::DeviceSelect::If(scratch, bytes, in, index, kept, static_cast<int>(n), keep,
                                 stream);
}

cudaError_t sort_keys(void* scratch, std::size_t& bytes, uint64_t const* keys, uint64_t* keys_out,
                      uint32_t const* iota, uint32_t* order, uint32_t n, cudaStream_t stream) {
    return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, keys_out, iota, order,
                                           static_cast<int>(n), 0, 64, stream);
}

__global__ void iota_kernel(uint32_t* to, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        to[i] = i;
}

template <class H, class W>
__global__ void gather_kernel(DepositArrays slots, uint32_t const* index, uint32_t n,
                              DepositArrays store, uint32_t at, uint32_t words) {
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    std::size_t const i = index[k], j = std::size_t{at} + k;
    reinterpret_cast<H*>(store.headers)[j] = reinterpret_cast<H const*>(slots.headers)[i];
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
    return select_kept<PhotonNode>(nullptr, bytes, {}, thrust::counting_iterator<uint32_t>(0),
                                   nullptr, nullptr, n, nullptr);
}

int select_deposits(DepositArrays const& slots, uint32_t n, void* scratch, std::size_t bytes,
                    uint32_t* index, uint32_t* kept, void* stream) noexcept {
    return select_kept<PhotonNode>(scratch, bytes, slots, thrust::counting_iterator<uint32_t>(0),
                                   index, kept, n, static_cast<cudaStream_t>(stream));
}

int order_beams_bytes(uint32_t n, std::size_t& bytes) noexcept {
    std::size_t sort = 0, select = 0;
    cudaError_t e = sort_keys(nullptr, sort, nullptr, nullptr, nullptr, nullptr, n, nullptr);
    if (e == cudaSuccess)
        e = select_kept<beam::Header>(nullptr, select, {}, static_cast<uint32_t const*>(nullptr),
                                      nullptr, nullptr, n, nullptr);
    bytes = std::max(sort, select);
    return e;
}

int order_beams(DepositArrays const& slots, uint64_t const* keys, uint64_t* keys_out,
                uint32_t const* iota, uint32_t* order, uint32_t n, void* scratch, std::size_t bytes,
                uint32_t* index, uint32_t* kept, void* stream) noexcept {
    auto const s = static_cast<cudaStream_t>(stream);
    cudaError_t const e = sort_keys(scratch, bytes, keys, keys_out, iota, order, n, s);
    return e != cudaSuccess
               ? e
               : select_kept<beam::Header>(scratch, bytes, slots,
                                           static_cast<uint32_t const*>(order), index, kept, n, s);
}

int fill_iota(uint32_t* to, uint32_t n, void* stream) noexcept {
    iota_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(to, n);
    return cudaPeekAtLastError();
}

template <class H>
cudaError_t gather(DepositArrays const& slots, uint32_t const* index, uint32_t n,
                   DepositArrays const& store, uint32_t at, uint32_t record_bytes, cudaStream_t s) {
    // Records by words where every record starts on one (the arrays are 16 B aligned).
    if (record_bytes % 4 == 0)
        gather_kernel<H, uint32_t>
            <<<blocks(n), kBlock, 0, s>>>(slots, index, n, store, at, record_bytes / 4);
    else
        gather_kernel<H, unsigned char>
            <<<blocks(n), kBlock, 0, s>>>(slots, index, n, store, at, record_bytes);
    return cudaPeekAtLastError();
}

int gather_deposits(DepositArrays const& slots, bool beams, uint32_t const* index, uint32_t n,
                    DepositArrays const& store, uint32_t at, uint32_t record_bytes,
                    void* stream) noexcept {
    auto const s = static_cast<cudaStream_t>(stream);
    return beams ? gather<beam::Header>(slots, index, n, store, at, record_bytes, s)
                 : gather<PhotonNode>(slots, index, n, store, at, record_bytes, s);
}

} // namespace detail
CSK_NAMESPACE_END

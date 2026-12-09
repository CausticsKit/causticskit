#include <cuda_runtime_api.h>

#include "../knn.h"
#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void knn_radii_kernel(PhotonNode const* nodes, uint32_t n, uint32_t N, float cap2,
                                 unsigned char* radii, std::size_t stride) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float d2[kKnnHeap];
    *reinterpret_cast<float*>(radii + i * stride) = sqrtf(knn_radius2(nodes, n, i, N, cap2, d2));
}

// A time neighbour, by distance, and a neighbour's image, by time difference, then by distance.
struct alignas(8) TimeNeighbour {
    float d2, t;
};
__device__ bool operator<(TimeNeighbour a, TimeNeighbour b) {
    return a.d2 < b.d2;
}
struct alignas(8) TimeImage {
    float dt, d2;
};
__device__ bool operator<(TimeImage a, TimeImage b) {
    return a.dt < b.dt || (a.dt == b.dt && a.d2 < b.d2);
}

// A thread's heap among its warp's, interleaved as CUDA lays out local memory: the warp's
// threads reach one entry at adjacent addresses.
constexpr uint32_t kWarp = 32;
template <class T> struct Interleaved {
    T* p;
    __device__ T& operator[](uint32_t j) const { return p[std::size_t{j} * kWarp]; }
};
template <class T> __device__ Interleaved<T> heap_of(T* heaps, uint32_t thread, uint32_t size) {
    return {heaps + std::size_t{thread / kWarp} * size * kWarp + thread % kWarp};
}

// photon_map.cpp's time_widths for node i: its N nearest timed neighbours in nb, as
// knn_radius2's, and their kept nearest images in a heap of kept in place of nth_element, so
// that a tie in time keeps the nearer. Where neighbours tie in distance at the N-th, the CPU's
// heap may keep others. False with fewer than kept found: h = 1 and r2 unset.
__device__ bool time_width(PhotonNode const* p, uint32_t n, uint32_t i, PhotonTime const* times,
                           uint32_t N, uint32_t kept, float cap2, Interleaved<TimeNeighbour> nb,
                           Interleaved<TimeImage> images, float& r2, float& h) {
    uint32_t k = 0;
    r2 = cap2;
    walk(
        p, n, p[i].pos, [&](uint32_t) { return r2; },
        [&](uint32_t j, float x) {
            if (!(x < r2) || !(times[j].h < 1.0f))
                return;
            TimeNeighbour const e{x, times[j].t};
            if (k == N) {
                replace_top(nb, N, e);
            } else {
                nb[k++] = e;
                sift_up(nb, k);
            }
            if (k == N)
                r2 = nb[0].d2;
        });
    h = 1.0f;
    if (k < kept)
        return false;
    float const t = times[i].t;
    uint32_t m = 0;
    for (uint32_t j = 0; j < k; ++j) {
        float const dt[3] = {fabsf(nb[j].t - t), nb[j].t + t, 2.0f - nb[j].t - t};
        for (float const x : dt) {
            TimeImage const c{x, nb[j].d2};
            if (m < kept) {
                images[m++] = c;
                sift_up(images, m);
            } else if (c < images[0]) {
                replace_top(images, kept, c);
            }
        }
    }
    r2 = 0.0f;
    for (uint32_t j = 0; j < kept; ++j)
        r2 = fmaxf(r2, images[j].d2);
    h = fminf(images[0].dt, 1.0f);
    return true;
}

// time_width's stage, a grid-stride loop: `in`, the nodes' times, is read alone, `out` takes
// them with their widths, and each thread's heaps are N entries of nb and kept of images.
__global__ void time_widths_kernel(PhotonNode* nodes, uint32_t n, PhotonTime const* in,
                                   PhotonTime* out, uint32_t N, uint32_t kept, float cap2,
                                   TimeNeighbour* nb, TimeImage* images) {
    uint32_t const first = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    auto const heap = heap_of(nb, first, N);
    auto const kept_heap = heap_of(images, first, kept);
    for (uint32_t i = first; i < n; i += threads) {
        PhotonTime x = in[i];
        float r2;
        if (x.h < 1.0f && time_width(nodes, n, i, in, N, kept, cap2, heap, kept_heap, r2, x.h))
            nodes[i].radius = sqrtf(r2);
        out[i] = x;
    }
}

// Its threads: a quarter of those an SM holds, rounded up to whole blocks of 128 (down could be
// none). Cache- and memory-bound kernels can run faster on fewer threads than the GPU holds
// [Rogers et al. 2012, Cache-Conscious Wavefront Scheduling; Kayiran et al. 2013, Neither More
// Nor Less]; a timed build of 270,000 to 4,000,000 deposits takes 0.61-0.67 of its time on all of
// them on an RTX 3090 and 0.46-0.82 on an RTX 4070 Laptop, within 0.04 of the best count measured
// on each (PLAN.md 33).
constexpr uint32_t kWidthBlock = 128, kWidthDivisor = 4;

} // namespace

int time_width_heaps(uint32_t n, uint32_t N, uint32_t kept, uint32_t& threads,
                     std::size_t& bytes) noexcept {
    int device = 0, sms = 0, per_sm = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess)
        e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e == cudaSuccess)
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, time_widths_kernel, kWidthBlock,
                                                          0);
    uint32_t const per = (static_cast<uint32_t>(per_sm) + kWidthDivisor - 1) / kWidthDivisor;
    threads =
        (min)((n + kWidthBlock - 1) / kWidthBlock, static_cast<uint32_t>(sms) * per) * kWidthBlock;
    bytes = std::size_t{threads} * (N * sizeof(TimeNeighbour) + kept * sizeof(TimeImage));
    return e;
}

int time_widths(void* nodes, uint32_t n, void const* in, void* out, uint32_t N, uint32_t kept,
                float cap2, void* heaps, uint32_t threads, void* stream) noexcept {
    auto* const nb = static_cast<TimeNeighbour*>(heaps);
    time_widths_kernel<<<threads / kWidthBlock, kWidthBlock, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode*>(nodes), n, static_cast<PhotonTime const*>(in),
        static_cast<PhotonTime*>(out), N, kept, cap2, nb,
        static_cast<TimeImage*>(static_cast<void*>(nb + std::size_t{threads} * N)));
    return cudaPeekAtLastError();
}

int knn_radii(void const* nodes, uint32_t n, uint32_t N, float cap2, float* radii,
              std::size_t stride, void* stream) noexcept {
    knn_radii_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(nodes), n, N, cap2, reinterpret_cast<unsigned char*>(radii),
        stride);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END

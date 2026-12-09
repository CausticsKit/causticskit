#include <cuda_runtime_api.h>

#include "../beam_widths.h"
#include "../knn.h"
#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void knn_radii_kernel(PhotonNode const* nodes, uint32_t n, uint32_t N, float cap2,
                                 unsigned char* radii, std::size_t stride,
                                 unsigned char const* skip) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (skip && skip[i]))
        return;
    float d2[kKnnHeap];
    *reinterpret_cast<float*>(radii + i * stride) = sqrtf(knn_radius2(nodes, n, i, N, cap2, d2));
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

// time_width's stage, a grid-stride loop: `in`, the nodes' times, is read alone, `out` takes
// them with their widths, `set` whether a width set the radius, and each thread's heaps are N
// entries of nb and kept of images.
__global__ void time_widths_kernel(PhotonNode* nodes, uint32_t n, PhotonTime const* in,
                                   PhotonTime* out, unsigned char* set, uint32_t N, uint32_t kept,
                                   float cap2, TimeNeighbour* nb, TimeImage* images) {
    uint32_t const first = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    auto const heap = heap_of(nb, first, N);
    auto const kept_heap = heap_of(images, first, kept);
    for (uint32_t i = first; i < n; i += threads) {
        PhotonTime x = in[i];
        float r2;
        set[i] = x.h < 1.0f && time_width(
                                   nodes, n, i, in, [in](uint32_t j) { return in[j].h < 1.0f; }, N,
                                   kept, cap2, heap, kept_heap, r2, x.h);
        if (set[i])
            nodes[i].radius = sqrtf(r2);
        out[i] = x;
    }
}

// beam_time_width's stage over the beams in kd order (index), a grid-stride loop as
// time_widths_kernel's: `in`, their times, is read alone, `out` takes them with their widths, and
// each thread's heaps are M entries of nb and kept of images.
__global__ void beam_widths_kernel(beam::Header const* beams, uint32_t const* index,
                                   Bounds3f const* boxes, uint32_t n, PhotonTime const* in,
                                   PhotonTime* out, uint32_t M, uint32_t kept, float max_radius,
                                   TimeNeighbour* nb, TimeImage* images) {
    uint32_t const first = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    auto const heap = heap_of(nb, first, M);
    auto const kept_heap = heap_of(images, first, kept);
    for (uint32_t p = first; p < n; p += threads) {
        uint32_t const i = index[p];
        PhotonTime x = in[i];
        if (x.h < 1.0f)
            x.h = beam_time_width(beams, in, index, boxes, n, i, M, kept, max_radius, heap,
                                  kept_heap);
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

// A widths kernel's threads and the bytes of their heaps of N and kept.
template <class Kernel>
int width_heaps(Kernel kernel, uint32_t n, uint32_t N, uint32_t kept, uint32_t& threads,
                std::size_t& bytes) noexcept {
    int device = 0, sms = 0, per_sm = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess)
        e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e == cudaSuccess)
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kWidthBlock, 0);
    uint32_t const per = (static_cast<uint32_t>(per_sm) + kWidthDivisor - 1) / kWidthDivisor;
    threads =
        (min)((n + kWidthBlock - 1) / kWidthBlock, static_cast<uint32_t>(sms) * per) * kWidthBlock;
    bytes = std::size_t{threads} * (N * sizeof(TimeNeighbour) + kept * sizeof(TimeImage));
    return e;
}

} // namespace

int time_width_heaps(uint32_t n, uint32_t N, uint32_t kept, uint32_t& threads,
                     std::size_t& bytes) noexcept {
    return width_heaps(time_widths_kernel, n, N, kept, threads, bytes);
}

int beam_width_heaps(uint32_t n, uint32_t M, uint32_t kept, uint32_t& threads,
                     std::size_t& bytes) noexcept {
    return width_heaps(beam_widths_kernel, n, M, kept, threads, bytes);
}

int time_widths(void* nodes, uint32_t n, void const* in, void* out, unsigned char* set, uint32_t N,
                uint32_t kept, float cap2, void* heaps, uint32_t threads, void* stream) noexcept {
    auto* const nb = static_cast<TimeNeighbour*>(heaps);
    time_widths_kernel<<<threads / kWidthBlock, kWidthBlock, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode*>(nodes), n, static_cast<PhotonTime const*>(in),
        static_cast<PhotonTime*>(out), set, N, kept, cap2, nb,
        static_cast<TimeImage*>(static_cast<void*>(nb + std::size_t{threads} * N)));
    return cudaPeekAtLastError();
}

int beam_widths(void const* beams, uint32_t const* index, Bounds3f const* boxes, uint32_t n,
                void const* in, void* out, uint32_t M, uint32_t kept, float max_radius, void* heaps,
                uint32_t threads, void* stream) noexcept {
    auto* const nb = static_cast<TimeNeighbour*>(heaps);
    beam_widths_kernel<<<threads / kWidthBlock, kWidthBlock, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), index, boxes, n,
        static_cast<PhotonTime const*>(in), static_cast<PhotonTime*>(out), M, kept, max_radius, nb,
        static_cast<TimeImage*>(static_cast<void*>(nb + std::size_t{threads} * M)));
    return cudaPeekAtLastError();
}

int knn_radii(void const* nodes, uint32_t n, uint32_t N, float cap2, float* radii,
              std::size_t stride, unsigned char const* skip, void* stream) noexcept {
    knn_radii_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(nodes), n, N, cap2, reinterpret_cast<unsigned char*>(radii),
        stride, skip);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END

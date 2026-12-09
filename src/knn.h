// The Knn radius stage's search, shared by the CPU build (photon_map.cpp) and a GPU's kernels
// (gpu/knn.cu): the library's public headers only, as a .cu takes.
#pragma once

#include <causticskit/photon.h>

#include <cmath>

CSK_NAMESPACE_BEGIN
namespace detail {

// knn_radius2's Scan (walk; 32: unsourced). With replace_top, mr-sanders' radius stage took
// 0.74-0.82 of its time at kLeaf's scan with a pop and a push, on four scenes, one of them
// also rendered on the GPU (PLAN.md 23).
inline constexpr uint32_t kKnnScan = 32;
// gpu/knn.cu's heap: a deposit and its neighbours (64: unsourced; mr-sanders takes 16).
inline constexpr uint32_t kKnnHeap = 65;

// A max-heap's top replaced by a smaller x in one sift down, where a pop and a push sift
// twice (Python's heapq.heapreplace; FAISS 1.8.0 heap_replace_top).
template <class Heap, class T, class Index>
CSK_HD inline void replace_top(Heap heap, Index n, T x) {
    Index i = 0;
    for (Index c; (c = 2 * i + 1) < n; i = c) {
        c += (c + 1 < n && heap[c] < heap[c + 1]);
        if (!(x < heap[c]))
            break;
        heap[i] = heap[c];
    }
    heap[i] = x;
}

// std::push_heap, which a kernel lacks: heap[n - 1] sifted up the max-heap heap[0, n - 1).
template <class Heap, class Index> CSK_HD inline void sift_up(Heap heap, Index n) {
    auto const x = heap[n - 1];
    Index i = n - 1;
    for (Index parent; i > 0 && heap[parent = (i - 1) / 2] < x; i = parent)
        heap[i] = heap[parent];
    heap[i] = x;
}

// MRS build: the squared distance from node i to its Np-th neighbour, capped [Jar08 5,
// BMP77], by Jensen's heap search [Jen01c 2.3.4] in d2's min(N, n) floats; the N = Np + 1
// nearest count the deposit itself. It is the N-th smallest d2, whatever order the walk
// finds them in, so every caller's is the same bit for bit where none contracts a product
// and a sum (CausticsKitOptions.cmake; CMakeLists.txt for gpu/knn.cu) and no squared
// coordinate difference is subnormal, which the CPU's builds flush to zero (fp_env.h) and a
// kernel keeps.
template <class Index>
CSK_HD inline float knn_radius2(PhotonNode const* p, uint32_t n, uint32_t i, Index N, float cap2,
                                float* d2) {
    Index k = 0;
    float r2 = cap2;
    walk<kKnnScan>(
        p, n, p[i].pos, [&](uint32_t) { return r2; },
        [&](uint32_t, float x) {
            if (!(x < r2))
                return;
            if (k == N) {
                replace_top(d2, N, x);
            } else {
                d2[k++] = x;
                sift_up(d2, k);
            }
            if (k == N)
                r2 = d2[0];
        });
    return r2;
}

// The time widths' M + 1 neighbours, M = max(2 Np, cube root of the timed count) for Np = knn
// (photon_map.cpp time_widths).
inline uint64_t time_neighbours(uint32_t knn, uint32_t n_timed) {
    return (max)(2 * uint64_t{knn},
                 static_cast<uint64_t>(std::cbrt(static_cast<double>(n_timed)))) +
           1;
}

} // namespace detail
CSK_NAMESPACE_END

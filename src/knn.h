// The Knn radius and time width stages' searches, shared by the CPU build (photon_map.cpp) and a
// GPU's kernels (gpu_knn.cu): the library's public headers only, as a .cu takes.
#pragma once

#include <causticskit/photon.h>

#include <cmath>

CSK_NAMESPACE_BEGIN
namespace detail {

// knn_radius2's and time_width's Scan (walk; 32, no source). With replace_top, the radius stage
// took 0.74-0.82 of its time at a scan of 8 with a pop and a push, on four scenes, one of them
// also rendered on the GPU; a timed build, 0.91-0.96 of its time at a scan of 8 on the CPU and
// 0.82-0.87 on an RTX 3090.
inline constexpr uint32_t kKnnScan = 32;
// gpu_knn.cu's heap: a deposit and its neighbours (64, no source: heaps of 17 and 129 found Np 16's
// radii as fast).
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

// The squared distance from node i to its Np-th neighbour, capped [Jar08 5, BMP77], by Jensen's
// heap search [Jen01c 2.3.4] in d2's min(N, n) floats; the N = Np + 1 nearest count the deposit
// itself. It is the N-th smallest d2, whatever order the walk finds them in, so every caller's is
// the same bit for bit where none contracts a product and a sum (CausticsKitOptions.cmake;
// CMakeLists.txt for gpu_knn.cu) and no squared coordinate difference is subnormal, which the CPU's
// builds flush to zero (fp_env.h) and a kernel keeps.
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

// A time neighbour, by distance, and a neighbour's image, by time difference, then by distance.
struct alignas(8) TimeNeighbour {
    float d2, t;
};
CSK_HD inline bool operator<(TimeNeighbour a, TimeNeighbour b) {
    return a.d2 < b.d2;
}
struct alignas(8) TimeImage {
    float dt, d2;
};
CSK_HD inline bool operator<(TimeImage a, TimeImage b) {
    return a.dt < b.dt || (a.dt == b.dt && a.d2 < b.d2);
}

// Image c into the max-heap of the kept nearest in time, images[0, m), m growing to kept.
template <class Images, class Index>
CSK_HD inline void add_image(Images images, Index kept, Index& m, TimeImage c) {
    if (m < kept) {
        images[m++] = c;
        sift_up(images, m);
    } else if (c < images[0]) {
        replace_top(images, kept, c);
    }
}

// A neighbour's images in time about t: itself and its mirrors at the shutter's ends [Sil86
// 2.10].
template <class Images, class Index>
CSK_HD inline void add_images(Images images, Index kept, Index& m, float t, TimeNeighbour e) {
    float const dt[3] = {std::abs(e.t - t), e.t + t, 2.0f - e.t - t};
    for (float const x : dt)
        add_image(images, kept, m, TimeImage{x, e.d2});
}

// A timed deposit's Np + 1 nearest in time among its M + 1 nearest timed ones (itself included) set
// both its radius and its half width [CJ02 7.1, where M = 2 Np], a neighbour counted with its
// mirror images at the shutter's ends [Sil86 2.10]. For node i, its N = M + 1 nearest timed
// (timed(j)) in nb, as knn_radius2's, and their kept = Np + 1 nearest images in time in a heap, so
// that a tie in time keeps the nearer. False with fewer than kept found: h = 1 and r2 unset.
// Callers that walk the same node order get the same widths bit for bit, under knn_radius2's
// conditions and with no subnormal time or time difference; neighbours tied in distance at the N-th
// are kept by the order they are met in.
template <class Index, class Timed, class Neighbours, class Images>
CSK_HD inline bool time_width(PhotonNode const* p, uint32_t n, uint32_t i, PhotonTime const* times,
                              Timed&& timed, Index N, Index kept, float cap2, Neighbours nb,
                              Images images, float& r2, float& h) {
    Index k = 0;
    r2 = cap2;
    walk<kKnnScan>(
        p, n, p[i].pos, [&](uint32_t) { return r2; },
        [&](uint32_t j, float x) {
            if (!(x < r2) || !timed(j))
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
    Index m = 0;
    for (Index j = 0; j < k; ++j)
        add_images(images, kept, m, times[i].t, nb[j]);
    r2 = 0.0f;
    for (Index j = 0; j < kept; ++j)
        r2 = (max)(r2, images[j].d2);
    h = (min)(images[0].dt, 1.0f);
    return true;
}

// time_width's N = M + 1 neighbours for Np = knn: M = max(2 Np [CJ02 7.1], cbrt n), n the timed
// count. With r^2 ~ M / n and h ~ Np / M, c r^2 + c' h^2 is least at M ~ Np^(2/3) n^(1/3)
// (derived, on surfaces; n^(1/4) at points in volumes); its Np^(2/3) lost at equal time. Unlike
// 2 Np alone, cbrt n lets h -> 0, as CJ02 7.1's consistency needs; it tied with 2 Np at equal
// time on examples/motion.cpp (RMSE geomean 1.001 over 20 budgets).
inline uint64_t time_neighbours(uint32_t knn, uint32_t n_timed) {
    return (max)(2 * uint64_t{knn},
                 static_cast<uint64_t>(std::cbrt(static_cast<double>(n_timed)))) +
           1;
}

} // namespace detail
CSK_NAMESPACE_END

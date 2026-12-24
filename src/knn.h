// The searches of the Knn radius and time width stages, shared by the CPU build (photon_map.cpp)
// and the GPU kernels (gpu_knn.cu). It includes public headers only.
#pragma once

#include <causticskit/photon.h>

#include <cfloat>
#include <cmath>

CSK_NAMESPACE_BEGIN
namespace detail {

// The most neighbours the GPU radius stage finds, counting the deposit itself (gpu_knn.cu).
inline constexpr uint32_t kKnnMost = 65;

// Replaces the top of a max-heap by a smaller x in one sift down (Python's heapq.heapreplace,
// FAISS heap_replace_top).
template <class T, class Index> inline void replace_top(T* heap, Index n, T x) {
    Index i = 0;
    for (Index c; (c = 2 * i + 1) < n; i = c) {
        c += (c + 1 < n && heap[c] < heap[c + 1]);
        if (!(x < heap[c]))
            break;
        heap[i] = heap[c];
    }
    heap[i] = x;
}

// Sifts heap[n - 1] up the max-heap heap[0, n - 1). Tested faster than std::push_heap.
template <class T, class Index> inline void sift_up(T* heap, Index n) {
    T const x = heap[n - 1];
    Index i = n - 1;
    for (Index parent; i > 0 && heap[parent = (i - 1) / 2] < x; i = parent)
        heap[i] = heap[parent];
    heap[i] = x;
}

// Keeps the n smallest of the values pushed, in a max-heap at heap[0, n) [Jen01c 2.3.4].
template <class T, class Index> struct MaxHeap {
    T* heap;
    Index n, k = 0;
    void push(T x) {
        if (k < n) {
            heap[k++] = x;
            sift_up(heap, k);
        } else if (x < heap[0]) {
            replace_top(heap, n, x);
        }
    }
    T top() const { return heap[0]; }
    template <class F> void for_each(F&& f) const {
        for (Index j = 0; j < k; ++j)
            f(heap[j]);
    }
};

// The squared Knn radius of photon i: the squared distance to its Np-th neighbour, capped at cap2
// [Jar08 5, BMP77]. N = Np + 1 counts the photon itself. The CPU and a GPU find the same bits if
// neither contracts a product and a sum and no squared coordinate difference is subnormal
// (fp_env.h).
template <class R, class Index, class Nearest>
CSK_HD inline float knn_radius2(PhotonMapView<R> const& m, uint32_t i, Index N, float cap2,
                                Nearest&& nearest) {
    Index k = 0;
    walk_nearest(
        m, m.balls[i].pos, [&] { return cap2; },
        [&](uint32_t, float x) {
            if (!(x < cap2))
                return;
            nearest.push(x);
            if (k < N)
                ++k;
            if (k == N)
                cap2 = nearest.top();
        });
    return cap2;
}

// A timed neighbour, ordered by distance, and its image, ordered by time difference then distance.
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

// During the time width search, the radius field of a photon holds its time, or -infinity if the
// photon is not timed, so one read gives the position and the time of a neighbour.
CSK_HD inline float time_as_radius(PhotonTime x) {
    return x.h < 1.0f ? x.t : -kInfinity;
}
CSK_HD inline bool timed(PhotonBall const& b) {
    return b.radius > -kInfinity;
}

// The box of a photon in the tree. During the time width search only a timed photon has one. The
// CPU and GPU builds both use it, so they search the same tree, which the ties of time_width need.
CSK_HD inline PhotonBox box_of(PhotonBall const& b) {
    return timed(b) ? PhotonBox{b.pos, b.radius, b.pos} : PhotonBox{};
}

// Calls f for each image, seen from time t, of a neighbour at time u and squared distance d2: the
// neighbour itself and its mirror images at the ends of the shutter [Sil86 2.10].
template <class F> CSK_HD inline void each_image(float t, float u, float d2, F&& f) {
    float const dt[3] = {std::abs(u - t), u + t, 2.0f - u - t};
    for (float const x : dt)
        f(TimeImage{x, d2});
}
// The same for the timed neighbours of photon i nearer than rN, and the first `ties` met at rN.
template <class R, class Index, class F>
CSK_HD inline void each_image(PhotonMapView<R> const& m, uint32_t i, float rN, Index ties, F&& f) {
    // A walk skips a box at exactly its bound, so the bound is just past rN while ties are due.
    // It is at least FLT_MIN, because DAZ on the CPU reads a subnormal as 0 (fp_env.h).
    float const reach = (max)(std::nextafter(rN, kInfinity), FLT_MIN), t = m.balls[i].radius;
    walk_nearest(
        m, m.balls[i].pos, [&] { return ties ? reach : rN; },
        [&](uint32_t j, float x) {
            if (!(x <= rN) || !timed(m.balls[j]))
                return;
            if (x == rN) {
                if (ties == 0)
                    return;
                --ties;
            }
            each_image(t, m.balls[j].radius, x, f);
        });
}

// The radius and time half width of timed photon i [CJ02 7.1]: both are set by the kept = Np + 1
// nearest in time among its N = M + 1 nearest timed photons (itself included), each counted with
// its mirror images at the ends of the shutter [Sil86 2.10]. nb holds the N nearest and `images`
// their smallest images. A tie in time keeps the nearer, and ties at the N-th distance keep the
// first met. rN is the squared cap on entry and the squared N-th distance on return. Returns false
// if fewer than kept are found, with h = 1 and r2 unchanged. Searches of the same tree find the
// same bits under the conditions of knn_radius2, if no time or time difference is subnormal.
template <class R, class Index>
inline bool time_width(PhotonMapView<R> const& m, uint32_t i, Index N, Index kept, float& rN,
                       TimeNeighbour* nb, MaxHeap<TimeImage, Index> images, float& r2, float& h) {
    Index k = 0;
    float evicted = -1.0f; // the distance of the last eviction
    walk_nearest(
        m, m.balls[i].pos, [&] { return rN; },
        [&](uint32_t j, float x) {
            if (!(x < rN) || !timed(m.balls[j]))
                return;
            TimeNeighbour const e{x, m.balls[j].radius};
            if (k == N) {
                evicted = rN;
                replace_top(nb, N, e);
            } else {
                nb[k++] = e;
                sift_up(nb, k);
            }
            if (k == N)
                rN = nb[0].d2;
        });
    h = 1.0f;
    if (k < kept)
        return false;
    auto const push = [&](TimeImage c) { images.push(c); };
    if (evicted == rN) { // a tie was evicted, so the heap may hold a later one: walk again
        Index ties = 0;
        for (Index j = 0; j < N; ++j)
            ties += nb[j].d2 == rN;
        each_image(m, i, rN, ties, push);
    } else {
        for (Index j = 0; j < k; ++j)
            each_image(m.balls[i].radius, nb[j].t, nb[j].d2, push);
    }
    r2 = 0.0f;
    images.for_each([&](TimeImage c) { r2 = (max)(r2, c.d2); });
    h = (min)(images.top().dt, 1.0f);
    return true;
}

// N = M + 1 for time_width, with Np = knn: M = max(2 Np [CJ02 7.1], cbrt n) for n timed photons.
// No source for cbrt n: with r^2 ~ M / n and h ~ Np / M, c r^2 + c' h^2 is least at M ~ Np^(2/3)
// n^(1/3) on surfaces (the factor Np^(2/3) tested worse), and h -> 0 as n grows, which consistency
// needs [CJ02 7.1]. Tested equal to 2 Np alone at equal time.
inline uint64_t time_neighbours(uint32_t knn, uint32_t n_timed) {
    return (max)(2 * uint64_t{knn},
                 static_cast<uint64_t>(std::cbrt(static_cast<double>(n_timed)))) +
           1;
}

} // namespace detail
CSK_NAMESPACE_END

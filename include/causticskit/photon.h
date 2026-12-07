// Photon deposits as the library stores them, and the lookups over them.
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <cstdint>
#include <limits>

CSK_NAMESPACE_BEGIN

inline constexpr uint32_t kNone = 0xFFFFFFFFu;

// One deposit, which is also a kd-tree node. The host's record is a separate payload
// array in the same order (Q17), so a walk touches 24 B a node.
struct PhotonNode {
    Vec3f pos;
    float radius = 0.0f;    // its kernel radius, from the radius policy
    float csk_reach = 0.0f; // reserved: the widest radius in its kd range
    uint16_t csk_axis = 0;  // reserved: its range's split axis
    uint16_t host_bits = 0;
};
static_assert(sizeof(PhotonNode) == 24, "a kd-tree node, shared with the device");

// A deposit's header as the host gives it: radius only for the Deposited policy.
struct Deposit {
    Vec3f pos;
    float radius = 0.0f;
    uint16_t host_bits = 0;
};

// A timed pass's deposit: its photon path's time and its kernel's half width there,
// fractions of the shutter; h = 1, the whole shutter, for a path that met nothing that
// moves (Cammarano & Jensen 2002).
struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

// Deposit d's weight at camera time u: a box kernel (C&J 2002 eq. 10) reflected at the
// shutter's ends (Silverman 1986 sec. 2.10), keeping its mass on the shutter. 1 where the
// camera path (u < 0) or the photon path (h = 1) does not depend on time, or the pass has
// no times; a width no build set (h = 0) is the whole shutter too.
CSK_HD inline float time_kernel(PhotonTime const* d, float u) {
    if (!d || !(u >= 0.0f) || !(d->h > 0.0f && d->h < 1.0f))
        return 1.0f;
    int const n = (std::abs(u - d->t) < d->h) + (u + d->t < d->h) + (2.0f - u - d->t < d->h);
    return static_cast<float>(n) / (2.0f * d->h);
}

enum class Kernel : uint8_t {
    Cone,    // Jensen's cone filter with k = 1 [Jen01c 2.3.2]
    Uniform, // [HJ09]
};

// w times the kernel at squared distance d2 < r^2, each integrating to 1 over the disc.
CSK_HD inline float kernel(Kernel k, float w, float d2, float r) {
    if (k == Kernel::Cone)
        return w * 3.0f * (1.0f - std::sqrt(d2) / r) / (pi<float> * r * r);
    return w / (pi<float> * r * r);
}

// A lookup's kernel radius: the photon's, clipped to the query's where it has one
// (Conty & Kulla 2020 sec. 6.1).
CSK_HD inline float kernel_radius(float own, float r) {
    return r > 0.0f ? (detail::min)(own, r) : own;
}

// Jen01c 2.3.1's disc search has no sourced thickness, so a lookup is a sphere; a host
// rejects photons across corners and thin walls in its candidate test instead, e.g. by
// face normal (Kern et al. 2023 sec. 3.6).
struct Query {
    Vec3f x;
    float u = 0.0f;     // pick's uniform
    float r = 0.0f;     // > 0 clips every photon's radius: a footprint or pixel radius
    float time = -1.0f; // camera time, a fraction of the shutter; < 0 for none
};

namespace detail {
inline constexpr float kInfinity = std::numeric_limits<float>::infinity();
}

// A built map: nodes in kd order, the host's records beside them.
template <class R> struct PhotonMapView {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed pass's, one a deposit
    uint32_t n = 0;
    // The box of the deposits' positions, not their balls (reach covers those): a lookup
    // starts at its query's distance to it. It must hold every deposit, or a lookup misses
    // those outside, so a view filled by hand takes it from cskPhotonMapGetBounds or keeps
    // this default, which rejects nothing (0.1's walk).
    Vec3f lo{-detail::kInfinity}, hi{detail::kInfinity};

    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
    // The bits the host gave deposit i (Deposit::host_bits); the node's other fields are
    // the library's (Q17).
    CSK_HD uint16_t host_bits(uint32_t i) const { return nodes[i].host_bits; }
};

// The host's candidate test, run before a photon enters any estimate (PLAN.md 3.1). A GPU
// pick's also gets the host data its lookup carries (optix_programs.h).
struct AcceptAll {
    template <class... H> CSK_HD bool operator()(uint32_t, H const&...) const { return true; }
};

namespace detail {

// Nodes in implicit kd order [Jen01c 2.2]: [lo, hi)'s node is its middle, and ranges of
// kLeaf or fewer are leaves (8: unsourced, mr-sanders).
inline constexpr uint32_t kLeaf = 8;

// x's per-axis distance to the box [lo, hi], 0 inside it (ANN 1.1.2 kd_search.cpp
// annBoxDistance; nanoflann computeInitialDistances).
CSK_HD inline Vec3f box_offset(Vec3f x, Vec3f lo, Vec3f hi) {
    return (csk::max)(Vec3f(0.0f), (csk::max)(lo - x, x - hi));
}

// Visits the nodes near x, nearer side first [Jen01c 2.3.4], skipping a range whose
// distance from x is not below reach2(its middle), which bounds reach2 of the range's
// nodes [Jar08 Alg. 1] and never grows during a walk; `off` is x's per-axis distance to
// the range (Arya & Mount 1993), from the root's off0. A node and its further side are
// pushed only if its plane is within its range's reach (nanoflann searchLevel), and the
// nearer side is walked next without a push (pbrt-v4 aggregates.cpp:558-567). No tree is
// deeper than 32, so two a level fit.
template <class Reach2, class Visit>
CSK_HD inline void walk(PhotonNode const* nodes, uint32_t n, Vec3f x, Reach2&& reach2,
                        Visit&& visit, Vec3f off0 = Vec3f(0.0f)) {
    static_assert(kLeaf >= 2, "a node's sides are never empty");
    struct Range {
        uint32_t lo, hi;
        Vec3f off;
    };
    Range todo[2 * 32 + 2];
    int top = 0;
    if (n)
        todo[top++] = {0u, n, off0};
    while (top > 0) {
        for (Range r = todo[--top];;) {
            uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
            auto const reach = reach2(mid);
            if (!(length_squared(r.off) < reach))
                break;
            if (r.hi - r.lo <= kLeaf) {
                for (uint32_t i = r.lo; i < r.hi; ++i)
                    visit(i, length_squared(nodes[i].pos - x));
                break;
            }
            PhotonNode const& p = nodes[mid];
            Vec3f plane = r.off;
            plane[p.csk_axis] = x[p.csk_axis] - p.pos[p.csk_axis];
            bool const below = plane[p.csk_axis] < 0.0f;
            if (length_squared(plane) < reach) {
                todo[top++] = below ? Range{mid + 1, r.hi, plane} : Range{r.lo, mid, plane};
                todo[top++] = {mid, mid + 1, plane};
            }
            r = below ? Range{r.lo, mid, r.off} : Range{mid + 1, r.hi, r.off};
        }
    }
}

} // namespace detail

// One photon chosen in proportion to kernel x weight(i) x time kernel, among those within
// gather's open ball, and the scale that turns its flux into the gather's estimate: flux *
// scale (Conty & Kulla 2020 sec. 6.1; weight per mr-sanders 2bdc5f3, e.g. the luminance a
// camera path sees).
struct Picked {
    uint32_t index = kNone;
    float scale = 0.0f;
    CSK_HD explicit operator bool() const { return index != kNone; }
};

template <class R, class W, class A = AcceptAll>
CSK_HD inline Picked pick(PhotonMapView<R> const& m, Query const& q, Kernel k, W&& weight,
                          A&& accept = {}) {
    detail::StreamPick sp{0.0f, q.u};
    uint32_t chosen = kNone;
    float chosen_w = 0.0f;
    detail::walk(
        m.nodes, m.n, q.x,
        [&](uint32_t i) {
            float const r = kernel_radius(m.nodes[i].csk_reach, q.r);
            return r * r;
        },
        [&](uint32_t i, float d2) {
            float const r = kernel_radius(m.nodes[i].radius, q.r);
            if (!(d2 < r * r) || !accept(i))
                return;
            float const hw = weight(i);
            float const w =
                kernel(k, hw, d2, r) * time_kernel(m.times ? m.times + i : nullptr, q.time);
            if (sp.add(w)) {
                chosen = i;
                chosen_w = hw;
            }
        },
        detail::box_offset(q.x, m.lo, m.hi));
    return chosen == kNone ? Picked{} : Picked{chosen, sp.sum / chosen_w};
}

// Every photon within its kernel radius of q.x: visit(i, kernel x time kernel), the
// estimate being the sum of flux times that [Jen01c 2.3.1]. The ball is open, d^2 < r^2,
// where pbrt-v3 and v4 take d^2 <= r^2: a photon exactly at r has probability 0. A point
// query (q.r = 0) over a Deposited map finds every deposit whose own ball holds q.x: with
// SPPM's visible points deposited at their pixels' radii, the pixels a photon at q.x
// credits, the classic style's lookup [HJ09; pbrt-v3 16.2]. There a deposited radius of 0
// holds nothing and one of +inf weighs 0, so neither is visited.
template <class R, class V, class A = AcceptAll>
CSK_HD inline void gather(PhotonMapView<R> const& m, Query const& q, Kernel k, V&& visit,
                          A&& accept = {}) {
    detail::walk(
        m.nodes, m.n, q.x,
        [&](uint32_t i) {
            float const r = kernel_radius(m.nodes[i].csk_reach, q.r);
            return r * r;
        },
        [&](uint32_t i, float d2) {
            float const r = kernel_radius(m.nodes[i].radius, q.r);
            if (!(d2 < r * r) || !accept(i))
                return;
            float const w =
                kernel(k, 1.0f, d2, r) * time_kernel(m.times ? m.times + i : nullptr, q.time);
            if (w > 0.0f)
                visit(i, w);
        },
        detail::box_offset(q.x, m.lo, m.hi));
}

// The k accepted photons nearest x within r_max, by max-heap, the search shrinking to the
// root's distance once the heap is full [Jen01c 2.3.4's prose], each
// visited once with its squared distance; returns the squared radius that holds them,
// the area pi r^2 of Jensen's estimate [Jen01c 2.3.1] (r_max^2 with fewer than k, k = 0
// visiting nothing). `heap` is caller storage for k (distance, index) pairs. CPU only
// (PLAN.md 6).
struct HeapEntry {
    float d2;
    uint32_t i;
};
template <class R, class V, class A = AcceptAll>
inline float gather_knn(PhotonMapView<R> const& m, Query const& q, uint32_t k, float r_max,
                        HeapEntry* heap, V&& visit, A&& accept = {}) {
    uint32_t size = 0;
    float r2 = r_max * r_max;
    if (k == 0)
        return r2;
    auto const less = [](HeapEntry const& a, HeapEntry const& b) { return a.d2 < b.d2; };
    detail::walk(
        m.nodes, m.n, q.x, [&](uint32_t) { return r2; },
        [&](uint32_t i, float d2) {
            if (!(d2 < r2) || !accept(i))
                return;
            if (size == k)
                std::pop_heap(heap, heap + size--, less);
            heap[size++] = {d2, i};
            std::push_heap(heap, heap + size, less);
            if (size == k)
                r2 = heap[0].d2;
        },
        detail::box_offset(q.x, m.lo, m.hi));
    for (uint32_t j = 0; j < size; ++j)
        visit(heap[j].i, heap[j].d2);
    return r2;
}

CSK_NAMESPACE_END

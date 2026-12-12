// Photon deposits as the library stores them, and the lookups over them.
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

CSK_NAMESPACE_BEGIN

inline constexpr uint32_t kNone = 0xFFFFFFFFu;

// One deposit, which is also a kd-tree node. The host's record is a separate payload
// array in the same order, so a walk touches 24 B a node.
struct PhotonNode {
    Vec3f pos;
    float radius = 0.0f;    // its kernel radius, from the radius policy
    float csk_reach = 0.0f; // reserved: the widest radius in its kd range
    uint16_t csk_axis = 0;  // reserved: its range's split axis
    uint16_t host_bits = 0;
};
static_assert(sizeof(PhotonNode) == 24, "a kd-tree node, shared with the device");

// A deposit's header as the host gives it. radius: the Deposited policy's, and the
// deposit's clip where its store serves as queries (GpuQueries); else 0.
struct Deposit {
    Vec3f pos;
    float radius = 0.0f;
    uint16_t host_bits = 0;
};

// A timed deposit's photon path's time and its kernel's half width there,
// fractions of the shutter; h = 1, the whole shutter, for a path that met nothing that
// moves (Cammarano & Jensen 2002).
struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

// Deposit d's weight at camera time u: a box kernel (C&J 2002 eq. 10) reflected at the
// shutter's ends (Silverman 1986 sec. 2.10), keeping its mass on the shutter. 1 where the
// camera path (u < 0) or the photon path (h = 1) does not depend on time, or the map has
// no times; a width no build set (h = 0) is the whole shutter too.
CSK_HD inline float time_kernel(PhotonTime const* d, float u) {
    if (!d || !(u >= 0.0f) || !(d->h > 0.0f && d->h < 1.0f))
        return 1.0f;
    int const n = (std::abs(u - d->t) < d->h) + (u + d->t < d->h) + (2.0f - u - d->t < d->h);
    return static_cast<float>(n) / (2.0f * d->h);
}

enum class Kernel : uint8_t {
    Cone,     // Jensen's cone filter with k = 1 [Jen01c 2.3.2]
    Uniform,  // [HJ09]
    Biweight, // Silverman's 2D biweight, the beam radiance estimate's [Jar08 eq. 22]
};

// w times the kernel at squared distance d2 < r^2, each integrating to 1 over the disc.
CSK_HD inline float kernel(Kernel k, float w, float d2, float r) {
    if (k == Kernel::Cone)
        return w * 3.0f * (1.0f - std::sqrt(d2) / r) / (pi<float> * r * r);
    if (k == Kernel::Biweight) {
        float const s = 1.0f - d2 / (r * r);
        return w * 3.0f * s * s / (pi<float> * r * r);
    }
    return w / (pi<float> * r * r);
}

// A lookup's kernel radius: the photon's, clipped to the query's where it has one
// (Conty & Kulla 2020 sec. 6.1).
CSK_HD inline float kernel_radius(float own, float r) {
    return r > 0.0f ? (detail::min)(own, r) : own;
}

// A lookup is a sphere [Jen01c 2.3.1], as in pbrt-v4's SPPM (cpu/integrators.cpp:3136 at 20e41fd)
// and Mitsuba 0.6's photon map (photonmap.cpp:89-90); a host rejects photons across corners and
// thin walls in its candidate test, e.g. by face normal (Kern et al. 2023 sec. 3.6).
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
    PhotonTime const* times = nullptr; // a timed map's, one a deposit
    uint32_t n = 0;
    // The box of the deposits' positions, not their balls (reach covers those): a lookup
    // starts at its query's distance to it. It must hold every deposit, or a lookup misses
    // those outside, so a view filled by hand takes it from CSKPhotonMapData or keeps
    // this default, which rejects nothing (0.1's walk) but makes gather_ray along an
    // unbounded segment prune far less (conventions.md, Volume points).
    Vec3f lo{-detail::kInfinity}, hi{detail::kInfinity};
    // A PerQuery map's (CSKPhotonMapData::policy): its photons have no radius of their own, so a
    // gather or pick whose Query::r is not finite and > 0 returns at once with nothing found. A
    // view filled by hand takes it from CSKPhotonMapData, or such a lookup tests every photon
    // first.
    bool per_query = false;

    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
    // The bits the host gave deposit i (Deposit::host_bits); the node's other fields are
    // the library's.
    CSK_HD uint16_t host_bits(uint32_t i) const { return nodes[i].host_bits; }
};

namespace detail {
// Whether a lookup of m at clip radius r finds nothing (PhotonMapView::per_query): once a query.
template <class R> CSK_HD inline bool finds_nothing(PhotonMapView<R> const& m, float r) {
    return m.per_query && !(r > 0.0f && r < kInfinity);
}
} // namespace detail

// The host's candidate test, run before a photon enters any estimate. A GPU
// pick's also gets the host data its lookup carries (optix_programs.h).
struct AcceptAll {
    template <class... H> CSK_HD bool operator()(uint32_t, H const&...) const { return true; }
};

// pick without visibility credits.
struct SeeNone {
    template <class... H> CSK_HD void operator()(uint32_t, float, H const&...) const {}
};

namespace detail {

// Nodes in implicit kd order [Jen01c 2.2]: [lo, hi)'s node is its middle, and ranges of
// kLeaf or fewer are leaves: nanoflann 1.4.2's default leaf_max_size (8 tied it on S0's passes,
// CPU and GPU).
inline constexpr uint32_t kLeaf = 10;

// [lo, hi), the range numbered `code` at `depth` of that tree over n nodes, its first split in
// the code's top bit; false where a leaf ends the path sooner.
CSK_HD inline bool level_range(uint32_t n, uint32_t depth, uint32_t code, uint32_t& lo,
                               uint32_t& hi) {
    lo = 0;
    hi = n;
    for (uint32_t d = depth; d-- > 0;) {
        if (hi - lo <= kLeaf)
            return false;
        uint32_t const mid = lo + (hi - lo) / 2;
        if (code >> d & 1u)
            lo = mid + 1;
        else
            hi = mid;
    }
    return true;
}
// gather's Scan (walk; 16, no source). Against a scan of 8, pbrt-v4's SPPM renders took
// 0.988-1.004 of the time in twelve configurations from 128^2 to 512^2, none measurably more
// (0.988-1.000 at 512^2), and the kd walk's queries on an RTX 3090 took 0.83-0.84.
inline constexpr uint32_t kGatherScan = 16;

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
// deeper than 32, so two a level fit. A range of Scan nodes or fewer is tested node by node
// in place of being descended (unsourced): its middle bounds it whether the build split it
// or not, so every Scan from kLeaf up finds the same nodes within reach, in another order.
template <uint32_t Scan = kLeaf, class Reach2, class Visit>
CSK_HD inline void walk(PhotonNode const* nodes, uint32_t n, Vec3f x, Reach2&& reach2,
                        Visit&& visit, Vec3f off0 = Vec3f(0.0f)) {
    static_assert(kLeaf >= 2, "a node's sides are never empty");
    static_assert(Scan >= kLeaf, "the build leaves a smaller range unsplit");
    struct Range {
        uint32_t lo, hi;
        Vec3f off;
    };
    // Not Ranges, whose Vec3f members default to 0: a walk would zero all 66.
    struct Slot {
        uint32_t lo, hi;
        float off[3];
    };
    Slot todo[2 * 32 + 2];
    int top = 0;
    auto const push = [&](uint32_t lo, uint32_t hi, Vec3f o) {
        todo[top++] = {lo, hi, {o.x, o.y, o.z}};
    };
    if (n)
        push(0u, n, off0);
    while (top > 0) {
        Slot const& s = todo[--top];
        for (Range r{s.lo, s.hi, {s.off[0], s.off[1], s.off[2]}};;) {
            uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
            auto const reach = reach2(mid);
            if (!(length_squared(r.off) < reach))
                break;
            if (r.hi - r.lo <= Scan) {
                for (uint32_t i = r.lo; i < r.hi; ++i)
                    visit(i, length_squared(nodes[i].pos - x));
                break;
            }
            PhotonNode const& p = nodes[mid];
            Vec3f plane = r.off;
            plane[p.csk_axis] = x[p.csk_axis] - p.pos[p.csk_axis];
            bool const below = plane[p.csk_axis] < 0.0f;
            if (length_squared(plane) < reach) {
                if (below)
                    push(mid + 1, r.hi, plane);
                else
                    push(r.lo, mid, plane);
                push(mid, mid + 1, plane);
            }
            r = below ? Range{r.lo, mid, r.off} : Range{mid + 1, r.hi, r.off};
        }
    }
}

} // namespace detail

// One photon i chosen with pmf p_i in proportion to kernel x weight(i) x time kernel, among those
// gather would visit, the product finite, and scale = S / weight(i), S the products' sum: flux_i
// x scale = flux_i x kernel x time kernel / p_i is an unbiased one-sample estimate of the
// gather's sum for any weight > 0 where flux is (derived), of which CK20 6.1's energy / r^2 is the
// uniform kernel's case. weight e.g. the luminance a camera path sees. No photon where the scale
// would not be finite. Kernel::Cone's pick was less efficient than Uniform's in two hosts (0.92x
// over six scenes, 0.95x over nine).
// With `seen`, the walk also reaches each photon's own radius, unclipped, and calls seen(i, kernel
// x weight x time kernel there) for each photon within it that accept takes, for the visibility
// a guide learns from (CK20 6.1: "we only use the large radius for accumulating the visibility
// signal and clip the rendering radius to the pixel footprint"). A per-query map's photons have
// no radius of their own, so there seen is never called.
struct Picked {
    uint32_t index = kNone;
    float scale = 0.0f;
    CSK_HD explicit operator bool() const { return index != kNone; }
};

template <class R, class W, class A = AcceptAll, class S = SeeNone>
CSK_HD inline Picked pick(PhotonMapView<R> const& m, Query const& q, Kernel k, W&& weight,
                          A&& accept = {}, S&& seen = {}) {
    if (detail::finds_nothing(m, q.r))
        return {};
    bool const sees = !std::is_same_v<std::decay_t<S>, SeeNone> && !m.per_query;
    detail::StreamPick sp{0.0f, q.u};
    uint32_t chosen = kNone;
    float chosen_w = 0.0f;
    detail::walk(
        m.nodes, m.n, q.x,
        [&](uint32_t i) {
            float const r = sees ? m.nodes[i].csk_reach : kernel_radius(m.nodes[i].csk_reach, q.r);
            return r * r;
        },
        [&](uint32_t i, float d2) {
            float const own = m.nodes[i].radius, r = kernel_radius(own, q.r);
            bool const in = d2 < r * r;
            if (!(sees ? d2 < own * own : in) || !accept(i))
                return;
            float const hw = weight(i);
            float const t = time_kernel(m.times ? m.times + i : nullptr, q.time);
            if (sees)
                seen(i, kernel(k, hw, d2, own) * t);
            if (!in)
                return;
            float const w = kernel(k, hw, d2, r) * t;
            if (detail::is_finite(w) && sp.add(w)) {
                chosen = i;
                chosen_w = hw;
            }
        },
        detail::box_offset(q.x, m.lo, m.hi));
    if (chosen == kNone)
        return {};
    float const scale = sp.sum / chosen_w;
    return detail::is_finite(scale) ? Picked{chosen, scale} : Picked{};
}

// Every photon within its kernel radius of q.x: visit(i, kernel x time kernel), the
// estimate being the sum of flux times that [Jen01c 2.3.1]. The ball is open, d^2 < r^2,
// where pbrt-v3 and v4 take d^2 <= r^2: a photon exactly at r has probability 0. A point
// query (q.r = 0) over a Deposited map finds every deposit whose own ball holds q.x: with
// SPPM's visible points deposited at their pixels' radii, the pixels a photon at q.x
// credits, the classic style's lookup [HJ09; pbrt-v3 16.2]. There a deposited radius of 0
// holds nothing and one of +inf weighs 0, so neither is visited. Nor is a photon whose weight
// is not finite, e.g. from a radius below about 5e-20 without FTZ or a time width near 0:
// non-finite values become 0.
template <class R, class V, class A = AcceptAll>
CSK_HD inline void gather(PhotonMapView<R> const& m, Query const& q, Kernel k, V&& visit,
                          A&& accept = {}) {
    if (detail::finds_nothing(m, q.r))
        return;
    detail::walk<detail::kGatherScan>(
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
            if (w > 0.0f && detail::is_finite(w))
                visit(i, w);
        },
        detail::box_offset(q.x, m.lo, m.hi));
}

// The k accepted photons nearest x within r_max, by max-heap, the search shrinking to the
// root's distance once the heap is full [Jen01c 2.3.4's prose], each
// visited once with its squared distance; returns the squared radius that holds them,
// the area pi r^2 of Jensen's estimate [Jen01c 2.3.1] (r_max^2 with fewer than k, k = 0
// visiting nothing). `heap` is caller storage for k (distance, index) pairs. CPU only.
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

// A camera ray's segment o + t d, t0 <= t < t1, for the beam radiance estimate [Jar08
// eq. 21]: d unit length, t0 >= 0 as beam::Query::t_near. r(t) = r0 + dr t, dr >= 0, clips
// each photon's radius as Query::r does, a cone for dr > 0 [Sik25 4.1], which then needs
// r0 > 0; r0 = dr = 0, or r0 = inf, leaves the photons' own.
struct RayQuery {
    Vec3f o, d;
    float t0 = 0.0f, t1 = detail::kInfinity;
    float r0 = 0.0f, dr = 0.0f;
    float time = -1.0f; // as Query::time

    CSK_HD float r(float t) const { return dr > 0.0f ? r0 + dr * t : r0; } // no 0 * inf
};

namespace detail {

// Whether o + t d, t0 <= t <= t1, meets the box [lo, hi]: the slab test [Kay & Kajiya 1986]
// on inv = 1 / d, whose sign keeps a -0's [Williams et al. 2005]. A NaN, 0 * inf for an o on
// the plane of a slab d parallels, loses each ternary [Ize 2013 Listing 1], and t1 grows by
// Ize's MaxMult (sec. 4.2), so rounding never misses a box the exact segment meets.
CSK_HD inline bool slab(Vec3f o, Vec3f inv, Vec3f lo, Vec3f hi, float t0, float t1) {
    for (int a = 0; a < 3; ++a) {
        float const tl = (lo[a] - o[a]) * inv[a], th = (hi[a] - o[a]) * inv[a];
        bool const back = inv[a] < 0.0f;
        float const t_in = back ? th : tl, t_out = back ? tl : th;
        t0 = t_in > t0 ? t_in : t0;
        t1 = t_out < t1 ? t_out : t1;
    }
    t1 *= 1.00000024f;
    return t0 <= t1;
}

// walk's ray twin: visits every node of the ranges whose region box (the root box, cut at
// each node's plane) grown by e = reach(mid, t) the segment crosses, t bounding the box's
// projections on d, so that a cone's radius there bounds its photons'. Only right sides
// are pushed: one a level.
template <class Reach, class Visit>
CSK_HD inline void walk_ray(PhotonNode const* nodes, uint32_t n, Vec3f lo, Vec3f hi,
                            RayQuery const& q, Reach&& reach, Visit&& visit) {
    struct Range {
        uint32_t lo, hi;
        Vec3f blo, bhi;
    };
    Vec3f const inv{1.0f / q.d.x, 1.0f / q.d.y, 1.0f / q.d.z};
    Range todo[32];
    int top = 0;
    if (n)
        todo[top++] = {0u, n, lo, hi};
    while (top > 0) {
        for (Range r = todo[--top];;) {
            uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
            // No photon in the box projects past its farthest corner along d, in float too
            // (rounding is monotone); a NaN, 0 * inf, is the segment's end.
            Vec3f const c{inv.x < 0.0f ? r.blo.x : r.bhi.x, inv.y < 0.0f ? r.blo.y : r.bhi.y,
                          inv.z < 0.0f ? r.blo.z : r.bhi.z};
            float t = dot(c - q.o, q.d);
            t = t < q.t1 ? t : q.t1;
            if (!(t >= q.t0))
                break;
            // gather_ray's float test can accept a photon whose o + t_i d is r_i + gamma_5 (r_i
            // + t_i) from it on an axis (our bound, by Higham 2002 Lemma 3.1); 2^-21 covers that
            // after e's own rounding. MaxMult and the step below leave more slack in practice,
            // so no test isolates it. Each grown bound x then steps out by |x| 2^-23, at least
            // the float spacing at x [Higham 2002 2.1], so its own rounding cuts nothing (a 0
            // or subnormal x is exact, without FTZ).
            float e = reach(mid, t);
            e += (e + t) * 0x1p-21f;
            Vec3f glo, ghi;
            for (int a = 0; a < 3; ++a) {
                float const l = r.blo[a] - e, h = r.bhi[a] + e;
                glo[a] = l - std::abs(l) * 0x1p-23f;
                ghi[a] = h + std::abs(h) * 0x1p-23f;
            }
            if (!slab(q.o, inv, glo, ghi, q.t0, q.t1))
                break;
            if (r.hi - r.lo <= kLeaf) {
                for (uint32_t i = r.lo; i < r.hi; ++i)
                    visit(i);
                break;
            }
            int const a = nodes[mid].csk_axis;
            float const s = nodes[mid].pos[a];
            visit(mid);
            todo[top] = r;
            todo[top].lo = mid + 1;
            todo[top++].blo[a] = s;
            r.hi = mid;
            r.bhi[a] = s;
        }
    }
}

} // namespace detail

// Every photon whose kernel disc, facing the ray, the segment crosses [Jar08 3.5]: its
// projection t_i = (x_i - o).d in [t0, t1), Jar08 eq. 18's cylinder, so segments tiling a
// ray count it once, and its distance to the ray below r_i = kernel_radius(radius_i,
// q.r(t_i)). visit(i, t_i, w), w the 2D kernel there [Jar08 eqs. 21-22] times the time
// kernel, finite and > 0 as gather's; accept(i) runs first, as in gather. The estimate is the
// sum of w times the host's functor, e.g. HgMedium's.
template <class R, class V, class A = AcceptAll>
CSK_HD inline void gather_ray(PhotonMapView<R> const& m, RayQuery const& q, Kernel k, V&& visit,
                              A&& accept = {}) {
    detail::walk_ray(
        m.nodes, m.n, m.lo, m.hi, q,
        [&](uint32_t i, float t) { return kernel_radius(m.nodes[i].csk_reach, q.r(t)); },
        [&](uint32_t i) {
            Vec3f const v = m.nodes[i].pos - q.o;
            float const t = dot(v, q.d);
            if (!(t >= q.t0 && t < q.t1))
                return;
            float const d2 = length_squared(v - q.d * t); // |v|^2 - t^2 would cancel
            float const r = kernel_radius(m.nodes[i].radius, q.r(t));
            if (!(d2 < r * r) || !accept(i))
                return;
            float const w =
                kernel(k, 1.0f, d2, r) * time_kernel(m.times ? m.times + i : nullptr, q.time);
            if (w > 0.0f && detail::is_finite(w))
                visit(i, t, w);
        });
}

CSK_NAMESPACE_END

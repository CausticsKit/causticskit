// Photon deposits as the library stores them, and the lookups over them.
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

CSK_NAMESPACE_BEGIN

inline constexpr uint32_t kNone = 0xFFFFFFFFu;

// A deposit as a store keeps it, and as a GPU map with an OptiX structure keeps it. The
// record is stored separately.
struct PhotonHeader {
    Vec3f pos;
    float radius = 0.0f; // Deposit::radius in a store; the kernel radius in a map
    uint16_t csk_reserved[3] = {};
    uint16_t host_bits = 0;
};
static_assert(sizeof(PhotonHeader) == 24, "shared with the device, whose boxes overwrite it");

namespace detail {
inline constexpr float kInfinity = std::numeric_limits<float>::infinity();
}

// A photon of a map: the position and the kernel radius, which is +inf in a PerQuery map. It
// is 16 bytes, so a GPU loads it at once. The records are a separate array in the same order.
struct alignas(16) PhotonBall {
    Vec3f pos;
    float radius = 0.0f;
};
static_assert(sizeof(PhotonBall) == 16, "shared with the device");

// A subtree of a map's tree: the box of its photons' positions and their largest radius (the
// scalar form of [Jar08 Algorithm 1]).
struct alignas(16) PhotonBox {
    Vec3f lo{detail::kInfinity};
    float radius = 0.0f;
    Vec3f hi{-detail::kInfinity};
    uint32_t csk_word = 0; // used by the library (detail::kCountBits)
};
struct PhotonNode {
    PhotonBox side[2];
};
static_assert(sizeof(PhotonNode) == 64, "shared with the device");

// A deposit as the host gives it. radius is the kernel radius under the Deposited policy, or
// the clip radius when the store is used as queries (GpuQueries). Otherwise it is 0.
struct Deposit {
    Vec3f pos;
    float radius = 0.0f;
    uint16_t host_bits = 0;
};

// The time of a timed deposit's photon path and the half width of its time kernel, both as
// fractions of the shutter [CJ02]. h = 1 is the whole shutter, for a path that met nothing
// that moves.
struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

// The time weight of deposit d at camera time u: a box kernel [CJ02 eq. 10], reflected at the
// ends of the shutter so that its mass stays on the shutter [Sil86 2.10]. Returns 1 for an
// untimed map (d null), a camera path without a time (u < 0) or an h outside (0, 1).
CSK_HD CSK_FORCEINLINE float time_kernel(PhotonTime const* d, float u) {
    if (!d || !(u >= 0.0f) || !(d->h > 0.0f && d->h < 1.0f))
        return 1.0f;
    int const n = (std::abs(u - d->t) < d->h) + (u + d->t < d->h) + (2.0f - u - d->t < d->h);
    return detail::quotient(static_cast<float>(n), 2.0f * d->h);
}

enum class Kernel : uint8_t {
    Cone,     // Jensen's cone filter with k = 1 [Jen01c 2.3.2]
    Uniform,  // [HJ09]
    Biweight, // Silverman's 2D biweight, as in the beam radiance estimate [Jar08 eq. 22]
};

// w times the kernel at squared distance d2 < r^2. Each kernel integrates to 1 over the disc.
CSK_HD CSK_FORCEINLINE float kernel(Kernel k, float w, float d2, float r) {
    if (k == Kernel::Cone)
        return detail::quotient(w * 3.0f * (1.0f - detail::quotient(std::sqrt(d2), r)),
                                pi<float> * r * r);
    if (k == Kernel::Biweight) {
        float const s = 1.0f - detail::quotient(d2, r * r);
        return detail::quotient(w * 3.0f * s * s, pi<float> * r * r);
    }
    return detail::quotient(w, pi<float> * r * r);
}

// The kernel radius of a lookup: the photon's own radius, clipped to the query's r if r > 0
// [CK20 6.1].
CSK_HD CSK_FORCEINLINE float kernel_radius(float own, float r) {
    return (detail::min)(own, r > 0.0f ? r : detail::kInfinity);
}

// A lookup at a point: the photons within their kernel radius of x [Jen01c 2.3.1]. A host
// rejects photons across corners and thin walls in `accept` [Kern23 3.6].
struct Query {
    Vec3f x;
    float u = 0.0f;     // the uniform sample of a pick, in [0, 1)
    float r = 0.0f;     // > 0 clips every photon's radius, e.g. to a pixel footprint
    float time = -1.0f; // camera time as a fraction of the shutter; < 0 for none
};

// A built map: the photons in tree order, with the host's records in the same order.
template <class R> struct PhotonMapView {
    PhotonBall const* balls = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // one per photon in a timed map, otherwise null
    uint16_t const* bits = nullptr;    // Deposit::host_bits
    PhotonNode const* nodes = nullptr;
    PhotonBox root;
    uint32_t n = 0;
    bool per_query = false; // a PerQuery map: a lookup needs a finite Query::r > 0

    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
    CSK_HD uint16_t host_bits(uint32_t i) const { return bits[i]; }
};

namespace detail {
// True if a lookup of m at clip radius r finds nothing: a PerQuery map needs a finite r > 0.
template <class R> CSK_HD inline bool finds_nothing(PhotonMapView<R> const& m, float r) {
    return m.per_query && !(r > 0.0f && r < kInfinity);
}
} // namespace detail

// The default candidate test: accepts every photon. A host's own test runs before a photon
// enters an estimate. In a GPU pick it also gets the lookup's host data (optix_programs.h).
struct AcceptAll {
    template <class... H> CSK_HD bool operator()(uint32_t, H const&...) const { return true; }
};

// The default `seen` of pick: no visibility credits.
struct SeeNone {
    template <class... H> CSK_HD void operator()(uint32_t, float, H const&...) const {}
};

namespace detail {

// PhotonBox::csk_word. A leaf keeps its item count in the low kCountBits bits and its first
// item's index above them. An inner node keeps 0 there and its node index above. So a tree
// holds at most 2^27 items: photons, or the pieces of a GPU beam map.
inline constexpr uint32_t kCountBits = 5, kCountMask = (1u << kCountBits) - 1;
inline constexpr uint32_t kMaxItems = 1u << (32 - kCountBits);
// The most levels of a map's tree (src/tree.h): one per bit of a photon's two Morton codes,
// then one per bit of its index where the codes are equal.
inline constexpr uint32_t kMaxDepth = 63 + 63 + 32 - kCountBits;

// The per-axis distance from x to the box [lo, hi], 0 inside it (ANN annBoxDistance; nanoflann
// computeInitialDistances).
CSK_HD CSK_FORCEINLINE Vec3f box_offset(Vec3f x, Vec3f lo, Vec3f hi) {
    return (csk::max)(Vec3f(0.0f), (csk::max)(lo - x, x - hi));
}

// A photon's test result: squared distance to the point or ray, kernel radius, t on the ray.
struct Hit {
    float d2, r, t;
};

// Descends into each box for which enter(box) is true and calls visit(i, hit) for each leaf
// item for which test(i, hit) is true, in tree order.
template <class Enter, class Test, class Visit>
CSK_HD CSK_FORCEINLINE void walk(PhotonNode const* nodes, PhotonBox const& root, Enter&& enter,
                                 Test&& test, Visit&& visit) {
    uint32_t todo[kMaxDepth];
    int top = 0;
    if (enter(root))
        todo[top++] = root.csk_word;
    while (top > 0) {
        uint32_t word = todo[--top];
        while (!(word & kCountMask)) {
            // Constant indices keep the node in registers on a GPU. The push is branchless,
            // which a CPU would otherwise mispredict.
            PhotonNode const n = nodes[word >> kCountBits];
            bool const a = enter(n.side[0]), b = enter(n.side[1]);
            todo[top] = n.side[1].csk_word;
            top += a & b;
            word = a ? n.side[0].csk_word : b ? n.side[1].csk_word : 0;
            if (!(a | b))
                break;
        }
        uint32_t const first = word >> kCountBits, count = word & kCountMask;
#if defined(__CUDA_ARCH__)
        for (uint32_t i = first; i < first + count; ++i)
            if (Hit h; test(i, h))
                visit(i, h);
#else
        // A loop that compilers vectorise, then the hits are listed without a branch [Ros02].
        // Tested faster than the loop above.
        Hit h;
        uint32_t list[kCountMask], n = 0;
        for (uint32_t k = 0; k < count; ++k)
            list[k] = test(first + k, h);
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t const hit = list[k];
            list[n] = first + k;
            n += hit;
        }
        for (uint32_t k = 0; k < n; ++k) {
            test(list[k], h); // recomputes h; compilers drop the parts visit does not use
            visit(list[k], h);
        }
#endif
    }
}
template <class Enter, class Visit>
CSK_HD inline void walk(PhotonNode const* nodes, PhotonBox const& root, Enter&& enter,
                        Visit&& visit) {
    walk(
        nodes, root, enter, [](uint32_t, Hit&) { return true; },
        [&](uint32_t i, Hit const&) { visit(i); });
}

// Calls visit(i, squared distance to x) for the photons of m, nearer leaves first [Jen01c
// 2.3.4]. A leaf is skipped if its box is not nearer to x than bound(), a squared distance
// that a visit may lower.
template <class R, class Bound, class Visit>
CSK_HD inline void walk_nearest(PhotonMapView<R> const& m, Vec3f x, Bound&& bound, Visit&& visit) {
    struct Side {
        uint32_t word;
        float d2;
    };
    auto const at = [x](PhotonBox const& b) {
        return Side{b.csk_word, length_squared(box_offset(x, b.lo, b.hi))};
    };
    Side todo[kMaxDepth];
    int top = 0;
    todo[top++] = at(m.root);
    while (top > 0) {
        Side s = todo[--top];
        while (s.d2 < bound() && !(s.word & kCountMask)) {
            PhotonNode const n = m.nodes[s.word >> kCountBits];
            Side const a = at(n.side[0]), b = at(n.side[1]);
            bool const swap = b.d2 < a.d2;
            Side const further = swap ? a : b;
            if (further.d2 < bound())
                todo[top++] = further;
            s = swap ? b : a;
        }
        if (s.d2 < bound())
            for (uint32_t i = s.word >> kCountBits, end = i + (s.word & kCountMask); i < end; ++i)
                visit(i, length_squared(m.balls[i].pos - x));
    }
}

// |a - b|^2 on scalars: Clang does not vectorise a loop in which a Vec3f is returned.
CSK_HD CSK_FORCEINLINE float distance_squared(Vec3f const& a, Vec3f const& b) {
    float const x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return x * x + y * y + z * z;
}

// Calls visit(i, hit) for the photons of m nearer to x than reach(radius). reach must not
// decrease as the radius grows.
template <class R, class Reach, class Visit>
CSK_HD CSK_FORCEINLINE void walk_near(PhotonMapView<R> const& m, Vec3f x, Reach&& reach,
                                      Visit&& visit) {
    PhotonBall const* const balls = m.balls;
    walk(
        m.nodes, m.root,
        [&](PhotonBox const& b) {
            float const r = reach(b.radius);
            return length_squared(box_offset(x, b.lo, b.hi)) < r * r;
        },
        [&](uint32_t i, Hit& h) {
            PhotonBall const p = balls[i];
            h.d2 = distance_squared(p.pos, x);
            h.r = reach(p.radius);
            return h.d2 < h.r * h.r;
        },
        visit);
}

// Sets w to kernel x time kernel. True if w is finite and > 0; other photons are not visited.
CSK_HD CSK_FORCEINLINE bool weigh(Kernel k, Hit const& h, PhotonTime const* photon_time, float time,
                                  float& w) {
    w = kernel(k, 1.0f, h.d2, h.r) * time_kernel(photon_time, time);
    return w > 0.0f && is_finite(w);
}

} // namespace detail

// What pick returns. pick chooses one photon i among those gather would visit, in proportion
// to kernel x weight(i) x time kernel. scale is the sum of those products divided by
// weight(i), so flux_i x scale is an unbiased estimate of the gather's sum ([CK20 6.1] is the
// Uniform kernel's case). weight must be > 0 wherever the flux is, e.g. the flux's luminance.
// Nothing is picked if the scale would not be finite.
// With `seen`, the walk also reaches each photon's own unclipped radius and calls seen(i,
// kernel x weight x time kernel at that radius) for each accepted photon within it: the
// visibility a guide learns from [CK20 6.1]. seen is never called on a PerQuery map.
struct Picked {
    uint32_t index = kNone;
    float scale = 0.0f;
    CSK_HD explicit operator bool() const { return index != kNone; }
};

template <class R, class W, class A = AcceptAll, class S = SeeNone>
CSK_HD CSK_FORCEINLINE Picked pick(PhotonMapView<R> const& m, Query const& q, Kernel k, W&& weight,
                                   A&& accept = {}, S&& seen = {}) {
    if (detail::finds_nothing(m, q.r))
        return {};
    bool const sees = !std::is_same_v<std::decay_t<S>, SeeNone> && !m.per_query;
    float const clip = q.r, time = q.time; // copies, or a GPU reloads them for every photon
    detail::StreamPick sp{0.0f, q.u};
    uint32_t chosen = kNone;
    float chosen_w = 0.0f;
    detail::walk_near(
        m, q.x, [&](float own) { return sees ? own : kernel_radius(own, clip); },
        [&](uint32_t i, detail::Hit const& h) {
            if (!accept(i))
                return;
            float const hw = weight(i);
            float const t = time_kernel(m.times ? m.times + i : nullptr, time);
            if (sees) // max: a GPU quotient is NaN at an infinite radius, which becomes 0
                seen(i, (detail::max)(0.0f, kernel(k, hw, h.d2, h.r) * t));
            float const r = kernel_radius(h.r, clip);
            if (!(h.d2 < r * r)) // outside the query's radius: seen only
                return;
            float const w = kernel(k, hw, h.d2, r) * t;
            if (detail::is_finite(w) && sp.add(w)) {
                chosen = i;
                chosen_w = hw;
            }
        });
    if (chosen == kNone)
        return {};
    float const scale = sp.sum / chosen_w;
    return detail::is_finite(scale) ? Picked{chosen, scale} : Picked{};
}

// Calls visit(i, kernel x time kernel) for every accepted photon within its kernel radius of q.x
// (d^2 < r^2, where pbrt takes <=). The estimate is the sum of flux times that weight [Jen01c
// 2.3.1]. With q.r = 0 over a Deposited map, a lookup finds every deposit whose own ball holds q.x:
// the lookup of the visible-points style [HJ09]. There a deposit with a radius of 0 or +inf is not
// visited. A photon whose weight is not finite, e.g. from a tiny radius, is never visited.
template <class R, class V, class A = AcceptAll>
CSK_HD CSK_FORCEINLINE void gather(PhotonMapView<R> const& m, Query const& q, Kernel k, V&& visit,
                                   A&& accept = {}) {
    if (detail::finds_nothing(m, q.r))
        return;
    float const clip = q.r, time = q.time;
    detail::walk_near(
        m, q.x, [&](float own) { return kernel_radius(own, clip); },
        [&](uint32_t i, detail::Hit const& h) {
            if (!accept(i))
                return;
            if (float w; detail::weigh(k, h, m.times ? m.times + i : nullptr, time, w))
                visit(i, w);
        });
}

// An entry of gather_knn's heap. gather_knn calls visit(i, squared distance) once for each of
// the k accepted photons nearest to q.x within r_max, found with a max-heap [Jen01c 2.3.4]. It
// returns the squared radius that holds them, the r^2 of the estimate's area pi r^2, or r_max^2
// if it found fewer than k. `heap` is caller storage for k entries. CPU only.
struct HeapEntry {
    float d2;
    uint32_t i;
};
template <class R, class V, class A = AcceptAll>
inline float gather_knn(PhotonMapView<R> const& m, Query const& q, uint32_t k, float r_max,
                        HeapEntry* heap, V&& visit, A&& accept = {}) {
    uint32_t size = 0;
    float r2 = r_max * r_max;
    if (k == 0 || m.n == 0)
        return r2;
    auto const less = [](HeapEntry const& a, HeapEntry const& b) { return a.d2 < b.d2; };
    detail::walk_nearest(
        m, q.x, [&] { return r2; },
        [&](uint32_t i, float d2) {
            if (!(d2 < r2) || !accept(i))
                return;
            if (size == k)
                std::pop_heap(heap, heap + size--, less);
            heap[size++] = {d2, i};
            std::push_heap(heap, heap + size, less);
            if (size == k)
                r2 = heap[0].d2;
        });
    for (uint32_t j = 0; j < size; ++j)
        visit(heap[j].i, heap[j].d2);
    return r2;
}

// A segment o + t d of a camera ray, t0 <= t < t1, for the beam radiance estimate [Jar08 eq.
// 21]. d has unit length and t0 >= 0. r(t) clips each photon's radius. With dr > 0 the clip is
// the cone r0 + dr t [Sik25 4.1] (r0 = 0 for a pinhole), and nothing is found where r(t) <= 0.
// Otherwise the clip is r0, and r0 = 0 leaves each photon its own radius.
struct RayQuery {
    Vec3f o, d;
    float t0 = 0.0f, t1 = detail::kInfinity;
    float r0 = 0.0f, dr = 0.0f;
    float time = -1.0f; // same as Query::time

    // The clip radius at t, infinite for no clip. Testing dr > 0 first avoids 0 x inf = NaN.
    CSK_HD float r(float t) const {
        return dr > 0.0f ? (detail::max)(r0 + dr * t, 0.0f) : r0 > 0.0f ? r0 : detail::kInfinity;
    }
};

namespace detail {

// The scale of a slab test's far t: three roundings in each of t0 and t1 (pbrt-v4
// Bounds3::IntersectP).
inline constexpr float kSlabFar = 1.0f + 2.0f * gamma(3);

// Whether the segment o + t d, t0 <= t <= t1, meets the box [lo, hi], with inv = 1 / d. A robust
// slab test [Kay & Kajiya 1986; Williams et al. 2005; Ize13 Listing 1, 4.2]: a NaN loses every
// comparison and t1 is scaled up, so rounding never misses a box. On return, [t0, t1] is the
// clipped range.
CSK_HD inline bool slab_clip(Vec3f o, Vec3f inv, Vec3f lo, Vec3f hi, float& t0, float& t1) {
    for (int a = 0; a < 3; ++a) {
        float const tl = (lo[a] - o[a]) * inv[a], th = (hi[a] - o[a]) * inv[a];
        bool const back = inv[a] < 0.0f;
        float const t_in = back ? th : tl, t_out = back ? tl : th;
        t0 = t_in > t0 ? t_in : t0;
        t1 = t_out < t1 ? t_out : t1;
    }
    t1 *= kSlabFar;
    return t0 <= t1;
}
CSK_HD inline bool slab(Vec3f o, Vec3f inv, Vec3f lo, Vec3f hi, float t0, float t1) {
    return slab_clip(o, inv, lo, hi, t0, t1);
}

// Whether segment q crosses the ray-facing disc of photon p. Fills h: radius h.r at h.t.
CSK_HD inline bool crosses(PhotonBall const& p, RayQuery const& q, Hit& h) {
    float const x = p.pos.x - q.o.x, y = p.pos.y - q.o.y, z = p.pos.z - q.o.z;
    float const t = x * q.d.x + y * q.d.y + z * q.d.z;
    h.t = t;
    h.r = (min)(p.radius, q.r(t));
    // |p - o|^2 - t^2 would cancel.
    h.d2 = distance_squared({x, y, z}, {q.d.x * t, q.d.y * t, q.d.z * t});
    return (t >= q.t0) & (t < q.t1) & (h.d2 < h.r * h.r);
}

// MSVC warns of the division by zero (C4723) where it inlines walk_ray for a constant direction
// along an axis. It is on purpose (slab_clip).
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4723)
#endif

// As walk_near, for a ray: calls visit(i, hit) for the photons whose discs segment q crosses.
// A box is entered if q crosses it once it is grown by the smaller of its radius and q's clip.
template <class R, class Visit>
CSK_HD CSK_FORCEINLINE void walk_ray(PhotonMapView<R> const& m, RayQuery const& q, Visit&& visit) {
    Vec3f const inv{1.0f / q.d.x, 1.0f / q.d.y, 1.0f / q.d.z};
    PhotonBall const* const balls = m.balls;
    walk(
        m.nodes, m.root,
        [&](PhotonBox const& b) {
            // t at the box's farthest corner along d. No photon in the box projects past it,
            // so a cone clip is no wider at any of them. A NaN t becomes the segment's end.
            Vec3f const c{inv.x < 0.0f ? b.lo.x : b.hi.x, inv.y < 0.0f ? b.lo.y : b.hi.y,
                          inv.z < 0.0f ? b.lo.z : b.hi.z};
            float t = dot(c - q.o, q.d);
            t = t < q.t1 ? t : q.t1;
            if (!(t >= q.t0))
                return false;
            // The float test of crosses() can accept a photon that is r_i + gamma_5 (r_i + t_i)
            // from o + t_i d on an axis (derived from Higham 2002 Lemma 3.1). The 2^-21 term
            // covers that. Each grown bound x then steps out by |x| 2^-23, at least the float
            // spacing at x, so rounding the bound cuts nothing.
            float e = (min)(b.radius, q.r(t));
            e += (e + t) * 0x1p-21f;
            Vec3f lo, hi;
            for (int a = 0; a < 3; ++a) {
                float const l = b.lo[a] - e, h = b.hi[a] + e;
                lo[a] = l - std::abs(l) * 0x1p-23f;
                hi[a] = h + std::abs(h) * 0x1p-23f;
            }
            return slab(q.o, inv, lo, hi, q.t0, q.t1);
        },
        [&](uint32_t i, Hit& h) { return crosses(balls[i], q, h); }, visit);
}

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace detail

// What ray_visit returns for photon i along q, by gather_ray's own test: t is the projection
// on the ray, r the kernel radius there and w the weight gather_ray's visit would get, or 0 if
// gather_ray would not visit i. A host weighs each pair of a ray find with ray_visit. Compiled
// without FMA, the test matches the find bit for bit, so a photon at a segment's end counts
// once.
struct RayVisit {
    float t = 0.0f, r = 0.0f, w = 0.0f;
};
namespace detail {
// ray_visit for photon i, given its ball and its time (null if untimed).
template <class A>
CSK_HD inline RayVisit ray_visit(PhotonBall const& p, PhotonTime const* time, uint32_t i,
                                 RayQuery const& q, Kernel k, A&& accept) {
    Hit h;
    float w;
    bool const visited = crosses(p, q, h) && accept(i) && weigh(k, h, time, q.time, w);
    return {h.t, h.r, visited ? w : 0.0f};
}
} // namespace detail

template <class R, class A = AcceptAll>
CSK_HD inline RayVisit ray_visit(PhotonMapView<R> const& m, uint32_t i, RayQuery const& q, Kernel k,
                                 A&& accept = {}) {
    return detail::ray_visit(m.balls[i], m.times ? m.times + i : nullptr, i, q, k, accept);
}

namespace detail {
// True if segment q finds nothing: the map is empty, or it is PerQuery and q has no finite
// clip (r0 is +inf or NaN, or neither r0 nor dr is > 0).
template <class R>
CSK_HD inline bool ray_finds_nothing(PhotonMapView<R> const& m, RayQuery const& q) {
    return !m.n || (m.per_query && (!(q.r0 < kInfinity) || !(q.r0 > 0.0f || q.dr > 0.0f)));
}
} // namespace detail

// Calls visit(i, t_i, w) for every accepted photon whose kernel disc, facing the ray, the
// segment crosses [Jar08 3.5]. The projection t_i = (x_i - o).d lies in [t0, t1), so segments
// that tile a ray count a photon once. The distance to the ray is below r_i = min(radius_i,
// q.r(t_i)). w is the 2D kernel [Jar08 eqs. 21-22] times the time kernel, finite and > 0. The
// estimate is the sum of w times the host's functor, e.g. HgMedium. In a PerQuery map nothing
// is found unless q has a clip: r0 below +inf, and r0 > 0 or dr > 0.
template <class R, class V, class A = AcceptAll>
CSK_HD CSK_FORCEINLINE void gather_ray(PhotonMapView<R> const& m, RayQuery q, Kernel k, V&& visit,
                                       A&& accept = {}) {
    if (detail::ray_finds_nothing(m, q))
        return;
    detail::walk_ray(m, q, [&](uint32_t i, detail::Hit const& h) {
        if (!accept(i))
            return;
        if (float w; detail::weigh(k, h, m.times ? m.times + i : nullptr, q.time, w))
            visit(i, h.t, w);
    });
}

CSK_NAMESPACE_END

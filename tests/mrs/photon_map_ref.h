// mr-sanders' surface photon map at 230e2ac, the reference the parity tests compare
// against: src/sanders/render/caustics/photon_map.cpp (build_range, reach_range,
// PhotonMap::build) and photon_tree.h (SurfacePhoton, walk_photons, photon_query and what
// it calls), verbatim but for:
// - the math substrate is the library's copy of mr-sanders' (math.h, photon.h);
// - tbb runs serially (serial_tbb below), which changes no result: the ranges it splits
//   are disjoint and each photon's search reads no other's result;
// - luminance has mr-sanders' default render space (ACEScg) fixed, and Color3f is
//   reduced to its fields;
// - SANDERS_HD is dropped, and what was out of line is inline, being in a header.
// Kept in mr-sanders' formatting (clang-format off), so it diffs against the original.
#pragma once

#include <causticskit/photon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mrs {

using csk::PhotonTime;
using csk::pi;
using csk::time_kernel;
using csk::Vec3f;
using csk::detail::Bounds3f;
using csk::detail::expand;
using csk::detail::StreamPick;

// tbb's calls, run serially.
namespace serial_tbb {
template <class A, class B> void parallel_invoke(A&& a, B&& b) {
    a();
    b();
}
template <class T> struct blocked_range {
    blocked_range(T b, T e) : b_(b), e_(e) {}
    T begin() const { return b_; }
    T end() const { return e_; }
    T b_, e_;
};
template <class T, class F> void parallel_for(T lo, T hi, F&& f) {
    for (T i = lo; i < hi; ++i)
        f(i);
}
template <class T, class F> void parallel_for(blocked_range<T> const& r, F&& f) {
    f(r);
}
} // namespace serial_tbb
namespace tbb = serial_tbb;

struct Color3f {
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

// color/color.h, with kRenderAcescg's weights.
inline float luminance(Color3f c) {
    Vec3f const y{0.2722f, 0.6741f, 0.0537f};
    return y.x * c.r + y.y * c.g + y.z * c.b;
}

// render/bounce_kernel.h
inline constexpr int kCausticNp = 16;

// clang-format off

// ---- photon_tree.h

// A stored photon, also a kd-tree node.
struct SurfacePhoton {
    Vec3f    pos;
    Vec3f    dir_in;
    Color3f  flux;       // power carried (already normalised)

    // Its kernel radius, and the widest in its kd-tree range.
    float    radius = 0.f;
    float    reach  = 0.f;

    // Guiding provenance (Conty & Kulla sec 5 visibility feedback)
    uint32_t guide_pair = 0xFFFFFFFFu;
    uint16_t guide_cell = 0u;

    uint16_t axis      : 2  = 0;   // its range's split axis
    uint16_t refracted : 1  = 0;   // its last caster refracted it (CausticChain::refracted)
    uint16_t chain     : 12 = 0;   // its bounces past the first (chain_count)
    uint16_t backfacing : 1 = 0;   // it reached its surface from behind (HitRecord's)

    // The pdf a camera path reaches this photon's light with from its first
    // hit (Conty & Kulla sec 7.1 Pl).
    float    light_pdf = 0.f;
};
static_assert(sizeof(SurfacePhoton) == 56, "a kd-tree node, shared with the device");

// Result of a stochastic single-photon lookup.
struct PhotonQuery {
    bool     found = false;
    Vec3f    dir_in{};
    Color3f  flux{};
    uint32_t guide_pair = 0xFFFFFFFFu;
    uint32_t guide_cell = 0u;
    float    light_pdf  = 0.f;
    uint8_t  refracted  = 0;
    uint8_t  backfacing = 0;
    uint16_t chain      = 0;
};

// Photons in implicit kd-tree order (Jensen 2001 sec. 2.2): [lo, hi)'s node
// is at its middle, and ranges of kPhotonLeaf or fewer are leaves.
inline constexpr uint32_t kPhotonLeaf = 8;

struct PhotonMapView {
    SurfacePhoton const* photons   = nullptr;
    uint32_t             n_photons = 0;
    PhotonTime const*    times     = nullptr;   // a timed pass's, one a photon
};

// Visits the photons near x, nearer side first (Jensen 2001 sec. 2.3.4),
// skipping a range at least `reach2(node)` from x.
template <class Reach2, class Visit>
inline void walk_photons(PhotonMapView const& m, Vec3f x,
                         Reach2&& reach2, Visit&& visit) {
    // `off`: x's per-axis distance to the range (Arya & Mount 1993).
    struct Range { uint32_t lo, hi; Vec3f off; };
    Range todo[2 * 32 + 2];   // two a level, and no tree is deeper than 32
    int   top = 0;
    if (m.n_photons) todo[top++] = {0u, m.n_photons, Vec3f{0.0f, 0.0f, 0.0f}};
    while (top > 0) {
        Range const    r   = todo[--top];
        uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
        if (!(length_squared(r.off) < reach2(mid))) continue;
        if (r.hi - r.lo <= kPhotonLeaf) {
            for (uint32_t i = r.lo; i < r.hi; ++i) visit(i, length_squared(m.photons[i].pos - x));
            continue;
        }
        SurfacePhoton const& p = m.photons[mid];
        Vec3f plane = r.off;
        plane[p.axis] = x[p.axis] - p.pos[p.axis];
        Range const below{r.lo, mid, r.off}, above{mid + 1, r.hi, r.off};
        Range near = plane[p.axis] < 0.0f ? below : above;
        Range far  = plane[p.axis] < 0.0f ? above : below;
        far.off = plane;
        if (far.lo < far.hi)   todo[top++] = far;
        todo[top++] = {mid, mid + 1, plane};
        if (near.lo < near.hi) todo[top++] = near;
    }
}

// The luminance of flux f a camera path of hero channel `hero` (-1: none) sees: a
// path that dispersed sees only its own channel's photons (Šik 2025 sec. 2.4).
inline float seen_luminance(Color3f f, int32_t hero) {
    if (hero < 0) return luminance(f);
    return luminance(Color3f{hero == 0 ? f.r : 0.0f, hero == 1 ? f.g : 0.0f,
                             hero == 2 ? f.b : 0.0f});
}

// Clipped to the lookup's footprint `r_g` when it has one (Conty & Kulla sec. 6.1).
inline float photon_kernel_radius(float own, float r_g) {
    return r_g > 0.0f ? std::min(own, r_g) : own;
}

// What photon p's cone kernel adds at squared distance d2 for a camera path of hero
// `hero`, weighted by the luminance it sees.
inline float photon_pick_weight(SurfacePhoton const& p, float d2, float r_g,
                                int32_t hero) {
    float const r = photon_kernel_radius(p.radius, r_g);
    if (!(d2 < r * r)) return 0.0f;
    return seen_luminance(p.flux, hero) * 3.0f * (1.0f - std::sqrt(d2) / r) / (pi<float> * r * r);
}

// The pick's estimate: flux * K / (w / sum), w being luminance * K.
inline PhotonQuery photon_picked(SurfacePhoton const& p, float sum, int32_t hero) {
    float const s = sum / seen_luminance(p.flux, hero);
    PhotonQuery q;
    q.found      = true;
    q.dir_in     = p.dir_in;
    q.flux       = Color3f{p.flux.r * s, p.flux.g * s, p.flux.b * s};
    q.guide_pair = p.guide_pair;
    q.guide_cell = p.guide_cell;
    q.light_pdf  = p.light_pdf;
    q.refracted  = p.refracted;
    q.backfacing = p.backfacing;
    q.chain      = p.chain;
    return q;
}

// One photon, picked by what its cone kernel adds at x (Conty & Kulla sec. 6.1) for a
// camera path at time u.
inline PhotonQuery photon_query(PhotonMapView const& m, Vec3f x, float u_pick, float r_g,
                                float u, int32_t hero) {
    auto const reach2 = [&](uint32_t i) {
        float const r = photon_kernel_radius(m.photons[i].reach, r_g);
        return r * r;
    };
    StreamPick pick{0.0f, u_pick};
    SurfacePhoton const* chosen = nullptr;
    walk_photons(m, x, reach2, [&](uint32_t i, float d2) {
        float const w = photon_pick_weight(m.photons[i], d2, r_g, hero)
                      * time_kernel(m.times ? m.times + i : nullptr, u);
        if (pick.add(w)) chosen = &m.photons[i];
    });
    return chosen ? photon_picked(*chosen, pick.sum, hero) : PhotonQuery{};
}

// ---- photon_map.h

class PhotonMap {
public:
    // No kernel is wider than `max_radius`; `times`: a timed pass's, one a photon.
    void build(std::vector<SurfacePhoton> photons, std::vector<PhotonTime> times,
               float max_radius);

    bool   empty()  const { return photons_.empty(); }
    size_t size()   const { return photons_.size(); }

    // What photon_query reads, valid until the next build, which bumps the generation.
    PhotonMapView view() const {
        return {photons_.data(), static_cast<uint32_t>(photons_.size()),
                times_.empty() ? nullptr : times_.data()};
    }
    uint32_t generation() const { return generation_; }

private:
    std::vector<SurfacePhoton> photons_;
    std::vector<PhotonTime>    times_;
    uint32_t generation_ = 0;
};

// ---- photon_map.cpp

namespace {

constexpr uint32_t kSerialRange = 1u << 14;

// Jensen 2001 sec. 2.2.2: a range's median along its widest axis is its node;
// `photon(e)` is element e's.
template <class E, class Photon>
void build_range(E* e, uint32_t lo, uint32_t hi, Photon const& photon) {
    if (hi - lo <= kPhotonLeaf) return;
    Bounds3f b;
    for (uint32_t i = lo; i < hi; ++i) b = expand(b, photon(e[i]).pos);
    int const      axis = b.max_extent();
    uint32_t const mid  = lo + (hi - lo) / 2;
    std::nth_element(e + lo, e + mid, e + hi, [axis, &photon](E const& a, E const& c) {
        return photon(a).pos[axis] < photon(c).pos[axis];
    });
    photon(e[mid]).axis = static_cast<unsigned>(axis) & 3u;
    if (hi - lo < kSerialRange) {
        build_range(e, lo, mid, photon);
        build_range(e, mid + 1, hi, photon);
    } else {
        tbb::parallel_invoke([=, &photon] { build_range(e, lo, mid, photon); },
                             [=, &photon] { build_range(e, mid + 1, hi, photon); });
    }
}

// The widest radius in [lo, hi), stored on its node.
float reach_range(SurfacePhoton* p, uint32_t lo, uint32_t hi) {
    if (lo >= hi) return 0.0f;
    uint32_t const mid = lo + (hi - lo) / 2;
    if (hi - lo <= kPhotonLeaf) {
        float r = 0.0f;
        for (uint32_t i = lo; i < hi; ++i) r = std::max(r, p[i].radius);
        return p[mid].reach = r;
    }
    float a = 0.0f, c = 0.0f;
    if (hi - lo < kSerialRange) {
        a = reach_range(p, lo, mid);
        c = reach_range(p, mid + 1, hi);
    } else {
        tbb::parallel_invoke([&] { a = reach_range(p, lo, mid); },
                             [&] { c = reach_range(p, mid + 1, hi); });
    }
    return p[mid].reach = std::max({p[mid].radius, a, c});
}

} // namespace

inline void PhotonMap::build(std::vector<SurfacePhoton> photons, std::vector<PhotonTime> times,
                             float max_radius) {
    ++generation_;
    auto const n = static_cast<uint32_t>(photons.size());
    if (times.empty()) {
        photons_ = std::move(photons);
        times_.clear();
        build_range(photons_.data(), 0, n, [](auto& p) -> auto& { return p; });
    } else {
        // Each time follows its photon into the tree.
        struct Timed { SurfacePhoton p; PhotonTime t; };
        std::vector<Timed> both(n);
        for (uint32_t i = 0; i < n; ++i) both[i] = {photons[i], times[i]};
        build_range(both.data(), 0, n, [](auto& e) -> auto& { return e.p; });
        photons_.resize(n);
        times_.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            photons_[i] = both[i].p;
            times_[i]   = both[i].t;
        }
    }

    // Radius to the Np-th neighbour (Silverman 1986 sec. 5.4), by Jensen's heap search.
    PhotonMapView const m    = view();
    float const         cap2 = max_radius * max_radius;
    tbb::parallel_for(uint32_t{0}, n, [&](uint32_t i) {
        constexpr int N = kCausticNp + 1;   // itself included
        float d2[N];
        int   k = 0;
        float r2 = cap2;
        walk_photons(m, photons_[i].pos, [&](uint32_t) { return r2; },
                     [&](uint32_t, float d) {
                         if (!(d < r2)) return;
                         if (k == N) std::pop_heap(d2, d2 + k--);
                         d2[k++] = d;
                         std::push_heap(d2, d2 + k);
                         if (k == N) r2 = d2[0];
                     });
        photons_[i].radius = std::sqrt(r2);
    });
    if (!times_.empty()) {
        // A timed photon's: the Np nearest in time of its M nearest timed photons set
        // both its radius and its time half width (Cammarano & Jensen 2002 sec. 7.1,
        // where M = 2 Np), a neighbour counted with its mirror images at the shutter's
        // ends (Schuster 1985), so that the width there is the one in between. Past
        // 2 Np, M grows as the cube root of their count, which shrinks both widths alike:
        // their consistency needs the time window to go to zero, where a fixed M keeps
        // it a fixed share of the time a point is lit. The cube root balances the
        // blur of the two (r^2 ~ M / N against h ~ Np / M); its scale, 1, is a free
        // choice, C&J's 2 Np at 2^15 timed photons.
        std::vector<uint8_t> timed(n);
        uint32_t             n_timed = 0;
        for (uint32_t i = 0; i < n; ++i) n_timed += timed[i] = times_[i].h < 1.0f;
        int const M = std::max(2 * kCausticNp, static_cast<int>(std::cbrt(double(n_timed))));
        int const N = M + 1, kept = kCausticNp + 1;   // itself included
        struct Neighbour { float d2, t; };
        struct Near { float d2, dt; };
        auto const farther = [](Neighbour a, Neighbour b) { return a.d2 < b.d2; };
        tbb::parallel_for(tbb::blocked_range<uint32_t>(0, n), [&](auto const& range) {
            std::vector<Neighbour> nb(static_cast<size_t>(N));
            std::vector<Near>      near(3 * static_cast<size_t>(N));
            for (uint32_t i = range.begin(); i != range.end(); ++i) {
                if (!timed[i]) continue;
                int   k  = 0;
                float r2 = cap2;
                float const t = times_[i].t;
                walk_photons(m, photons_[i].pos, [&](uint32_t) { return r2; },
                             [&](uint32_t j, float d) {
                                 if (!(d < r2) || !timed[j]) return;
                                 if (k == N) std::pop_heap(nb.begin(), nb.begin() + k--, farther);
                                 nb[size_t(k++)] = {d, times_[j].t};
                                 std::push_heap(nb.begin(), nb.begin() + k, farther);
                                 if (k == N) r2 = nb[0].d2;
                             });
                // Too few to see a time: the whole shutter and the radius above, as if untimed.
                if (k < kept) {
                    times_[i].h = 1.0f;
                    continue;
                }
                for (int j = 0; j < k; ++j) {
                    Neighbour const e = nb[size_t(j)];
                    near[size_t(3 * j)]     = {e.d2, std::abs(e.t - t)};
                    near[size_t(3 * j + 1)] = {e.d2, e.t + t};
                    near[size_t(3 * j + 2)] = {e.d2, 2.0f - e.t - t};
                }
                std::nth_element(near.begin(), near.begin() + kept - 1, near.begin() + 3 * k,
                                 [](Near a, Near b) { return a.dt < b.dt; });
                r2 = 0.0f;
                float h = 0.0f;
                for (int j = 0; j < kept; ++j) {
                    r2 = std::max(r2, near[size_t(j)].d2);
                    h  = std::max(h, near[size_t(j)].dt);
                }
                times_[i].h        = std::min(h, 1.0f);
                photons_[i].radius = std::sqrt(r2);
            }
        });
    }
    reach_range(photons_.data(), 0, n);
}
// clang-format on

} // namespace mrs

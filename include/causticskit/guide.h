// Emission guiding: which light a photon leaves, toward where, and what credits the
// guide learns from (Conty & Kulla 2020 sec. 4-5). The runtime builds the views.
#pragma once

#include <causticskit/photon.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

CSK_NAMESPACE_BEGIN

namespace detail {
// Adds v to *p, stopping at UINT64_MAX: an add that wraps stores UINT64_MAX after it, as
// Linux's refcount_t saturates without a compare-and-swap loop (v6.12
// include/linux/refcount.h:8-17, "Saturation semantics"). A cell ends at min(sum, UINT64_MAX)
// in any order: a store follows only a wrap, and an add after the last store would wrap again.
CSK_HD inline void atomic_add(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    auto* const q = reinterpret_cast<unsigned long long*>(p);
    unsigned long long const old = atomicAdd(q, static_cast<unsigned long long>(v));
    if (old + v < old) // as FixedSum's add tests it
        atomicExch(q, ~0ull);
#elif defined(_MSC_VER)
    auto* const q = reinterpret_cast<long long volatile*>(p);
    if (static_cast<uint64_t>(_InterlockedExchangeAdd64(q, static_cast<long long>(v))) >
        UINT64_MAX - v)
        _InterlockedExchange64(q, -1);
#else
    if (__atomic_fetch_add(p, v, __ATOMIC_RELAXED) > UINT64_MAX - v)
        __atomic_store_n(p, UINT64_MAX, __ATOMIC_RELAXED);
#endif
}
} // namespace detail

namespace guide {

enum class Kind : uint32_t {
    Power, // lights in proportion to the host's powers [Jen96]
    Pairs, // (light, caster) pairs, each with a table of cells over its cone [CK20 4.1-4.3]
};

// One (light, caster) pair [CK20 4.1].
struct Pair {
    uint32_t light;    // the host's light id
    uint32_t target;   // the host's caster id, for the first-hit test; kNone: none
    Vec3f center;      // the caster's bounding sphere
    float radius;      // infinite: the light's whole sphere, sampled by the host (CSKCaster)
    float prior;       // its share, normalised over the pairs [CK20 4.2]
    uint32_t infinite; // an infinite light: a disk over the caster, from outside the scene
};

// What sampling reads; valid until the runtime's next update.
struct GuideView {
    Kind kind = Kind::Power;
    Pair const* pairs = nullptr; // Pairs
    uint32_t n_pairs = 0;
    uint32_t cells = 0;               // a pair's tile: res x res cells
    detail::Distribution2DView table; // Pairs: pair p's tile at rows p * res
    float const* power = nullptr;     // Power: the host's light powers ...
    float const* power_cdf = nullptr; // ... and their cdf, n_lights + 1
    float power_int = 0.0f;
    uint32_t const* lights = nullptr; // Power: the host's ids
    uint8_t const* infinite = nullptr;
    uint32_t n_lights = 0;
};

struct Sample {
    uint32_t light = kNone;  // the host's light id; kNone: no photon
    uint32_t id = kNone;     // the feedback cell (Pairs); kNone where nothing learns
    uint32_t target = kNone; // Pairs: the caster the first hit must be; kNone: any
    bool infinite = false;
    Vec2f u_point;        // for the host's point (or, infinite, direction) on the light
    Vec2f u_dir;          // Pairs: the point in the cell's tile; Power: passes through
    float density = 0.0f; // Pairs: the table's joint density over pairs and tiles; Power: pmf
    CSK_HD explicit operator bool() const { return light != kNone; }
};

// `path` is the photon's index in the pass, for guides that keep per-path state (none
// in v1). Power remaps u_point.x within the chosen light (pbrt-v4 SampleDiscrete).
CSK_HD inline Sample sample(GuideView const& g, uint32_t path, Vec2f u_point, Vec2f u_dir) {
    (void)path;
    Sample s;
    s.u_point = u_point;
    s.u_dir = u_dir;
    if (g.kind == Kind::Power) {
        if (!g.n_lights || !(g.power_int > 0.0f))
            return {};
        int const n = static_cast<int>(g.n_lights);
        int const off =
            detail::clamp(detail::upper_bound_index(g.power_cdf, n + 1, u_point.x) - 1, 0, n - 1);
        float const du = (u_point.x - g.power_cdf[off]) / (g.power_cdf[off + 1] - g.power_cdf[off]);
        s.u_point.x = detail::clamp(du, 0.0f, detail::one_minus_epsilon);
        s.light = g.lights[off];
        s.infinite = g.infinite[off] != 0;
        s.density = g.power[off] / (static_cast<float>(n) * g.power_int);
        return s;
    }
    if (g.n_pairs == 0)
        return {};
    // The pair, a point in its tile and their joint density [CK20 eqs. 3-4].
    float pdf;
    int cell;
    Vec2f w = g.table.sample(u_dir, pdf, cell);
    auto const n = static_cast<float>(g.n_pairs);
    auto const pidx = static_cast<uint32_t>(cell) / g.cells;
    w.x = (detail::min)(w.x, detail::one_minus_epsilon); // a heavy last column rounds up to 1
    w.y = detail::clamp(w.y * n - static_cast<float>(pidx), 0.0f, detail::one_minus_epsilon);
    Pair const& pr = g.pairs[pidx];
    s.light = pr.light;
    s.id = static_cast<uint32_t>(cell);
    s.target = pr.target;
    s.infinite = pr.infinite != 0;
    s.u_dir = w;
    s.density = pdf / n;
    return s;
}

// Where a Pairs photon leaves and what scales its power: the host multiplies its light's
// intensity (local) or power (infinite) by power_scale. Its footprint were it alone
// [CK20 eq. 5]: cone_radius + cone_spread x distance.
struct Aim {
    Vec3f origin, dir;
    float power_scale = 0.0f;
    float cone_radius = 0.0f;
    float cone_spread = 0.0f;
};

// A local light's photon from light_point, for a finite caster: a direction uniform in solid
// angle over the cone to its bounds [CK20 4.3], or, which CK20 does not treat, the whole sphere
// from inside them. The host offsets the origin off its emitter.
CSK_HD inline Aim aim(GuideView const& g, Sample const& s, Vec3f light_point) {
    Pair const& pr = g.pairs[s.id / g.cells];
    Vec3f const to_c = pr.center - light_point;
    float const dist = length(to_c);
    float cone = 2.f; // 1 - cos of its half angle
    if (dist > pr.radius) {
        float const s2 = (pr.radius / dist) * (pr.radius / dist);
        cone = s2 / (1.f + std::sqrt(1.f - s2));
    }
    float const cos_t = 1.f - s.u_dir.x * cone;
    float const sin_t = std::sqrt((detail::max)(0.f, 1.f - cos_t * cos_t));
    float const phi = two_pi<float> * s.u_dir.y;
    Aim a;
    a.origin = light_point;
    a.dir = Frame(dist > 0.f ? to_c / dist : Vec3f{0.f, 0.f, 1.f})
                .to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t});
    a.power_scale = two_pi<float> * cone / s.density;
    a.cone_spread = std::sqrt(2.f * cone / s.density);
    return a;
}

// An infinite light's photon along `dir`, for a finite caster: through a disk over it, from
// outside the scene's bounding sphere.
CSK_HD inline Aim aim_infinite(GuideView const& g, Sample const& s, Vec3f dir, Vec3f scene_center,
                               float scene_radius) {
    Pair const& pr = g.pairs[s.id / g.cells];
    Vec2f const d = detail::concentric_disk_sample(s.u_dir) * pr.radius;
    Vec3f const disk = pr.center + Frame(dir).to_world({d.x, d.y, 0.f});
    float const back = (detail::max)(0.f, dot(disk - scene_center, dir) + scene_radius);
    Aim a;
    a.origin = disk - dir * back;
    a.dir = dir;
    a.power_scale = pi<float> * pr.radius * pr.radius / s.density;
    a.cone_radius = pr.radius / std::sqrt(s.density);
    return a;
}

// The solid angle of a sphere seen from `eye`, 2 pi (1 - cos theta_max), or pi sin^2 theta_max
// below 1.5 deg (pbrt-v4 Sphere::PDF): 2 pi, a hemisphere, from inside it, which is CK20 4.2's
// clamp to the camera plane.
CSK_HD inline float sphere_solid_angle(Vec3f eye, Vec3f center, float radius) {
    float const d = length(center - eye);
    float const sin_t = d > radius ? radius / d : 1.0f;
    float const sin2 = sin_t * sin_t;
    if (sin2 < 0.00068523f)
        return pi<float> * sin2;
    return two_pi<float> * (1.0f - std::sqrt((detail::max)(0.f, 1.f - sin2)));
}

// A pair's prior [CK20 eqs. 1-2]: the caster's solid angle omega, S(p) = 1 / (1 + 1/p^2)
// from p, the mean solid-angle pdf of the light's samples from the caster's centre, and w,
// their mean radiance / pdf [CK20 4.2].
CSK_HD inline float ck20_prior(float omega, float p, float w) {
    float const S = 1.0f / (1.0f + 1.0f / (p * p));
    return omega * S * w;
}

// Visibility feedback [CK20 5], per cell: surface lookups and beams apart.
enum class Channel : uint32_t { Surface, Beam };

struct FeedbackView {
    uint64_t* surface = nullptr;
    uint64_t* beam = nullptr;
    uint32_t n = 0;
};

// A credit in fixed point at 2^32, FixedSum's (OpenMM's) scale, so sums do not depend on their
// order [CK20 5], rounded to the nearest 2^-32 (detail::round_fixed): one of at most 2^-33 is lost.
// One of 2^32 or more, +Inf too, is clamped below it, where the cast is defined; a NaN or
// non-positive credit adds nothing. A cell's sum over a pass saturates at 2^64 - 1, 2^32 in host
// units. A host scales its credits into range (the fold's normalisation cancels any scale
// [CK20 5]). On S0, the tables stayed within L1 1e-3 of exact sums' for credits scaled by 1e-3 to
// 1e9 at 2^32, and by 1 to 1e12 at 2^24: as wide a window, 8 binades higher.
CSK_HD inline uint64_t quantize(float w) {
    constexpr float kFix = 4294967296.0f;
    if (!(w > 0.0f))
        return 0;
    return detail::round_fixed((detail::min)(w, 0x1.fffffep31f) * kFix);
}

// Any thread, during rendering.
CSK_HD inline void credit(FeedbackView const& f, Channel c, uint32_t id, float w) {
    if (id >= f.n)
        return;
    if (uint64_t const q = quantize(w))
        detail::atomic_add((c == Channel::Surface ? f.surface : f.beam) + id, q);
}

} // namespace guide
CSK_NAMESPACE_END

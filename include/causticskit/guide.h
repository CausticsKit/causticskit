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
    if (atomicAdd(q, static_cast<unsigned long long>(v)) > ~0ull - v)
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
    float radius;      // < 0: the whole sphere, a caster of infinite radius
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
    w.y = w.y * n - static_cast<float>(pidx);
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

// A local light's photon from light_point: a direction uniform in solid angle over the
// cone to the caster's bounds [CK20 4.3], or, which CK20 does not treat, the whole sphere from
// inside them. A whole-sphere caster's sphere is in a fixed world frame, so that a cell is one
// set of directions from every point of the light. The host offsets the origin off its emitter.
CSK_HD inline Aim aim(GuideView const& g, Sample const& s, Vec3f light_point) {
    Pair const& pr = g.pairs[s.id / g.cells];
    bool const whole = pr.radius < 0.f;
    Vec3f const to_c = pr.center - light_point;
    float const dist = length(to_c);
    float cone = 2.f; // 1 - cos of its half angle
    if (!whole && dist > pr.radius) {
        float const s2 = (pr.radius / dist) * (pr.radius / dist);
        cone = s2 / (1.f + std::sqrt(1.f - s2));
    }
    bool const fixed = whole || !(dist > 0.f);
    float const cos_t = 1.f - s.u_dir.x * cone;
    float const sin_t = std::sqrt((detail::max)(0.f, 1.f - cos_t * cos_t));
    float const phi = two_pi<float> * s.u_dir.y;
    Aim a;
    a.origin = light_point;
    a.dir = Frame(fixed ? Vec3f{0.f, 0.f, 1.f} : to_c / dist)
                .to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t});
    a.power_scale = two_pi<float> * cone / s.density;
    a.cone_spread = std::sqrt(2.f * cone / s.density);
    return a;
}

// An infinite light's photon along `dir`: through a disk over the caster, or over the scene's
// bounding sphere for a whole-sphere caster, from outside that sphere. The disk turns with dir,
// so a cell is one place in the scene only for a directional light.
CSK_HD inline Aim aim_infinite(GuideView const& g, Sample const& s, Vec3f dir, Vec3f scene_center,
                               float scene_radius) {
    Pair const& pr = g.pairs[s.id / g.cells];
    bool const scene = pr.radius < 0.f;
    Vec3f const center = scene ? scene_center : pr.center;
    float const radius = scene ? scene_radius : pr.radius;
    Vec2f const d = detail::concentric_disk_sample(s.u_dir) * radius;
    Vec3f const disk = center + Frame(dir).to_world({d.x, d.y, 0.f});
    float const back = (detail::max)(0.f, dot(disk - scene_center, dir) + scene_radius);
    Aim a;
    a.origin = disk - dir * back;
    a.dir = dir;
    a.power_scale = pi<float> * radius * radius / s.density;
    a.cone_radius = radius / std::sqrt(s.density);
    return a;
}

// The solid angle of a sphere seen from `eye`, as mr-sanders computes Omega: 2 pi, a
// hemisphere, from inside it, which is CK20 4.2's clamp to the camera plane.
CSK_HD inline float sphere_solid_angle(Vec3f eye, Vec3f center, float radius) {
    float const d = length(center - eye);
    float const sin_t = d > radius ? radius / d : 1.0f;
    float const cos_t = std::sqrt((detail::max)(0.f, 1.f - sin_t * sin_t));
    return two_pi<float> * (1.0f - cos_t);
}

// A pair's prior [CK20 eqs. 1-2]: the caster's solid angle omega, S(p) = 1 / (1 + 1/p^2)
// from the light's NEE pdf p at the caster, and the pair's weight w.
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

// A credit in 2^24 fixed point, so sums do not depend on their order. As mr-sanders, a
// NaN or non-positive credit adds nothing and one above 1e6, +Inf too, adds 1e6.
CSK_HD inline uint64_t quantize(float w) {
    constexpr float kFix = 16777216.0f;
    if (!(w > 0.0f))
        return 0;
    return static_cast<uint64_t>((detail::min)(w, 1e6f) * kFix);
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

// Emission guiding [CK20 4-5]: which light a photon leaves, in which direction, and the
// credits the guide learns from. The runtime builds the views.
#pragma once

#include <causticskit/photon.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

CSK_NAMESPACE_BEGIN

namespace detail {
// Adds v to *p, saturating at UINT64_MAX without a compare-and-swap loop: an add that wraps then
// stores UINT64_MAX (as Linux's refcount_t, include/linux/refcount.h). In any order a cell ends at
// min(sum, UINT64_MAX), because an add after a store wraps again.
CSK_HD inline void atomic_add(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    auto* const q = reinterpret_cast<unsigned long long*>(p);
    unsigned long long const old = atomicAdd(q, static_cast<unsigned long long>(v));
    // A 64-bit wrap test. OptiX 9.1 compiles it correctly here, unlike the 64-bit form of
    // detail::add_saturating (math.h).
    if (old + v < old)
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
    uint32_t target;   // the host's caster id, for the first-hit test; kNone: no test
    Vec3f center;      // the caster's bounding sphere
    float radius;      // infinite: the whole sphere around the light, sampled by the host
    float prior;       // the pair's share, normalised over the pairs [CK20 4.2]
    uint32_t infinite; // nonzero for an infinite light (aim_infinite)
};

// What sample and aim read. Valid until the guide's next build, update, reset or upload.
struct GuideView {
    Kind kind = Kind::Power;
    Pair const* pairs = nullptr; // Pairs
    uint32_t n_pairs = 0;
    uint32_t cells = 0;               // cells per pair: a tile of res x res
    detail::Distribution2DView table; // Pairs: the tile of pair p starts at row p * res
    float const* power = nullptr;     // Power: the host's light powers
    float const* power_cdf = nullptr; // Power: their cdf, n_lights + 1 values
    float power_int = 0.0f;
    uint32_t const* lights = nullptr; // Power: the host's light ids
    uint8_t const* infinite = nullptr;
    uint32_t n_lights = 0;
};

struct Sample {
    uint32_t light = kNone;  // the host's light id; kNone: no photon
    uint32_t id = kNone;     // Pairs: the feedback cell; kNone: nothing to credit
    uint32_t target = kNone; // Pairs: the caster the first hit must be; kNone: any
    bool infinite = false;
    Vec2f u_point;        // for the host's point on the light, or its direction if infinite
    Vec2f u_dir;          // Pairs: the point in the pair's tile; Power: unchanged
    float density = 0.0f; // Pairs: the table's joint density over pairs and tiles; Power: pmf
    CSK_HD explicit operator bool() const { return light != kNone; }
};

// Samples a photon's emission. Power remaps u_point.x within the chosen light (pbrt-v4
// SampleDiscrete).
CSK_HD inline Sample sample(GuideView const& g, Vec2f u_point, Vec2f u_dir) {
    Sample s;
    s.u_point = u_point;
    s.u_dir = u_dir;
    if (g.kind == Kind::Power) {
        if (!g.n_lights || !(g.power_int > 0.0f))
            return {};
        int const n = static_cast<int>(g.n_lights);
        int const off = detail::cdf_bucket(g.power_cdf, n, u_point.x);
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

// Where a Pairs photon leaves, and the scale of its power. The host multiplies the light's
// intensity (local light) or its power per unit area facing it (infinite light) by
// power_scale. The photon's footprint [CK20 4.3] is cone_radius + cone_spread x distance.
struct Aim {
    Vec3f origin, dir;
    float power_scale = 0.0f;
    float cone_radius = 0.0f;
    float cone_spread = 0.0f;
};

// Aims a local light's photon from light_point at a finite caster: a direction uniform in
// solid angle over the cone to the caster's bounding sphere [CK20 4.3], or (not in CK20) over
// the whole sphere if light_point is inside it. The host offsets the origin off its emitter.
CSK_HD inline Aim aim(GuideView const& g, Sample const& s, Vec3f light_point) {
    Pair const& pr = g.pairs[s.id / g.cells];
    Vec3f const to_c = pr.center - light_point;
    float const dist = length(to_c);
    float cone = 2.f; // 1 - cos of the cone's half angle
    if (dist > pr.radius) {
        float const s2 = (pr.radius / dist) * (pr.radius / dist);
        cone = s2 / (1.f + std::sqrt(1.f - s2));
    }
    float const v = s.u_dir.x * cone; // 1 - cos: a narrow cone's cosine would round to 1
    float const sin_t = std::sqrt(v * (2.f - v));
    float const phi = two_pi<float> * s.u_dir.y;
    Aim a;
    a.origin = light_point;
    a.dir = Frame(dist > 0.f ? to_c / dist : Vec3f{0.f, 0.f, 1.f})
                .to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), 1.f - v});
    a.power_scale = two_pi<float> * cone / s.density;
    a.cone_spread = std::sqrt(2.f * cone / s.density);
    return a;
}

// Aims an infinite light's photon along `dir` at a finite caster: through a disk over the
// caster, starting outside the scene's bounding sphere.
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

// The solid angle of a sphere seen from `eye`: 2 pi (1 - cos theta_max), or pi sin^2 theta_max
// below 1.5 degrees (pbrt-v4 Sphere::PDF). From inside the sphere the result is 2 pi, a
// hemisphere: the clamp to the camera plane of [CK20 4.2].
CSK_HD inline float sphere_solid_angle(Vec3f eye, Vec3f center, float radius) {
    float const d = length(center - eye);
    float const sin_t = d > radius ? radius / d : 1.0f;
    float const sin2 = sin_t * sin_t;
    if (sin2 < 0.00068523f)
        return pi<float> * sin2;
    return two_pi<float> * (1.0f - std::sqrt((detail::max)(0.f, 1.f - sin2)));
}

// A pair's prior [CK20 eqs. 1-2]: omega x S(p) x w. omega is the caster's solid angle, p the
// mean solid-angle pdf of the light's samples from the caster's centre, S(p) = 1 / (1 + 1/p^2)
// and w the mean radiance / pdf of those samples.
CSK_HD inline float ck20_prior(float omega, float p, float w) {
    float const S = 1.0f / (1.0f + 1.0f / (p * p));
    return omega * S * w;
}

// Visibility feedback [CK20 5] is kept per cell, separately for surface lookups and beams.
enum class Channel : uint32_t { Surface, Beam };

struct FeedbackView {
    uint64_t* surface = nullptr;
    uint64_t* beam = nullptr;
    uint32_t n = 0;
};

// A credit in fixed point at 2^32, the scale of FixedSum, so a sum does not depend on the
// order of its credits. A credit rounds to the nearest 2^-32, so one of at most 2^-33 is lost.
// One of 2^32 or more is clamped just below 2^32. A NaN or non-positive credit adds nothing. A
// cell's sum saturates at 2^64 - 1, which is 2^32 in host units. The host scales its credits
// into this range; the fold's normalisation cancels any scale [CK20 5].
CSK_HD inline uint64_t quantize(float w) {
    if (w > 0.0f) // a guard, not an early return: see FixedSum::add
        return detail::to_fixed((detail::min)(w, 0x1.fffffep31f));
    return 0;
}

// Adds credit w to cell `id` of channel c. An id out of range, e.g. kNone, is ignored. Any
// thread may call it during rendering.
CSK_HD inline void credit(FeedbackView const& f, Channel c, uint32_t id, float w) {
    if (id >= f.n)
        return;
    if (uint64_t const q = quantize(w))
        detail::atomic_add((c == Channel::Surface ? f.surface : f.beam) + id, q);
}

} // namespace guide
CSK_NAMESPACE_END

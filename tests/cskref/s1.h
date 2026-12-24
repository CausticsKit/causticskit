// S1, the area-light scene: a Lambertian floor at z = 0 under a one-sided quad light, with a
// Phong caster, an IOR-1 sphere or a medium box. The light and the caster may translate over the
// shutter, time u in [0, 1). Its variants serve the checks C2 (the sphere changes nothing), C3
// (the hybrid against path tracing) and C5 (C3 under motion blur).
#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "common.h"

namespace cskref {

using csk::Vec2f;
using Beams = csk::BeamDeposits<csk::RgbBeam>;

// A rectangle: centre c and perpendicular half edges u and v. The normal is u x v.
struct Quad {
    Vec3f c, u, v;

    Vec3f normal() const { return normalize(cross(u, v)); }
    float area() const { return 4.0f * csk::length(u) * csk::length(v); }
    Vec3f point(Vec2f s) const { return c + u * (2.0f * s.x - 1.0f) + v * (2.0f * s.y - 1.0f); }
    // The solid-angle pdf at p of a uniform point y: d^2 / (|cos| A) (pbrt-v4 Triangle::PDF).
    float pdf(Vec3f p, Vec3f y) const {
        Vec3f const w = y - p;
        float const d2 = dot(w, w);
        return d2 * std::sqrt(d2) / (std::abs(dot(w, normal())) * area());
    }
    // The t > 0 where o + t d crosses the quad, else 0.
    float hit(Vec3f o, Vec3f d) const {
        Vec3f const n = cross(u, v);
        float const t = dot(c - o, n) / dot(d, n);
        Vec3f const q = o + d * t - c;
        return t > 0.0f && std::abs(dot(q, u)) <= dot(u, u) && std::abs(dot(q, v)) <= dot(v, v)
                   ? t
                   : 0.0f;
    }
};

// pbrt-v4 SampleUniformDiskConcentric.
inline Vec2f sample_disk(Vec2f u) {
    float const a = 2.0f * u.x - 1.0f, b = 2.0f * u.y - 1.0f, quarter = csk::pi<float> / 4.0f;
    if (a == 0.0f && b == 0.0f)
        return {0.0f, 0.0f};
    bool const x = std::abs(a) > std::abs(b);
    float const r = x ? a : b, phi = x ? quarter * (b / a) : 2.0f * quarter - quarter * (a / b);
    return {r * std::cos(phi), r * std::sin(phi)};
}

// pbrt-v4 SampleCosineHemisphere, about n.
inline Vec3f sample_cosine(Vec3f n, Vec2f u) {
    Vec2f const d = sample_disk(u);
    float const z = std::sqrt(std::max(0.0f, 1.0f - d.x * d.x - d.y * d.y));
    return csk::Frame(n).to_world({d.x, d.y, z});
}

// A BSDF: f, pdf (over the sphere) and sample. wo and wi point away from a vertex with normal n.
struct Lambert {
    float albedo;

    float f(Vec3f, Vec3f wi, Vec3f n) const {
        return dot(wi, n) > 0.0f ? albedo / csk::pi<float> : 0.0f;
    }
    float pdf(Vec3f, Vec3f wi, Vec3f n) const {
        return std::max(dot(wi, n), 0.0f) / csk::pi<float>;
    }
    Vec3f sample(Vec3f, Vec3f n, Vec2f u) const { return sample_cosine(n, u); }
};

// The modified Phong lobe (Lawrence's notes p. 1 and p. 4, after Lafortune & Willems 1994; e is
// their n): f = ks (e + 2) / (2 pi) cos^e a, where a is the angle between wi and the mirror
// direction of wo. Sampled with pdf (e + 1) / (2 pi) cos^e a. A sample below the surface carries
// nothing.
struct Phong {
    float ks, e;

    static Vec3f mirror(Vec3f wo, Vec3f n) { return n * (2.0f * dot(wo, n)) - wo; }
    float lobe(Vec3f wo, Vec3f wi, Vec3f n) const { // cos^e a / (2 pi)
        float const c = dot(wi, mirror(wo, n));
        return c > 0.0f ? std::pow(c, e) / (2.0f * csk::pi<float>) : 0.0f;
    }
    float f(Vec3f wo, Vec3f wi, Vec3f n) const {
        return dot(wi, n) > 0.0f ? ks * (e + 2.0f) * lobe(wo, wi, n) : 0.0f;
    }
    float pdf(Vec3f wo, Vec3f wi, Vec3f n) const { return (e + 1.0f) * lobe(wo, wi, n); }
    Vec3f sample(Vec3f wo, Vec3f n, Vec2f u) const {
        float const c = std::pow(u.x, 1.0f / (e + 1.0f));
        float const s = std::sqrt(std::max(0.0f, 1.0f - c * c));
        float const phi = 2.0f * csk::pi<float> * u.y;
        return csk::Frame(mirror(wo, n)).to_world({s * std::cos(phi), s * std::sin(phi), c});
    }
};

struct S1 {
    enum class Part { None, Floor, Light, Caster, Sphere };
    struct Hit {
        Part part = Part::None;
        float t = 0.0f;
        bool front = false; // hit on the side that the light's or caster's normal faces
        float exit = 0.0f;  // t at the sphere's far side
    };
    static constexpr int kRes = 128; // sensor pixels per side

    Quad light;
    Vec3f le{1.0f}; // the light's radiance, on its front
    bool has_caster = false, has_sphere = false;
    Quad caster{};
    Phong phong{0.9f, 50.0f};
    Vec3f centre{}; // of the sphere, which passes rays straight through (IOR 1)
    float radius = 0.0f;
    Vec3f velocity{}; // of the light and the caster
    // For C5: the sensor moves with the light, and deposits carry their times.
    bool tracking = false, timed = false;
    Lambert floor{0.5f};
    Vec2f sensor{};      // the lowest corner of the floor square the sensor sees
    float sensor_size{}; // the edge of that square
    // The fog: a homogeneous HG medium filling the box [lo, hi]. Points are stored at scatter
    // events or, with `collisions`, at first collisions. Beams have radius beam_radius.
    bool has_medium = false, collisions = false;
    Vec3f lo{}, hi{};
    csk::HgMedium medium{};
    float beam_radius = 0.0f;

    Quad light_at(float u) const { return {light.c + velocity * u, light.u, light.v}; }
    Quad caster_at(float u) const { return {caster.c + velocity * u, caster.u, caster.v}; }

    // The nearest part along o + t d, d unit, skipping `from`, the part the ray leaves.
    Hit intersect(Vec3f o, Vec3f d, Part from, float u) const {
        Hit h;
        auto const nearer = [&](float t) { return t > 0.0f && (h.part == Part::None || t < h.t); };
        if (from != Part::Floor && d.z < 0.0f)
            h = {Part::Floor, -o.z / d.z};
        for (Part p : {Part::Light, Part::Caster}) {
            if (p == from || (p == Part::Caster && !has_caster))
                continue;
            Quad const q = p == Part::Light ? light_at(u) : caster_at(u);
            if (float const t = q.hit(o, d); nearer(t))
                h = {p, t, dot(d, cross(q.u, q.v)) < 0.0f};
        }
        if (has_sphere && from != Part::Sphere) {
            Vec3f const oc = o - centre;
            float const b = dot(oc, d), disc = b * b - (dot(oc, oc) - radius * radius);
            float const root = disc > 0.0f ? std::sqrt(disc) : 0.0f;
            if (disc > 0.0f && nearer(-b - root))
                h = {Part::Sphere, -b - root, false, -b + root};
        }
        return h;
    }

    // The floor point at s in [0, 1)^2 within pixel p. Rows run bottom to top.
    Vec3f pixel(uint32_t p, Vec2f s) const {
        float const w = sensor_size / kRes;
        return {sensor.x + (static_cast<float>(p % kRes) + s.x) * w,
                sensor.y + (static_cast<float>(p / kRes) + s.y) * w, 0.0f};
    }
    float pixel_radius() const { return sensor_size / (2.0f * kRes); }

    // The part [t0, t1] of o + t d, t >= 0, inside the medium's box; none if t0 > t1 (pbrt-v4
    // Bounds3::IntersectP, whose comparisons drop the NaN of 0 / 0).
    std::pair<float, float> in_medium(Vec3f o, Vec3f d) const {
        float t0 = 0.0f, t1 = std::numeric_limits<float>::infinity();
        for (int a = 0; a < 3; ++a) {
            float tn = (lo[a] - o[a]) / d[a], tf = (hi[a] - o[a]) / d[a];
            if (tn > tf)
                std::swap(tn, tf);
            t0 = tn > t0 ? tn : t0;
            t1 = tf < t1 ? tf : t1;
        }
        return {t0, t1};
    }

    // The caustic scene of s1.cpp: the light faces up, away from the floor, into the caster,
    // which reflects the light's centre onto the floor below. The sensor holds the caustic,
    // still or moving 0.5 along x, down to 1e-4 of its peak.
    static S1 caustic() {
        S1 s;
        s.light = {{-1.5f, 0.0f, 0.5f}, {0.3f, 0.0f, 0.0f}, {0.0f, 0.3f, 0.0f}};
        s.has_caster = true;
        Vec3f const c{0.0f, 0.0f, 2.0f}, u{0.0f, 0.6f, 0.0f};
        Vec3f const n = normalize(normalize(s.light.c - c) + Vec3f{0.0f, 0.0f, -1.0f});
        s.caster = {c, u, cross(n, u)};
        s.sensor = {-3.9f, -3.6f};
        s.sensor_size = 7.2f;
        return s;
    }

    // The sphere scene of s1.cpp: the light faces down onto the floor through the sphere, whose
    // shadow lies within 1.31 of the axis, inside the sensor.
    static S1 shadow() {
        S1 s;
        s.light = {{0.0f, 0.0f, 2.0f}, {0.0f, 0.5f, 0.0f}, {0.5f, 0.0f, 0.0f}};
        s.has_sphere = true;
        s.centre = {0.0f, 0.0f, 1.0f};
        s.radius = 0.3f;
        s.sensor = {-1.4f, -1.4f};
        s.sensor_size = 2.8f;
        return s;
    }

    // The scene of C3. Path tracing carries 20-80% of the hybrid's caustic only where
    // pl <= pb / 4 <= 1 / (4 pi), pb being the floor's cosine pdf (W_l >= 0.2, CK20 eqs. 8-9),
    // which needs a light this close and wide. The light stands upright beside the caster, which
    // is tilted 45 degrees down toward it. The sensor holds the caustic down to 1e-4 of its peak.
    static S1 c3() {
        S1 s;
        s.light = {{-0.25f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.95f}};
        s.has_caster = true;
        Vec3f const u{0.0f, 0.3f, 0.0f};
        s.caster = {{0.0f, 0.0f, 0.5f}, u, cross(normalize(Vec3f{-1.0f, 0.0f, -1.0f}), u)};
        s.phong.e = 20.0f;
        s.sensor = {-5.0f, -5.0f};
        s.sensor_size = 10.0f;
        return s;
    }

    // The scene of C2. As in C3, the light is close and wide: 0.15 above the sphere, facing down
    // through it. The sensor holds the caustic down to 1e-4 of its peak.
    static S1 c2() {
        S1 s;
        s.light = {{0.0f, 0.0f, 0.85f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        s.has_sphere = true;
        s.centre = {0.0f, 0.0f, 0.4f};
        s.radius = 0.3f;
        s.sensor = {-5.0f, -5.0f};
        s.sensor_size = 10.0f;
        return s;
    }

    // The fog scene: the light, beside the box, faces up into the caster, which reflects the
    // light's centre down onto the box's centre. Photons cross the box about 45 degrees off z,
    // the sensor's axis, where HG toward the sensor and away from it differ threefold. The sensor
    // extends 0.1 past the box on each side. sigma_t and the albedo differ per channel and from 1.
    static S1 fog() {
        S1 s;
        s.light = {{3.0f, 0.0f, 0.5f}, {0.3f, 0.0f, 0.0f}, {0.0f, 0.3f, 0.0f}};
        s.has_caster = true;
        s.caster = {{1.5f, 0.0f, 2.0f}, {0.0f, 0.6f, 0.0f}, {0.6f, 0.0f, 0.0f}};
        s.has_medium = true;
        s.lo = {-0.75f, -0.75f, 0.1f};
        s.hi = {0.75f, 0.75f, 0.9f};
        s.medium = {{0.9f, 0.5f, 1.4f}, {1.3f, 0.8f, 1.7f}, 0.3f};
        s.sensor = {-0.85f, -0.85f};
        s.sensor_size = 1.7f;
        s.beam_radius = s.pixel_radius();
        return s;
    }

    // The radius of the sphere's shadow cast from the light's centre, directly above it: where
    // the tangent cone meets the floor (our derivation, tested in test_s1.cpp).
    float shadow_radius() const {
        return light.c.z * std::tan(std::asin(radius / (light.c.z - centre.z)));
    }
};

inline Vec3f transmittance(Vec3f sigma, float t) {
    return {std::exp(-sigma.x * t), std::exp(-sigma.y * t), std::exp(-sigma.z * t)};
}

// The end of a walk in the fog: a beam across the medium up to the next hit, and a point at the
// first scatter event [Sik25 4.2] or, with `collisions`, at the first collision. Free flight
// uses channel 0's coefficients, and the flux carries the other channels' Tr_c / Tr_0 (pbrt-v4
// VolPathIntegrator). The point's flux is divided by channel 0's sigma_s, or sigma_t with
// `collisions` (docs/reference/conventions.md, Volume photons).
template <class Out>
void walk_medium(S1 const& s, Vec3f o, Vec3f d, S1::Hit const& hit, Vec3f beta, Rng& rng, Out& out,
                 Beams::Block* beams) {
    auto [t0, t1] = s.in_medium(o, d);
    if (hit.part != S1::Part::None)
        t1 = std::min(t1, hit.t);
    if (!(t0 < t1))
        return;
    csk::HgMedium const& m = s.medium;
    if (beams)
        beams->push({o + d * t0, o + d * t1, s.beam_radius}, {beta, m.sigma_t});
    float const t = -std::log(1.0f - rng.uniform()) / m.sigma_t.x;
    if (!(t < t1 - t0) || !(s.collisions || rng.uniform() < m.sigma_s.x / m.sigma_t.x))
        return;
    Vec3f const ratio = transmittance(m.sigma_t - Vec3f(m.sigma_t.x), t);
    out.push({o + d * (t0 + t)},
             {-d, beta * ratio / (s.collisions ? m.sigma_t.x : m.sigma_s.x), csk::kNone, 0.0f});
}

// S1's photon walk from light point o at time u. The photon is stored into out at the first
// floor hit after one or more casters, or in the medium (walk_medium), with beams into `beams`.
// The record's light_pdf is pl at the first caster [CK20 eqs. 8-9]: the light's pdf there, or
// the Phong pdf of a camera path toward the light if that is smaller.
template <class Out>
void walk_photon(S1 const& s, Vec3f o, Vec3f d, Vec3f beta, float u, Rng& rng, Out& out,
                 Beams::Block* beams = nullptr) {
    S1::Part from = S1::Part::Light;
    float light_pdf = 0.0f;
    for (int casters = 0; casters < kMaxBounces; ++casters) {
        S1::Hit const h = s.intersect(o, d, from, u);
        if (casters > 0 && s.has_medium)
            return walk_medium(s, o, d, h, beta, rng, out, beams);
        // h is below 1, for the build to set, if the path met something moving: here the light
        // (CSKPhotonTime).
        if (h.part == S1::Part::Floor && casters > 0)
            out.push({o + d * h.t}, {-d, beta, csk::kNone, light_pdf},
                     {u, s.velocity == Vec3f(0.0f) ? 1.0f : 0.0f});
        bool const caster = h.part == S1::Part::Caster && h.front;
        if (!caster && h.part != S1::Part::Sphere)
            return;
        Vec3f const p = o + d * h.t;
        if (casters == 0)
            light_pdf = s.light_at(u).pdf(p, o);
        if (!caster) { // the sphere: straight through
            o = o + d * h.exit;
            from = S1::Part::Sphere;
            continue;
        }
        Vec3f const n = s.caster.normal();
        Vec3f const wi = s.phong.sample(-d, n, {rng.uniform(), rng.uniform()});
        float const fc = s.phong.f(-d, wi, n) * dot(wi, n);
        if (!(fc > 0.0f))
            return;
        float const pdf = s.phong.pdf(-d, wi, n); // also the camera's: cos a is symmetric
        if (casters == 0)
            light_pdf = csk::mis::pl(light_pdf, pdf, false);
        // The Phong lobe is reciprocal, so its adjoint BSDF is the BSDF itself.
        Vec3f const scattered = beta * (fc / pdf);
        float const q = csk::roulette_survival(max_component(beta), max_component(scattered));
        if (!(rng.uniform() < q))
            return;
        beta = scattered / q;
        o = p;
        d = wi;
        from = S1::Part::Caster;
    }
}

// Traces n photons of S1 [Jen01c 2.1.1], numbered from `first` in the seed's stream, each at a
// uniform time. The light emits from a uniform point in a cosine-weighted direction (pbrt-v4
// DiffuseAreaLight::SampleLe), so a photon carries pi A Le / (density n). Beams go into `beams`
// if given.
inline Pass trace(csk::Device const& dev, csk::guide::GuideView const& g, S1 const& s, uint32_t n,
                  uint32_t seed, Beams const* beams = nullptr, uint32_t first = 0) {
    csk::DepositsDesc desc;
    desc.timed = s.timed;
    Pass pass(dev, desc);
    uint32_t const block = 4096;
    parallel_for((n + block - 1) / block, [&](uint32_t b) {
        Pass::Block out = pass.block(b);
        std::optional<Beams::Block> beam_out;
        if (beams)
            beam_out.emplace(beams->block(b));
        for (uint32_t i = b * block; i < std::min(n, (b + 1) * block); ++i) {
            Rng rng(seed, 1, first + i);
            Vec2f const u_point{rng.uniform(), rng.uniform()};
            Vec2f const u_dir{rng.uniform(), rng.uniform()};
            csk::guide::Sample const l = csk::guide::sample(g, u_point, u_dir);
            if (!l)
                continue;
            float const u = rng.uniform();
            Quad const light = s.light_at(u);
            Vec3f const flux =
                s.le * (csk::pi<float> * light.area() / (l.density * static_cast<float>(n)));
            walk_photon(s, light.point(l.u_point), sample_cosine(light.normal(), l.u_dir), flux, u,
                        rng, out, beam_out ? &*beam_out : nullptr);
        }
    });
    return pass;
}

// trace with a power guide for the light. An empty pass if the guide's build failed.
inline Pass trace(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed,
                  Beams const* beams = nullptr, uint32_t first = 0) {
    csk::Guide const guide =
        power_guide(dev, csk::pi<float> * s.light.area() * max_component(s.le));
    return guide ? trace(dev, guide.view(), s, n, seed, beams, first) : Pass();
}

// A photon map of n photons of S1 with the default radius. Empty (false) if a build failed.
inline csk::PhotonMap photon_map(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed) {
    Pass const pass = trace(dev, s, n, seed);
    csk::PhotonMap map(dev);
    if (pass && map.build(pass, csk::Radius::knn()))
        return map;
    return {};
}

} // namespace cskref

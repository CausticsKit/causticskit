// S1 (plan-m4 6.1): a Lambertian floor at z = 0 under a one-sided quad light, with a
// modified-Phong caster or an IOR-1 sphere between them, or a medium box. The light and the
// caster may translate rigidly over the shutter, time u in [0, 1). A sensor images the floor;
// the photon walk deposits the caustic on it, or in the medium.
#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "common.h"

namespace cskref {

using csk::Vec2f;
using Beams = csk::BeamDeposits<csk::RgbBeam>;

// A rectangle: its centre and half edges, at right angles; its normal is u x v.
struct Quad {
    Vec3f c, u, v;

    Vec3f normal() const { return normalize(cross(u, v)); }
    float area() const { return 4.0f * csk::length(u) * csk::length(v); }
    Vec3f point(Vec2f s) const { return c + u * (2.0f * s.x - 1.0f) + v * (2.0f * s.y - 1.0f); }
    // The solid-angle pdf at p of sampling y by point(s), s uniform (pbrt-v4 Triangle::PDF's
    // d^2 / (|cos| A)).
    float pdf(Vec3f p, Vec3f y) const {
        Vec3f const w = y - p;
        float const d2 = dot(w, w);
        return d2 * std::sqrt(d2) / (std::abs(dot(w, normal())) * area());
    }
    // The t > 0 where o + t d crosses it, else 0.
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

// A BSDF's f, its sampling pdf over the sphere, and its sample, for wo and wi pointing away
// from a vertex of normal n.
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

// The modified Phong lobe (Lawrence's notes, after Lafortune & Willems 1994; e is their n):
// f = ks (e + 2) / (2 pi) cos^e a, a the angle between wi and wo's mirror direction (p. 1),
// sampled by its pdf (e + 1) / (2 pi) cos^e a (p. 4). A sample below the surface carries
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
        bool front = false; // the light's or the caster's side its normal faces
        float exit = 0.0f;  // the sphere's far side
    };
    static constexpr int kRes = 128; // the sensor's pixels a side

    Quad light;
    Vec3f le{1.0f}; // the light's radiance, on its front
    bool has_caster = false, has_sphere = false;
    Quad caster{};
    Phong phong{0.9f, 50.0f};
    Vec3f centre{}; // the sphere's, which passes rays straight through (IOR 1)
    float radius = 0.0f;
    Vec3f velocity{}; // the light's and the caster's
    // C5's (plan-m4 6.4): the sensor moves with them, and deposits carry their times.
    bool tracking = false, timed = false;
    Lambert floor{0.5f};
    Vec2f sensor{};      // the floor square the sensor sees: its lowest corner
    float sensor_size{}; // and its edge
    // The fog's: a homogeneous HG medium filling [lo, hi], its points stored at scatter events
    // or, with `collisions`, at first collisions, its beams of radius beam_radius (walk_medium).
    bool has_medium = false, collisions = false;
    Vec3f lo{}, hi{};
    csk::HgMedium medium{};
    float beam_radius = 0.0f;

    Quad light_at(float u) const { return {light.c + velocity * u, light.u, light.v}; }
    Quad caster_at(float u) const { return {caster.c + velocity * u, caster.u, caster.v}; }

    // The nearest part along o + t d, d unit, other than `from`, which the ray leaves.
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

    // Pixel p's floor point at s, uniform in [0, 1)^2 over the pixel; rows bottom to top.
    Vec3f pixel(uint32_t p, Vec2f s) const {
        float const w = sensor_size / kRes;
        return {sensor.x + (static_cast<float>(p % kRes) + s.x) * w,
                sensor.y + (static_cast<float>(p / kRes) + s.y) * w, 0.0f};
    }
    float pixel_radius() const { return sensor_size / (2.0f * kRes); } // half a pixel's edge

    // The part [t0, t1] of o + t d, t >= 0, in the medium's box, none where t0 > t1 (pbrt-v4
    // Bounds3::IntersectP; its compares drop a NaN, 0 / 0).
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

    // s1's caustic (s1.cpp): a light below and beside the caster faces up into it, away from
    // the floor, and the caster mirrors its centre onto the floor below. The sensor holds the
    // caustic, still or moving 0.5 along x, down to 1e-4 of its peak (plan-m4 7).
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

    // s1's sphere (s1.cpp): the light faces down onto the floor through it, whose shadow lies
    // within 1.31 of the axis, inside the sensor (plan-m4 7).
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

    // C3's (plan-m4 6.3). Path tracing carries 20-80% of the hybrid's caustic only where
    // pl <= pb / 4 <= 1 / (4 pi), pb the floor's cosine pdf (W_l >= 0.2, CK20 eqs. 8-9): a
    // light this close and wide. It stands upright 0.25 beside the caster's centre, facing the
    // caster, which is tilted 45 degrees down toward it. The sensor holds the caustic down to
    // 1e-4 of its peak (plan-m4 7).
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

    // C2's (plan-m4 6.3): as C3's, a light so close and wide that path tracing carries 20-80%
    // of the caustic in the sphere's shadow, 0.15 above the sphere and facing down through it.
    // The sensor holds that caustic down to 1e-4 of its peak (plan-m4 7).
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

    // The fog's (plan-m4 6.5): the light, beside the box, faces up into the caster, which faces
    // down and mirrors the light's centre onto the box's. Photons cross the box about 45 degrees
    // off z, the axis the sensor looks up along from the floor, where HG's two sides differ
    // threefold. The sensor passes the box by 0.1 a side. sigma_t and the albedo differ per
    // channel and from 1; the optical depth along z is about 1.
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

    // The radius of the sphere's shadow from the light's centre right above it: where the
    // cone from there tangent to the sphere meets the floor (our derivation; test_s1.cpp
    // SphereShadowRadius).
    float shadow_radius() const {
        return light.c.z * std::tan(std::asin(radius / (light.c.z - centre.z)));
    }
};

// exp(-sigma t) a channel.
inline Vec3f transmittance(Vec3f sigma, float t) {
    return {std::exp(-sigma.x * t), std::exp(-sigma.y * t), std::exp(-sigma.z * t)};
}

// The walk's end in the fog (plan-m4 6.5), up to the next part hit: a beam across the medium,
// and a point at its first scatter event [Sik25 4.2] or, with `collisions`, first collision.
// Free flight and the scatter choice take channel 0's coefficients, the others' Tr_c / Tr_0
// riding in the flux (pbrt-v4 VolPathIntegrator, SampleExponential). The point holds Phi / c,
// c the channel-0 density it was stored at (conventions.md, Volume points).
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

// S1's photon walk, s0.h's walk_photon with the Phong lobe and the sphere: from light point o
// at time u, stored into out (a Pass::Block or any sink with its push) at the first floor hit
// after one or more casters, or in the medium (walk_medium), its beams into `beams`. Its
// light_pdf is CK20 7.1's pl at the first caster, the camera path's last vertex: the light's
// pdf there, or the camera's Phong pdf toward the light where smaller (eqs. 8-9).
template <class Out>
void walk_photon(S1 const& s, Vec3f o, Vec3f d, Vec3f beta, float u, Rng& rng, Out& out,
                 Beams::Block* beams = nullptr) {
    S1::Part from = S1::Part::Light;
    float light_pdf = 0.0f;
    for (int casters = 0; casters < kMaxBounces; ++casters) {
        S1::Hit const h = s.intersect(o, d, from, u);
        if (casters > 0 && s.has_medium)
            return walk_medium(s, o, d, h, beta, rng, out, beams);
        // h < 1, for the build to set, where the path met something moving: here the light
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
        float const pdf = s.phong.pdf(-d, wi, n); // the camera's too: cos a is symmetric
        if (casters == 0)
            light_pdf = csk::mis::pl(light_pdf, pdf, false);
        // A photon scatters by the adjoint BSDF; Phong's is itself (p. 4's reciprocity).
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

// n photons of S1 [Jen01c 2.1.1], the seed's from photon `first` on, each at its own uniform
// time, which a timed pass keeps: the guide picks the light, which emits from a uniform point a
// cosine-weighted direction (pbrt-v4 DiffuseAreaLight SampleLe), so a photon carries pi A Le
// over its chance and n. A medium's beams go into `beams` where given.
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
            csk::guide::Sample const l = csk::guide::sample(g, i, u_point, u_dir);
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

// trace under the light's power guide; an empty pass if the guide's build failed.
inline Pass trace(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed,
                  Beams const* beams = nullptr, uint32_t first = 0) {
    csk::Guide const guide =
        power_guide(dev, csk::pi<float> * s.light.area() * max_component(s.le));
    return guide ? trace(dev, guide.view(), s, n, seed, beams, first) : Pass();
}

// S1's photon map of n photons at `seed`, with the library's default radius; empty (false)
// if a build failed.
inline csk::PhotonMap photon_map(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed) {
    Pass const pass = trace(dev, s, n, seed);
    csk::PhotonMap map(dev);
    if (pass && map.build(pass, csk::Radius::knn()))
        return map;
    return {};
}

} // namespace cskref

// S1's path tracer (plan-m4 6.1): pbrt-v4's PathIntegrator::Li and SampleLd
// (cpu/integrators.cpp), next-event estimation and BSDF sampling under the power heuristic,
// restricted to the one light-transport component a check compares, and the fog's medium
// vertex. It needs no roulette: a component's paths end within 16 casters.
#pragma once

#include <vector>

#include "s1.h"

namespace ocref {

enum class Component {
    Direct,  // sensor, floor, light
    Caustic, // sensor, floor, one or more casters, light
};

// How a light is reached from the vertex before it: by both techniques under the power
// heuristic (pbrt-v4 PowerHeuristic, one sample each), or by one alone.
enum class Strategy { Mis, Light, Bsdf };

// Technique `own`'s weight, its pdf a against the other's b.
inline float mis_weight(Strategy st, Strategy own, float a, float b) {
    return st == Strategy::Mis ? a * a / (a * a + b * b) : st == own ? 1.0f : 0.0f;
}

// Next-event estimation at vertex p of part `at` (SampleLd): a uniform point of the light at
// time u, Le f cos / pl under technique Light's weight; 0 where the light is hidden or shows
// its back.
template <class Bsdf>
Vec3f sample_ld(S1 const& s, Bsdf const& bsdf, Vec3f p, Vec3f n, Vec3f wo, S1::Part at, float u,
                Strategy st, Rng& rng) {
    Quad const light = s.light_at(u);
    Vec3f const y = light.point({rng.uniform(), rng.uniform()}), wi = normalize(y - p);
    if (S1::Hit const h = s.intersect(p, wi, at, u); !(h.part == S1::Part::Light && h.front))
        return {};
    float const pl = light.pdf(p, y);
    float const w = mis_weight(st, Strategy::Light, pl, bsdf.pdf(wo, wi, n));
    return s.le * (bsdf.f(wo, wi, n) * dot(wi, n) / pl * w);
}

// Component c's radiance leaving floor point x at time u.
inline Vec3f trace_path(S1 const& s, Vec3f x, float u, Component c, Strategy st, Rng& rng) {
    Quad const light = s.light_at(u);
    Vec3f L{}, beta{1.0f}, o, d;
    S1::Part from = S1::Part::None;
    int casters = 0;
    float pb = 0.0f;    // the last BSDF sample's pdf
    bool delta = false; // a delta vertex since that sample
    // Whether a light reached now is c's.
    auto const lit = [&] { return (casters == 0) == (c == Component::Direct); };
    // Vertex p of part `at`: next-event estimation (SampleLd), then the BSDF's sample, the
    // next ray; false if it carries nothing.
    auto const scatter = [&](auto const& bsdf, Vec3f p, Vec3f n, Vec3f wo, S1::Part at) {
        if (lit() && st != Strategy::Bsdf)
            L = L + beta * sample_ld(s, bsdf, p, n, wo, at, u, st, rng);
        Vec3f const wi = bsdf.sample(wo, n, {rng.uniform(), rng.uniform()});
        float const fc = bsdf.f(wo, wi, n) * dot(wi, n);
        if (!(fc > 0.0f))
            return false;
        pb = bsdf.pdf(wo, wi, n);
        beta = beta * (fc / pb);
        o = p;
        d = wi;
        from = at;
        delta = false;
        return true;
    };

    Vec3f const up{0.0f, 0.0f, 1.0f};
    if (!scatter(s.floor, x, up, up, S1::Part::Floor))
        return L;
    while (casters < 16) {
        S1::Hit const h = s.intersect(o, d, from, u);
        if (h.part == S1::Part::Light) {
            if (h.front && lit()) { // after a delta vertex only BSDF sampling finds it
                float const pl = light.pdf(o, o + d * h.t);
                L = L + beta * s.le * (delta ? 1.0f : mis_weight(st, Strategy::Bsdf, pb, pl));
            }
            return L;
        }
        bool const caster = h.part == S1::Part::Caster && h.front;
        if (c == Component::Direct || !(caster || h.part == S1::Part::Sphere))
            return L; // the floor's second vertex, a back face or nothing
        ++casters;
        if (caster) {
            if (!scatter(s.phong, o + d * h.t, s.caster.normal(), -d, S1::Part::Caster))
                return L;
        } else { // straight through
            o = o + d * h.exit;
            from = S1::Part::Sphere;
            delta = true;
        }
    }
    return L;
}

// The fog's medium vertex (LGV): the radiance the medium at x scatters toward -d, per
// sigma_s. A direction uniform in the cone toward the caster's bounding sphere (pbrt-v4
// SampleUniformCone, UniformConePDF) is weighted HG over its pdf and the transmittance to the
// box's exit; the caster reflects the light by NEE alone, unbiased as Phong is finite.
inline Vec3f in_scatter(S1 const& s, Vec3f x, Vec3f d, Rng& rng) {
    Vec3f const axis = s.caster.c - x;
    float const l2 = dot(axis, axis);
    float const cos_max =
        std::sqrt(1.0f - (dot(s.caster.u, s.caster.u) + dot(s.caster.v, s.caster.v)) / l2);
    float const u0 = rng.uniform(), phi = 2.0f * oc::pi<float> * rng.uniform();
    float const ct = (1.0f - u0) + u0 * cos_max, st = std::sqrt(std::max(0.0f, 1.0f - ct * ct));
    Vec3f const w =
        oc::Frame(axis / std::sqrt(l2)).to_world({st * std::cos(phi), st * std::sin(phi), ct});
    S1::Hit const h = s.intersect(x, w, S1::Part::None, 0.0f);
    if (!(h.part == S1::Part::Caster && h.front))
        return {};
    float const phase = oc::hg_phase(s.medium.g, w, -d) * 2.0f * oc::pi<float> * (1.0f - cos_max);
    return transmittance(s.medium.sigma_t, s.in_medium(x, w).second) * phase *
           sample_ld(s, s.phong, x + w * h.t, s.caster.normal(), -w, S1::Part::Caster, 0.0f,
                     Strategy::Light, rng);
}

// Component c's image: spp samples a pixel, each at a uniform point of the pixel and a
// uniform time.
inline std::vector<Vec3f> pt_image(S1 const& s, Component c, Strategy st, uint32_t spp,
                                   uint32_t seed) {
    std::vector<Vec3f> img(S1::kRes * S1::kRes);
    parallel_for(static_cast<uint32_t>(img.size()), [&](uint32_t p) {
        Vec3f sum{};
        for (uint32_t k = 0; k < spp; ++k) {
            Rng rng(seed, 0, p * spp + k);
            Vec3f const x = s.pixel(p, {rng.uniform(), rng.uniform()});
            sum = sum + trace_path(s, x, rng.uniform(), c, st, rng);
        }
        img[p] = sum / static_cast<float>(spp);
    });
    return img;
}

} // namespace ocref

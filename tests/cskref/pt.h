// The path tracer of S1, the area-light scene (s1.h): next-event estimation and BSDF sampling
// under the power heuristic (pbrt-v4 PathIntegrator::Li), restricted to the transport components
// a check compares. No roulette: paths end within kMaxBounces casters. Given a photon map it is
// the hybrid.
#pragma once

#include <vector>

#include "s1.h"

namespace cskref {

enum class Component {
    Direct,  // sensor, floor, light
    Caustic, // sensor, floor, one or more casters, light
    All,     // both
};

// How the light is reached: by both techniques under the power heuristic, or by one alone.
enum class Strategy { Mis, Light, Bsdf };

// The weight of technique `own`, whose pdf is a, against the other technique's pdf b (pbrt-v4
// PowerHeuristic).
inline float mis_weight(Strategy st, Strategy own, float a, float b) {
    return st == Strategy::Mis ? a * a / (a * a + b * b) : st == own ? 1.0f : 0.0f;
}

// Next-event estimation at vertex p on part `at`, for a uniform point on the light at time u:
// Le f cos / pl times the MIS weight and w_l(pl, pf), where pf is the BSDF's pdf toward the
// point. 0 if the light is hidden or shows its back.
template <class Bsdf, class Wl>
Vec3f sample_ld(S1 const& s, Bsdf const& bsdf, Vec3f p, Vec3f n, Vec3f wo, S1::Part at, float u,
                Strategy st, Rng& rng, Wl const& w_l) {
    Quad const light = s.light_at(u);
    Vec3f const y = light.point({rng.uniform(), rng.uniform()}), wi = normalize(y - p);
    if (S1::Hit const h = s.intersect(p, wi, at, u); !(h.part == S1::Part::Light && h.front))
        return {};
    float const pl = light.pdf(p, y), pf = bsdf.pdf(wo, wi, n);
    float const w = mis_weight(st, Strategy::Light, pl, pf) * w_l(pl, pf);
    return s.le * (bsdf.f(wo, wi, n) * dot(wi, n) / pl * w);
}

// The hybrid's photon map of the caustic component. r clips each lookup to the pixel's
// footprint [CK20 6.1].
struct Photons {
    MapView view;
    float r;
};

// The radiance of component c leaving floor point x at time u. With photons this is the hybrid
// [CK20 7.1]: a photon picked at the floor is weighted W_p, and light reached through casters
// is weighted W_l. `part` accumulates the photons' radiance.
inline Vec3f trace_path(S1 const& s, Vec3f x, float u, Component c, Strategy st, Rng& rng,
                        Photons const* photons = nullptr, Vec3f* part = nullptr) {
    Quad const light = s.light_at(u);
    Vec3f L{}, beta{1.0f}, o, d;
    S1::Part from = S1::Part::None;
    int casters = 0;
    float pb = 0.0f;    // the last BSDF sample's pdf
    bool delta = false; // a delta vertex since that sample
    csk::mis::Chain chain;
    // Whether light reached now belongs to component c.
    auto const lit = [&] {
        return c == Component::All || (casters == 0) == (c == Component::Direct);
    };
    // W_l for the light. bsdf_pdf is the last vertex's pdf toward the light.
    auto const w_l = [&](float light_pdf, float bsdf_pdf, bool bsdf_delta = false) {
        return photons && csk::mis::lit(chain, kMaxBounces)
                   ? csk::mis::light_weight(chain.pb, csk::mis::pl(light_pdf, bsdf_pdf, bsdf_delta))
                   : 1.0f;
    };
    // At vertex p on part `at`: next-event estimation, then a BSDF sample for the next ray.
    // False if the sample carries nothing.
    auto const scatter = [&](auto const& bsdf, Vec3f p, Vec3f n, Vec3f wo, S1::Part at) {
        if (lit() && st != Strategy::Bsdf)
            L = L + beta * sample_ld(s, bsdf, p, n, wo, at, u, st, rng, w_l);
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
    if (photons) { // the radiance estimate [Jen01c eq. 2.8] from one picked photon
        MapView const& m = photons->view;
        if (csk::Picked const k =
                csk::pick(m, {x, rng.uniform(), photons->r, u}, csk::Kernel::Uniform,
                          csk::FluxLuminance<csk::RgbPhoton>{m, kRec709})) {
            csk::RgbPhoton const& ph = m[k.index];
            float const w = csk::mis::photon_weight(s.floor.pdf(up, ph.dir, up), ph.light_pdf);
            Vec3f const lp = ph.flux * (k.scale * s.floor.f(up, ph.dir, up) * w);
            L = L + lp;
            if (part)
                *part = *part + lp;
        }
    }
    if (!scatter(s.floor, x, up, up, S1::Part::Floor))
        return L;
    chain = csk::mis::receiver(pb, true, false);
    while (casters < kMaxBounces) {
        S1::Hit const h = s.intersect(o, d, from, u);
        if (h.part == S1::Part::Light) {
            if (h.front && lit()) { // after a delta vertex only BSDF sampling finds the light
                float const pl = light.pdf(o, o + d * h.t);
                float const w = delta ? 1.0f : mis_weight(st, Strategy::Bsdf, pb, pl);
                L = L + beta * s.le * (w * w_l(pl, pb, delta));
            }
            return L;
        }
        bool const caster = h.part == S1::Part::Caster && h.front;
        if (c == Component::Direct || !(caster || h.part == S1::Part::Sphere))
            return L; // the floor again, a back face or a miss
        ++casters;
        chain = csk::mis::through(chain);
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

// The radiance that the fog at x scatters toward -d, per unit sigma_s. Samples a direction
// uniformly in the cone toward the caster's bounding sphere (pbrt-v4 SampleUniformCone), then
// the light from the caster by next-event estimation alone, which is unbiased because the Phong
// lobe is finite.
inline Vec3f in_scatter(S1 const& s, Vec3f x, Vec3f d, Rng& rng) {
    Vec3f const axis = s.caster.c - x;
    float const l2 = dot(axis, axis);
    float const cos_max =
        std::sqrt(1.0f - (dot(s.caster.u, s.caster.u) + dot(s.caster.v, s.caster.v)) / l2);
    float const u0 = rng.uniform(), phi = 2.0f * csk::pi<float> * rng.uniform();
    float const ct = (1.0f - u0) + u0 * cos_max, st = std::sqrt(std::max(0.0f, 1.0f - ct * ct));
    Vec3f const w =
        csk::Frame(axis / std::sqrt(l2)).to_world({st * std::cos(phi), st * std::sin(phi), ct});
    S1::Hit const h = s.intersect(x, w, S1::Part::None, 0.0f);
    if (!(h.part == S1::Part::Caster && h.front))
        return {};
    float const phase = csk::hg_phase(s.medium.g, w, -d) * 2.0f * csk::pi<float> * (1.0f - cos_max);
    return transmittance(s.medium.sigma_t, s.in_medium(x, w).second) * phase *
           sample_ld(s, s.phong, x + w * h.t, s.caster.normal(), -w, S1::Part::Caster, 0.0f,
                     Strategy::Light, rng, [](float, float) { return 1.0f; });
}

// The image of component c at spp samples per pixel, each at a uniform point in the pixel and
// a uniform time. A tracking sensor moves with the light. With photons this is the hybrid's
// image, and `part` receives the photons' share.
inline std::vector<Vec3f> pt_image(S1 const& s, Component c, Strategy st, uint32_t spp,
                                   uint32_t seed, Photons const* photons = nullptr,
                                   std::vector<Vec3f>* part = nullptr) {
    std::vector<Vec3f> img(S1::kRes * S1::kRes);
    if (part)
        part->assign(img.size(), Vec3f{});
    parallel_for(static_cast<uint32_t>(img.size()), [&](uint32_t p) {
        Vec3f sum{}, from_photons{};
        for (uint32_t k = 0; k < spp; ++k) {
            Rng rng(seed, 0, p * spp + k);
            Vec3f const x = s.pixel(p, {rng.uniform(), rng.uniform()});
            float const u = rng.uniform();
            sum = sum + trace_path(s, s.tracking ? x + s.velocity * u : x, u, c, st, rng, photons,
                                   &from_photons);
        }
        img[p] = sum / static_cast<float>(spp);
        if (part)
            (*part)[p] = from_photons / static_cast<float>(spp);
    });
    return img;
}

} // namespace cskref

// S0, C1's scene (PLAN.md 9): a point light under a tilted rectangular mirror, above a
// diffuse floor at z = 0, with the exact irradiance of the mirror's caustic on the floor; and
// what every S0 mode shares: the floor's pixels, the photon walk, the emission, the lookup, the
// progressive passes, and C1's points and judgment.
#pragma once

#include <algorithm>
#include <cmath>

#include "common.h"

namespace cskref {

using csk::Vec2f;

enum class Surface { None, Mirror, Floor };

struct Hit {
    Surface surface = Surface::None;
    float t = 0.0f;
};

struct Scene {
    Vec3f light{0.0f, 0.0f, 1.0f};
    float intensity = 1.0f; // W/sr in every direction
    // The mirror: its centre and half edges, tilted by 10 degrees about y, and its reflectance.
    Vec3f centre{0.0f, 0.0f, 1.25f};
    Vec3f u{0.5f * std::cos(csk::pi<float> / 18.0f), 0.0f, 0.5f * std::sin(csk::pi<float> / 18.0f)};
    Vec3f v{0.0f, 0.5f, 0.0f};
    float reflectance = 0.9f;
    float albedo = 0.5f; // the floor's, Lambertian
    Vec3f normal = normalize(cross(u, v));
    // A plane mirror reflects the light's rays as if they left its image, the light mirrored
    // in the mirror's plane, weighted by the reflectance (the image method: Allen & Berkley
    // 1979 sec. I.A, eq. 10).
    Vec3f image = light - normal * (2.0f * dot(light - centre, normal));

    float power() const { return 4.0f * csk::pi<float> * intensity; }

    // Whether p, in the mirror's plane, lies on the mirror.
    bool on_mirror(Vec3f p) const {
        Vec3f const q = p - centre;
        return std::abs(dot(q, u)) <= dot(u, u) && std::abs(dot(q, v)) <= dot(v, v);
    }

    // The nearest surface along o + t d, t > 0, other than `from`, which the ray leaves.
    Hit intersect(Vec3f o, Vec3f d, Surface from) const {
        Hit h;
        if (from != Surface::Floor && d.z < 0.0f)
            h = {Surface::Floor, -o.z / d.z};
        float const t = dot(centre - o, normal) / dot(d, normal);
        if (from != Surface::Mirror && t > 0.0f && (h.surface == Surface::None || t < h.t) &&
            on_mirror(o + d * t))
            h = {Surface::Mirror, t};
        return h;
    }

    // The caustic's irradiance at x on the floor: R I cos / d^2 from the image where the line
    // between them crosses the mirror, else 0.
    float irradiance(Vec3f x) const {
        Vec3f const d = x - image;
        float const t = dot(centre - image, normal) / dot(d, normal);
        if (!(t > 0.0f && t < 1.0f) || !on_mirror(image + d * t))
            return 0.0f;
        float const d2 = dot(d, d);
        return reflectance * intensity * (-d.z / std::sqrt(d2)) / d2;
    }
};

// The floor seen from above, orthographically: 8 x 8 about the caustic, pixel (i, j) at
// column i and row j from the bottom.
inline constexpr int kRes = 256;
inline std::vector<Vec3f> pixels() {
    std::vector<Vec3f> x;
    for (int j = 0; j < kRes; ++j)
        for (int i = 0; i < kRes; ++i)
            x.push_back(Vec3f{-2.5f, -4.0f, 0.0f} +
                        Vec3f{static_cast<float>(i) + 0.5f, static_cast<float>(j) + 0.5f, 0.0f} *
                            (8.0f / kRes));
    return x;
}

// The photon walk, to be copied (PLAN.md 4.5). A photon bounces off specular surfaces and
// is stored at the first diffuse one it reaches after one or more: the caustic map's LS+D
// paths [Jen01c 2.1.5], which the host's path tracer then leaves to the map (PLAN.md 4.6).
// beta is the photon's flux and cell its guide cell; at most kMaxBounces bounces. out takes
// the deposit as a Pass::Block does.
template <class Out>
inline void walk_photon(Scene const& s, Vec3f o, Vec3f d, Vec3f beta, uint32_t cell, Rng& rng,
                        Out& out) {
    Surface from = Surface::None;
    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit const h = s.intersect(o, d, from);
        Vec3f const p = o + d * h.t;
        if (h.surface == Surface::None)
            return;
        if (h.surface == Surface::Floor) { // diffuse
            if (bounce > 0)
                out.push({p}, {-d, beta, cell});
            return;
        }
        // The mirror: wi is d reflected about the shading normal ns, as BSDFs sample in the shading
        // frame (pbrt-v4 ConductorBxDF), f cos / pdf the reflectance. A photon scatters by the
        // adjoint BSDF [Vea97 3.7.6]: with ns other than ng it takes csk::adjoint_shading_factor,
        // and through a refraction csk::adjoint_refraction_scale.
        Vec3f const ng = s.normal, ns = ng;
        Vec3f const wi = d - ns * (2.0f * dot(d, ns));
        Vec3f const scattered =
            beta * (s.reflectance * csk::adjoint_shading_factor(-d, wi, ng, ns));
        // Constant-power roulette [Jen01c 2.1.2]: a survivor keeps its largest channel.
        float const q = csk::roulette_survival(max_component(beta), max_component(scattered));
        if (!(rng.uniform() < q))
            return;
        beta = scattered / q;
        o = p;
        d = wi;
        from = Surface::Mirror;
    }
}

// Photon i of pass k's n [Jen01c 2.1.1], walked into out. Power picks the light, a point
// light emits uniformly over the sphere (pbrt-v4 SampleUniformSphere, pdf 1 / (4 pi)), and a
// photon carries the light's power over its chance and n (eq. 2.1). Pairs aims it at the
// mirror's bounds and scales the intensity [CK20 4.3]; the walk stores only photons whose
// first hit is the mirror, as CK20 4.3 rejects the rest.
template <class Out>
inline void emit(csk::guide::GuideView const& g, Scene const& s, uint32_t n, uint32_t seed,
                 uint32_t k, uint32_t i, Out& out) {
    Rng rng(seed, k, i);
    Vec2f const u_point{rng.uniform(), rng.uniform()};
    Vec2f const u_dir{rng.uniform(), rng.uniform()};
    csk::guide::Sample const l = csk::guide::sample(g, i, u_point, u_dir);
    if (!l)
        return;
    Vec3f d;
    float flux;
    if (g.kind == csk::guide::Kind::Pairs) {
        csk::guide::Aim const a = csk::guide::aim(g, l, s.light);
        d = a.dir;
        flux = s.intensity * a.power_scale / static_cast<float>(n);
    } else {
        float const z = 1.0f - 2.0f * l.u_dir.x;
        float const r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        float const phi = 2.0f * csk::pi<float> * l.u_dir.y;
        d = {r * std::cos(phi), r * std::sin(phi), z};
        flux = s.power() / (l.density * static_cast<float>(n));
    }
    walk_photon(s, s.light, d, Vec3f(flux), l.id, rng, out);
}

// A walk's output that is not a pass: walk_photon calls out.push(deposit, record).
template <class F> struct Sink {
    F push;
};
template <class F> Sink(F) -> Sink<F>;

// Pass k's n photons, in a pass of faults.capacity (0: derived); `offered` counts their
// deposits.
inline Pass trace(csk::Device const& dev, csk::guide::GuideView const& g, Scene const& s,
                  uint32_t n, uint32_t seed, uint32_t k, uint64_t* offered = nullptr) {
    csk::DepositsDesc desc;
    desc.capacity = faults.capacity;
    Pass pass(dev, desc);
    uint32_t const block = 4096;
    uint64_t m = 0;
    for (uint32_t b = 0; b * block < n; ++b) { // blocks may be filled on any threads
        Pass::Block out = pass.block(b);
        Sink counted{[&](csk::Deposit const& d, csk::RgbPhoton const& r) {
            out.push(d, r);
            ++m;
        }};
        for (uint32_t i = b * block; i < std::min(n, (b + 1) * block); ++i)
            emit(g, s, n, seed, k, i, counted);
    }
    if (offered)
        *offered = m;
    return pass;
}

// Progressive photon mapping with one global radius [KZ11 Fig. 13]: pass k traces new photons
// from the guide into a new map whose radius shrinks by KZ11 eq. 15 (alpha = 2/3 [KD13]; 1
// keeps r0), and `lookup(k, view)` reads it. Before pass k >= 1 the guide folds in the credits
// so far (Pairs [CK20 eq. 7]; Power learns nothing). A pass that fails is not counted, as
// PLAN.md 7 has a standalone host do: refused memory, it is traced again, its photons the
// same; past its capacity, with n x capacity / needed photons, needed the deposits it offered.
// Any other failure fails the render.
template <class F>
bool ppm(csk::Device const& dev, csk::Guide& guide, Scene const& s, float r0, float alpha,
         uint32_t passes, uint32_t photons, uint32_t seed, F&& lookup) {
    csk::PhotonMap map(dev);
    uint32_t a = 0; // passes run, failed ones included
    for (uint32_t k = 0; k < passes; ++k) {
        if (k > 0 && !guide.update(k))
            return false;
        for (uint32_t n = photons;;) {
            Refusal const refusal(refused(a++));
            uint64_t needed = 0;
            Pass const pass = trace(dev, guide.view(), s, n, seed, k, &needed);
            if (map.build(pass, csk::Radius::global(r0, alpha, k)))
                break;
            CSKError const e = dev.error();
            if (e != CSK_ERROR_OUT_OF_MEMORY && e != CSK_ERROR_CAPACITY)
                return false;
            ++faults.failed;
            if (e == CSK_ERROR_CAPACITY) {
                n = static_cast<uint32_t>(
                    n * std::min<uint64_t>(static_cast<uint64_t>(pass.capacity()), UINT32_MAX) /
                    needed);
                if (n == 0) // no photon fits: a retry is pointless (PLAN.md 7)
                    return false;
            }
        }
        lookup(k, map.view<csk::RgbPhoton>());
    }
    return true;
}

// Tier 2: a camera vertex's estimate is the passes' average [KZ11 eq. 7]; `done(n, sums, view)`
// sees the sums after n passes and pass n's map.
template <class F>
bool progressive(csk::Device const& dev, csk::Guide& guide, Scene const& s,
                 std::vector<Vec3f> const& xs, float r0, float alpha, uint32_t passes,
                 uint32_t photons, uint32_t seed, F&& done) {
    std::vector<Vec3f> sum(xs.size());
    return ppm(
        dev, guide, s, r0, alpha, passes, photons, seed, [&](uint32_t k, MapView const& view) {
            csk::guide::FeedbackView const feedback = guide.feedback();
            for (std::size_t i = 0; i < xs.size(); ++i)
                sum[i] =
                    sum[i] + radiance(view, s.albedo, xs[i], csk::Kernel::Uniform, 0.0f, feedback);
            done(k + 1, sum, view);
        });
}

// C1 (PLAN.md 9): progressive estimates at points of the mirror's caustic against its exact
// irradiance. With alpha = 2/3 [KD13] the variance and the squared bias of the passes' average
// both fall as N^-2/3 [KZ11 eqs. 14, 19], so the RMSE falls as N^-1/3; with alpha = 1 the
// radius stays r0, the variance falls as 1/N, and the RMSE settles at the kernel's bias. The
// error is relative, its mean square taken over the points and the seeds.
struct C1 {
    static constexpr double r0 = 0.45;
    static constexpr uint32_t passes = 256, photons = 1u << 14;
    std::vector<Vec3f> xs;
    std::vector<double> exact, L, bias; // E, f E, and the uniform kernel's relative bias at r0

    // KZ11's bias grows as r^2 (eq. 5) by a Taylor expansion (App. B) that an edge breaks
    // (sec. 5), so the points' kernels lie inside the caustic, within 1.5 of the foot of the
    // light's image, where it is brightest.
    explicit C1(Scene const& s) {
        double const f = static_cast<double>(s.albedo) / csk::pi<double>; // the floor's BSDF
        auto const at = [](Vec3f x, double r, double turns) { // x + r (cos, sin) of 2 pi turns
            double const phi = 2.0 * csk::pi<double> * turns;
            return x + Vec3f{static_cast<float>(r * std::cos(phi)),
                             static_cast<float>(r * std::sin(phi)), 0.0f};
        };
        Vec3f const foot{s.image.x, s.image.y, 0.0f};
        for (int j = -6; j <= 6; ++j)
            for (int i = -6; i <= 6; ++i) {
                Vec3f const p =
                    foot + Vec3f{static_cast<float>(i), static_cast<float>(j), 0.0f} * 0.25f;
                bool inside = i * i + j * j <= 36;
                for (int a = 0; a < 64 && inside; ++a)
                    inside = s.irradiance(at(p, 1.1 * r0, a / 64.0)) > 0.0f;
                if (!inside)
                    continue;
                // The uniform kernel's mean: the disc's mean irradiance, by the midpoint rule
                // over rings of equal area.
                double mean = 0.0;
                for (int a = 0; a < 64; ++a)
                    for (int b = 0; b < 128; ++b)
                        mean += static_cast<double>(
                            s.irradiance(at(p, r0 * std::sqrt((a + 0.5) / 64), (b + 0.5) / 128)));
                xs.push_back(p);
                exact.push_back(static_cast<double>(s.irradiance(p)));
                L.push_back(f * exact.back());
                bias.push_back(mean / (64 * 128) / exact.back() - 1.0);
            }
    }

    // The kernel's squared relative bias, its mean over the points.
    double bias2() const {
        double b2 = 0;
        for (double b : bias)
            b2 += b * b / static_cast<double>(bias.size());
        return b2;
    }
};

// C1 on tier 2's passes from `guide(dev, s)`'s emission, a new guide for each run (tier12.cpp).
int c1(Args args, char const* name, csk::Guide (*guide)(csk::Device const&, Scene const&));

} // namespace cskref

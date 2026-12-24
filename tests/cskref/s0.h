// S0, the mirror scene: a point light under a tilted rectangular mirror above a diffuse floor at
// z = 0, where the caustic's irradiance is known exactly. Also the photon walk and progressive
// passes that every S0 mode shares, and C1, the check that those passes converge to the caustic.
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
    // The mirror: centre, half edges (tilted 10 degrees about y) and reflectance.
    Vec3f centre{0.0f, 0.0f, 1.25f};
    Vec3f u{0.5f * std::cos(csk::pi<float> / 18.0f), 0.0f, 0.5f * std::sin(csk::pi<float> / 18.0f)};
    Vec3f v{0.0f, 0.5f, 0.0f};
    float reflectance = 0.9f;
    float albedo = 0.5f; // of the Lambertian floor
    Vec3f normal = normalize(cross(u, v));
    // The light mirrored in the mirror's plane. Reflected rays leave as if from this image,
    // weighted by the reflectance (the image method, Allen & Berkley 1979 eq. 10).
    Vec3f image = light - normal * (2.0f * dot(light - centre, normal));

    float power() const { return 4.0f * csk::pi<float> * intensity; }

    // Whether p, in the mirror's plane, lies on the mirror.
    bool on_mirror(Vec3f p) const {
        Vec3f const q = p - centre;
        return std::abs(dot(q, u)) <= dot(u, u) && std::abs(dot(q, v)) <= dot(v, v);
    }

    // The nearest surface along o + t d, t > 0, skipping `from`, the surface the ray leaves.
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

    // The caustic's exact irradiance at x on the floor: R I cos / d^2 from the image if the
    // line from the image to x crosses the mirror, else 0.
    float irradiance(Vec3f x) const {
        Vec3f const d = x - image;
        float const t = dot(centre - image, normal) / dot(d, normal);
        if (!(t > 0.0f && t < 1.0f) || !on_mirror(image + d * t))
            return 0.0f;
        float const d2 = dot(d, d);
        return reflectance * intensity * (-d.z / std::sqrt(d2)) / d2;
    }
};

// The pixel centres of an orthographic view of the floor from above, 8 x 8 around the caustic.
// Pixel (i, j) is column i of row j from the bottom.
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

// The photon walk. A photon is stored at the first diffuse surface it reaches after one or more
// specular bounces: the caustic map's LS+D paths [Jen01c 2.1.5]. beta is the photon's flux and
// cell its guide cell. out.push takes a deposit and a record, as Pass::Block does.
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
        // The mirror reflects d about the shading normal ns. A photon scatters by the adjoint
        // BSDF [Vea97 3.7.6], hence csk::adjoint_shading_factor, which matters where ns is not ng.
        Vec3f const ng = s.normal, ns = ng;
        Vec3f const wi = d - ns * (2.0f * dot(d, ns));
        Vec3f const scattered =
            beta * (s.reflectance * csk::adjoint_shading_factor(-d, wi, ng, ns));
        // Russian roulette that keeps a survivor's largest channel constant [Jen01c 2.1.2].
        float const q = csk::roulette_survival(max_component(beta), max_component(scattered));
        if (!(rng.uniform() < q))
            return;
        beta = scattered / q;
        o = p;
        d = wi;
        from = Surface::Mirror;
    }
}

// Emits photon i of the n in pass k and walks it into out [Jen01c 2.1.1]. Under a Power guide
// the light emits uniformly over the sphere and the photon carries power / (density n) (eq.
// 2.1). A Pairs guide aims the photon at the mirror's bounds and scales the intensity; photons
// that miss the mirror are not stored [CK20 4.3].
template <class Out>
inline void emit(csk::guide::GuideView const& g, Scene const& s, uint32_t n, uint32_t seed,
                 uint32_t k, uint32_t i, Out& out) {
    Rng rng(seed, k, i);
    Vec2f const u_point{rng.uniform(), rng.uniform()};
    Vec2f const u_dir{rng.uniform(), rng.uniform()};
    csk::guide::Sample const l = csk::guide::sample(g, u_point, u_dir);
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

// Wraps a callable as a walk's output: walk_photon calls out.push(deposit, record).
template <class F> struct Sink {
    F push;
};
template <class F> Sink(F) -> Sink<F>;

// Traces pass k's n photons into a store of capacity faults.capacity (0: the library derives
// it). `offered` receives the number of deposits pushed.
inline Pass trace(csk::Device const& dev, csk::guide::GuideView const& g, Scene const& s,
                  uint32_t n, uint32_t seed, uint32_t k, uint64_t* offered = nullptr) {
    csk::DepositsDesc desc;
    desc.capacity = faults.capacity;
    Pass pass(dev, desc);
    uint32_t const block = 4096;
    uint64_t m = 0;
    for (uint32_t b = 0; b * block < n; ++b) { // blocks may be filled on any thread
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

// Progressive photon mapping with one global radius [KZ11 Fig. 13]. Pass k traces new photons
// into a new map whose radius shrinks by KZ11 eq. 15 (alpha = 1 keeps r0), then calls
// lookup(k, view). Before each pass after the first, the guide folds in the feedback so far
// [CK20 eq. 7]. A failed pass is not counted: if refused memory it is traced again with the same
// photons, and if over capacity with n capacity / needed photons. Any other failure returns
// false.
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
                if (n == 0) // no photon fits: a retry is pointless
                    return false;
            }
        }
        lookup(k, map.view<csk::RgbPhoton>());
    }
    return true;
}

// Runs ppm and sums each pass's radiance at the points xs; the estimate is the average over the
// passes [KZ11 eq. 7]. done(n, sums, view) receives the sums after n passes and pass n's map.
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

// C1: progressive estimates at points inside the caustic against the exact irradiance. With
// alpha = 2/3 [KD13] the RMSE falls as N^-1/3 [KZ11 eqs. 14, 19]. With alpha = 1 the radius
// stays r0 and the RMSE settles at the kernel's bias. Errors are relative.
struct C1 {
    static constexpr double r0 = 0.45;
    static constexpr uint32_t passes = 256, photons = 1u << 14;
    std::vector<Vec3f> xs;
    std::vector<double> exact, L, bias; // E, f E, and the uniform kernel's relative bias at r0

    // The r^2 bias model fails at an edge [KZ11 5], so every point's kernel lies inside the
    // caustic. The points are within 1.5 of the foot of the light's image.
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
                // The disc's mean irradiance, by the midpoint rule over rings of equal area.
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

    // The mean over the points of the kernel's squared relative bias.
    double bias2() const {
        double b2 = 0;
        for (double b : bias)
            b2 += b * b / static_cast<double>(bias.size());
        return b2;
    }
};

// Runs C1 with emission from guide(dev, s), which makes a new guide for each run (c1.cpp).
int c1(Args args, char const* name, csk::Guide (*guide)(csk::Device const&, Scene const&));

} // namespace cskref

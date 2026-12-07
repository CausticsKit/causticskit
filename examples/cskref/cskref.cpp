// cskref: CausticsKit's minimal CPU host (PLAN.md 4.5, 4.6, 9), with library defaults only:
// csk::RgbPhoton records, Power emission, the library's radii, kernels and lookups.
//
//   cskref tier1 [out.pfm]           tier 1, store and look up: a caustic map [Jen01c ch. 2]
//   cskref tier2 [out.pfm] [passes]  tier 2, progressive with one global radius [KZ11]
//   cskref c1 [seeds]                C1: tier 2's convergence to the exact caustic
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "scene.h"

CSK_NAMESPACE_USE

namespace {

using namespace cskref;
using csk::Vec2f;
using Pass = csk::PhotonPass<csk::RgbPhoton>;
using MapView = csk::PhotonMapView<csk::RgbPhoton>;

// SplitMix64 (Steele, Lea & Flood 2014, as Vigna's public-domain splitmix64.c): photon i of
// pass k draws its own numbers, the same on every platform however the photons are split.
// seed and k below 2^16.
class Rng {
  public:
    Rng(uint32_t seed, uint32_t k, uint32_t i)
        : s_((uint64_t{seed} << 48) ^ (uint64_t{k} << 32) ^ i) {}
    float uniform() { return static_cast<float>(next() >> 40) * 0x1p-24f; }

  private:
    uint64_t next() {
        uint64_t z = (s_ += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
    }
    uint64_t s_;
};

// The photon walk, to be copied (PLAN.md 4.5). A photon bounces off specular surfaces and
// is stored at the first diffuse one it reaches after one or more: the caustic map's LS+D
// paths [Jen01c 2.1.5], which the host's path tracer then leaves to the map (PLAN.md 4.6).
// beta is the photon's flux; at most 16 bounces, as mr-sanders' kMaxCausticBounces.
void walk_photon(Scene const& s, Vec3f o, Vec3f d, Vec3f beta, Rng& rng, Pass::Block& out) {
    Surface from = Surface::None;
    for (int bounce = 0; bounce < 16; ++bounce) {
        Hit const h = s.intersect(o, d, from);
        Vec3f const p = o + d * h.t;
        if (h.surface == Surface::None)
            return;
        if (h.surface == Surface::Floor) { // diffuse
            if (bounce > 0)
                out.push({p}, {-d, beta});
            return;
        }
        // The mirror: wi is d reflected about the shading normal ns, as BSDFs sample in the
        // shading frame (pbrt-v4 ConductorBxDF, mr-sanders photon_kernel.h), f cos / pdf the
        // reflectance. A photon scatters by the adjoint BSDF [Vea97 3.7.6]: with ns other
        // than ng it takes csk::adjoint_shading_factor, and through a refraction
        // csk::adjoint_refraction_scale.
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

// Power emission [Jen96]: lights in proportion to their powers, here the one point light's.
// An empty (false) handle if the build failed.
csk::Guide power_guide(csk::Device const& dev, Scene const& s) {
    CSKEmitter const light{0, 0};
    float const power = 4.0f * csk::pi<float> * s.intensity;
    csk::Guide g(dev);
    return g.build(csk::GuideDesc::power(&light, 1, &power)) ? g : csk::Guide();
}

// Pass k's n photons [Jen01c 2.1.1]: the guide picks the light, a point light emits
// uniformly over the sphere (pbrt-v4 SampleUniformSphere, pdf 1 / (4 pi)), and a photon
// carries the light's power over its chance and n (eq. 2.1).
Pass trace(csk::Device const& dev, csk::guide::GuideView const& g, Scene const& s, uint32_t n,
           uint32_t seed, uint32_t k) {
    Pass pass(dev);
    uint32_t const block = 4096;
    for (uint32_t b = 0; b * block < n; ++b) { // blocks may be filled on any threads
        Pass::Block out = pass.block(b);
        for (uint32_t i = b * block; i < std::min(n, (b + 1) * block); ++i) {
            Rng rng(seed, k, i);
            Vec2f const u_point{rng.uniform(), rng.uniform()};
            Vec2f const u_dir{rng.uniform(), rng.uniform()};
            csk::guide::Sample const l = csk::guide::sample(g, i, u_point, u_dir);
            if (!l)
                continue;
            float const z = 1.0f - 2.0f * l.u_dir.x;
            float const r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float const phi = 2.0f * csk::pi<float> * l.u_dir.y;
            float const flux =
                4.0f * csk::pi<float> * s.intensity / (l.density * static_cast<float>(n));
            walk_photon(s, s.light, {r * std::cos(phi), r * std::sin(phi), z}, Vec3f(flux), rng,
                        out);
        }
    }
    return pass;
}

// A camera vertex's lookup at x on the floor: the radiance estimate [Jen01c eq. 2.8], the
// kernel's weight standing for 1 / (pi r^2). A host evaluates its BSDF f(wo, m[i].dir) per
// photon; the floor's is albedo / pi.
Vec3f radiance(MapView const& m, Scene const& s, Vec3f x, csk::Kernel k) {
    float const f = s.albedo / csk::pi<float>;
    Vec3f L{};
    csk::gather(m, csk::Query{x}, k, [&](uint32_t i, float w) { L = L + m[i].flux * (f * w); });
    return L;
}

csk::Device new_device() {
    csk::DeviceDesc d;
    d.error = [](void*, CSKError, CSKSeverity, char const* m) {
        std::fprintf(stderr, "causticskit: %s\n", m);
    };
    return csk::Device(d);
}

// The floor seen from above, orthographically: 8 x 8 about the caustic, pixel (i, j) at
// column i and row j from the bottom.
int const kRes = 256;
std::vector<Vec3f> pixels() {
    std::vector<Vec3f> x;
    for (int j = 0; j < kRes; ++j)
        for (int i = 0; i < kRes; ++i)
            x.push_back(Vec3f{-2.5f, -4.0f, 0.0f} +
                        Vec3f{static_cast<float>(i) + 0.5f, static_cast<float>(j) + 0.5f, 0.0f} *
                            (8.0f / kRes));
    return x;
}

// A little-endian PFM, its rows bottom to top.
bool write_pfm(char const* path, std::vector<Vec3f> const& img) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << kRes << ' ' << kRes << "\n-1.0\n";
    f.write(reinterpret_cast<char const*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(Vec3f)));
    f.close();
    return !f.fail();
}

// Tier 1: one pass, a map with the library's default radius (the distance to the 16th
// nearest photon), and one gather per pixel with Jensen's cone filter [Jen01c 2.3.2].
int tier1(char const* path) {
    csk::Device const dev = new_device();
    Scene const s;
    csk::Guide const guide = power_guide(dev, s);
    csk::PhotonMap map(dev);
    if (!guide || !map.build(trace(dev, guide.view(), s, 1u << 18, 1, 0), csk::Radius::knn()))
        return 1;
    MapView const view = map.view<csk::RgbPhoton>();
    std::vector<Vec3f> img = pixels();
    for (Vec3f& x : img)
        x = radiance(view, s, x, csk::Kernel::Cone);
    std::printf("tier 1: %u photons stored, %s\n", map.size(), path);
    return map.size() > 0 && write_pfm(path, img) ? 0 : 1; // the scene has a caustic
}

// Tier 2: progressive photon mapping with one global radius [KZ11 Fig. 13]. Pass k traces
// new photons into a new map whose radius shrinks by KZ11 eq. 15 (alpha = 2/3 [KD13]; 1
// keeps r0), and a camera vertex's estimate is the passes' average (eq. 7): `done(n, sums)`
// sees the sums after n passes. A failed build would fail the render here; PLAN.md 7 lets a
// standalone host skip the pass instead, not counting it.
template <class F>
bool progressive(csk::Device const& dev, Scene const& s, std::vector<Vec3f> const& xs, float r0,
                 float alpha, uint32_t passes, uint32_t photons, uint32_t seed, F&& done) {
    csk::Guide const guide = power_guide(dev, s);
    if (!guide)
        return false;
    csk::PhotonMap map(dev);
    std::vector<Vec3f> sum(xs.size());
    for (uint32_t k = 0; k < passes; ++k) {
        if (!map.build(trace(dev, guide.view(), s, photons, seed, k),
                       csk::Radius::global(r0, alpha, k)))
            return false;
        MapView const view = map.view<csk::RgbPhoton>();
        for (std::size_t i = 0; i < xs.size(); ++i)
            sum[i] = sum[i] + radiance(view, s, xs[i], csk::Kernel::Uniform);
        done(k + 1, sum);
    }
    return true;
}

int tier2(char const* path, uint32_t passes) {
    csk::Device const dev = new_device();
    std::vector<Vec3f> const xs = pixels();
    std::vector<Vec3f> img(xs.size());
    bool const ok = progressive(dev, Scene{}, xs, 0.45f, 2.0f / 3.0f, passes, 1u << 16, 1,
                                [&](uint32_t n, std::vector<Vec3f> const& sum) {
                                    for (std::size_t i = 0; i < img.size(); ++i)
                                        img[i] = sum[i] / static_cast<float>(n);
                                });
    std::printf("tier 2: %u passes, %s\n", passes, path);
    return ok && write_pfm(path, img) ? 0 : 1;
}

// C1 (PLAN.md 9): tier 2 at points of the mirror's caustic against its exact irradiance.
// With alpha = 2/3 [KD13] the variance and the squared bias of the passes' average both fall
// as N^-2/3 [KZ11 eqs. 14, 19], so the RMSE falls as N^-1/3; with alpha = 1 the radius stays
// r0, the variance falls as 1/N, and the RMSE settles at the kernel's bias. The error is
// relative, its mean square taken over the points and the seeds.
int c1(uint32_t seeds) {
    Scene const s;
    double const r0 = 0.45;
    uint32_t const passes = 256, photons = 1u << 14;
    double const f = static_cast<double>(s.albedo) / csk::pi<double>;
    auto const at = [](Vec3f x, double r, double turns) { // x + r (cos, sin) of 2 pi turns
        double const phi = 2.0 * csk::pi<double> * turns;
        return x + Vec3f{static_cast<float>(r * std::cos(phi)),
                         static_cast<float>(r * std::sin(phi)), 0.0f};
    };
    // KZ11's bias grows as r^2 (eq. 5) by a Taylor expansion (App. B) that an edge breaks
    // (sec. 5), so the points' kernels lie inside the caustic, within 1.5 of the foot of the
    // light's image, where it is brightest.
    std::vector<Vec3f> xs;
    std::vector<double> exact, bias;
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
            bias.push_back(mean / (64 * 128) / exact.back() - 1.0);
        }

    // The relative MSE over the points and seeds after 1, 2, 4, ..., 256 passes.
    double mse[2][9] = {};
    auto const checkpoint = [&](double* e2, uint32_t n, std::vector<Vec3f> const& sum) {
        int j = 0;
        while ((1u << j) < n)
            ++j;
        for (std::size_t i = 0; (1u << j) == n && i < xs.size(); ++i) {
            double const e = static_cast<double>(sum[i].x) / n / (f * exact[i]) - 1.0;
            e2[j] += e * e / static_cast<double>(xs.size() * seeds);
        }
    };
    csk::Device const dev = new_device();
    float const alphas[2] = {2.0f / 3.0f, 1.0f};
    for (int a = 0; a < 2; ++a)
        for (uint32_t seed = 1; seed <= seeds; ++seed)
            if (!progressive(
                    dev, s, xs, static_cast<float>(r0), alphas[a], passes, photons, seed,
                    [&](uint32_t n, std::vector<Vec3f> const& sum) { checkpoint(mse[a], n, sum); }))
                return 1;

    // The log-log slope by least squares from 4 passes on.
    double sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    std::printf("C1: %zu points, %u seeds, %u photons a pass, r0 %g\npasses  rmse(2/3)  rmse(1)\n",
                xs.size(), seeds, photons, r0);
    for (int j = 0; j < 9; ++j) {
        std::printf("%6u  %9.5f  %7.5f\n", 1u << j, std::sqrt(mse[0][j]), std::sqrt(mse[1][j]));
        double const x = j * std::log(2.0), y = 0.5 * std::log(mse[0][j]);
        if (j >= 2)
            sx += x, sy += y, sxx += x * x, sxy += x * y, m += 1;
    }
    double const slope = (m * sxy - sx * sy) / (m * sxx - sx * sx);
    double b2 = 0;
    for (double b : bias)
        b2 += b * b / static_cast<double>(bias.size());
    double const plateau = std::sqrt(mse[1][8] / b2);
    bool const ok = std::abs(slope + 1.0 / 3.0) <= 0.05 && std::abs(plateau - 1.0) <= 0.1;
    std::printf("alpha 2/3: slope %.3f, -1/3 +- 0.05 expected\n"
                "alpha 1: rmse %.5f over the kernel's bias %.5f: %.3f, 1 +- 0.1 expected\n%s\n",
                slope, std::sqrt(mse[1][8]), std::sqrt(b2), plateau, ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    char const* mode = argc > 1 ? argv[1] : "";
    auto const count = [&](int i, uint32_t fallback) {
        return argc > i ? static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 10)) : fallback;
    };
    if (!std::strcmp(mode, "tier1"))
        return tier1(argc > 2 ? argv[2] : "tier1.pfm");
    if (!std::strcmp(mode, "tier2"))
        return tier2(argc > 2 ? argv[2] : "tier2.pfm", count(3, 64));
    if (!std::strcmp(mode, "c1"))
        return c1(count(2, 16));
    std::fprintf(stderr, "usage: cskref tier1 [out.pfm] | tier2 [out.pfm] [passes] | c1 [seeds]\n");
    return 2;
}

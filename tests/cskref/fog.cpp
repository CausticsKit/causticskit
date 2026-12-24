// The fog check: in S1, the area-light scene (s1.h), the caster lights a medium box. Volume
// points (csk::gather_ray), beams (csk::BeamMap) and path tracing must give the same image, for
// points stored at scatter events and at first collisions alike.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "pt.h"
#include "stats.h"

namespace cskref {
namespace {

using stats::Estimator;
using stats::Image;

// An image holds each pixel's light from the lower half of the box (window 0), then from the
// upper half (window 1). Rays go up from the floor, so the depth t is a height.
constexpr uint32_t kPixels = S1::kRes * S1::kRes;
Vec3f const kUp{0.0f, 0.0f, 1.0f};
uint32_t window(S1 const& s, float t) {
    return t < (s.lo.z + s.hi.z) / 2.0f ? 0 : 1;
}
using Windows = std::array<Vec3f, 2>; // a ray's light per window

// A path-traced sample of the light scattered down the ray that goes up from o. A collision
// distance t is sampled with channel 0's sigma_t and weighted per channel by Tr sigma_s over the
// pdf (pbrt-v4 VolPathIntegrator), then in_scatter (pt.h) gives the light there. Returns t and
// the sample, which is zero past the box.
std::pair<float, Vec3f> pt_sample(S1 const& s, Vec3f o, Rng& rng) {
    csk::HgMedium const& m = s.medium;
    auto const [t0, t1] = s.in_medium(o, kUp);
    float const t = t0 - std::log(1.0f - rng.uniform()) / m.sigma_t.x;
    if (!(t < t1))
        return {t, {}};
    Vec3f const w = m.sigma_s * transmittance(m.sigma_t - Vec3f(m.sigma_t.x), t - t0);
    return {t, w * in_scatter(s, o + kUp * t, kUp, rng) / m.sigma_t.x};
}

Image path_tracing(S1 const& s, uint32_t spp, uint32_t seed) {
    Image img(2 * kPixels);
    parallel_for(kPixels, [&](uint32_t p) {
        for (uint32_t k = 0; k < spp; ++k) {
            Rng rng(seed, 0, p * spp + k);
            auto const [t, L] = pt_sample(s, s.pixel(p, {rng.uniform(), rng.uniform()}), rng);
            Vec3f& v = img[window(s, t) * kPixels + p];
            v = v + L / static_cast<float>(spp);
        }
    });
    return img;
}

// Builds the map of a seed's volume points with Knn(32) radii [Jar08 4]. False if a build failed.
bool build_points(csk::PhotonMap& map, csk::Device const& dev, S1 const& s, uint32_t n,
                  uint32_t seed) {
    Pass const pass = trace(dev, s, n, seed);
    return pass && map.build(pass, csk::Radius::knn(32));
}

// The light that ray q gathers from volume points [Jar08 eq. 21], per window, with the biweight
// kernel [Jar08 eq. 22].
Windows points_on(MapView const& view, S1 const& s, csk::RayQuery const& q) {
    Windows L{};
    csk::gather_ray(view, q, csk::Kernel::Biweight, [&](uint32_t i, float t, float w) {
        Vec3f& v = L[window(s, t)];
        v = v + s.medium(view[i], t, q) * w;
    });
    return L;
}

// The image from volume points: one ray per pixel, with radii clipped to half a pixel.
Image points(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed) {
    csk::PhotonMap map(dev);
    if (!build_points(map, dev, s, n, seed))
        return {};
    MapView const view = map.view<csk::RgbPhoton>();
    Image img(2 * kPixels);
    parallel_for(kPixels, [&](uint32_t p) {
        Rng rng(seed, 2, p);
        Windows const L = points_on(
            view, s,
            {s.pixel(p, {rng.uniform(), rng.uniform()}), kUp, s.lo.z, s.hi.z, s.pixel_radius()});
        img[p] = L[0];
        img[kPixels + p] = L[1];
    });
    return img;
}

// The light that ray q gathers from beams [Jar11 7.3], per window. Summed in fixed point because
// the BVH's order is unspecified (docs/reference/determinism.md). False if the gather failed.
bool beams_on(csk::BeamMap const& map, csk::BeamMapView<csk::RgbBeam> const& view, S1 const& s,
              csk::beam::Query const& q, Windows& L) {
    csk::FixedSum<6> sum;
    bool const ok = map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
        Vec3f const v = s.medium(view[i], h, q) * kt;
        for (int c = 0; c < 3; ++c)
            sum.add(3 * static_cast<int>(window(s, h.tc)) + c, v[c]);
    });
    L = {Vec3f{sum.value(0), sum.value(1), sum.value(2)},
         Vec3f{sum.value(3), sum.value(4), sum.value(5)}};
    return ok;
}

// The image from the same photons' beams: one ray per pixel, beam radius half a pixel.
Image beams(csk::Device const& dev, S1 const& s, uint32_t n, uint32_t seed) {
    Beams const pass(dev);
    csk::BeamMap map(dev);
    if (!trace(dev, s, n, seed, &pass) || !map.build(pass))
        return {};
    csk::BeamMapView<csk::RgbBeam> const view = map.view<csk::RgbBeam>();
    Image img(2 * kPixels);
    std::atomic<bool> ok{true};
    parallel_for(kPixels, [&](uint32_t p) {
        Rng rng(seed, 2, p);
        Vec3f const o = s.pixel(p, {rng.uniform(), rng.uniform()});
        Windows L;
        if (!beams_on(map, view, s, {o, kUp, s.lo.z, s.hi.z, rng.uniform(), s.pixel_radius()}, L))
            ok = false;
        img[p] = L[0];
        img[kPixels + p] = L[1];
    });
    return ok ? img : Image{};
}

// The three estimators at `scale` times CI's samples: path tracing's spp and the photon count.
std::vector<Estimator> estimators(S1 const& s, uint32_t scale) {
    csk::Device const dev = new_device();
    uint32_t const spp = 16 * scale, n = (1u << 20) * scale;
    return {
        {"path tracing", [=](uint32_t seed) { return path_tracing(s, spp, seed); }},
        {"points", [=](uint32_t seed) { return points(dev, s, n, seed); }},
        {"beams", [=](uint32_t seed) { return beams(dev, s, n, seed); }},
    };
}

// The whole image, then for each window its total and a 4 x 4 grid.
std::vector<stats::Region> const regions = [] {
    std::vector<stats::Region> r{{0, 0, S1::kRes, 2 * S1::kRes}};
    for (int w = 0; w < 2; ++w)
        for (stats::Region b : stats::grid(S1::kRes, 4))
            r.push_back({b.x0, b.y0 + w * S1::kRes, b.x1, b.y1 + w * S1::kRes});
    return r;
}();

// An estimator's region sums per channel over `seeds` seeds starting at `first`.
using Sums3 = std::array<stats::Sums, 3>;
Sums3 run(Estimator const& e, uint32_t first, uint32_t seeds) {
    std::vector<Image> img;
    for (uint32_t s = 0; s < seeds; ++s)
        img.push_back(e.image(first + s));
    Sums3 r;
    for (std::size_t c = 0; c < 3; ++c)
        r[c] = stats::sums([&](uint32_t seed) { return img[seed - first]; }, S1::kRes, regions,
                           first, seeds, static_cast<int>(c));
    return r;
}

// Appends to p a pair's p-values over each channel's judged regions, by Welch's t or, if the
// pair shares photons, the paired t. Prints the ratio of the totals per channel.
void compare(std::vector<double>& p, char const* a, Sums3 const& sa, char const* b, Sums3 const& sb,
             bool paired) {
    std::vector<double> q;
    std::printf("  %s / %s: totals", a, b);
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<double> const qc =
            paired ? stats::paired_p(sa[c], sb[c]) : stats::welch_p(sa[c], sb[c]);
        q.insert(q.end(), qc.begin(), qc.end());
        stats::Ratio const r = stats::ratio(sa[c][0], sb[c][0], paired);
        std::printf(" %.4f +- %.4f", r.r, r.ci95);
    }
    std::printf("%s, smallest p %.3g of %zu regions\n", paired ? " (paired)" : "",
                *std::min_element(q.begin(), q.end()), q.size());
    p.insert(p.end(), q.begin(), q.end());
}

// The progressive fog check: the relative MSE of volume points and of beams on rays inset r0
// from the box's sides, clear of the edges [KZ11 5], less the variance of the path-traced
// reference. The bias is negligible here, so each RMSE slope follows the variance of the
// shrinking radii [PPB11 eq. 13]: -0.35 over 4 to 256 passes (eq. 15 summed, our computation). A
// pass refused memory is not counted.
// `smoke` runs one seed and gates nothing.
int progressive(S1 s, Args args) {
    constexpr uint32_t passes = 256, n = 1u << 16, grid = 12;
    constexpr float alpha = 2.0f / 3.0f, r0 = 0.15f;
    bool const smoke = !std::strcmp(args.at(0, ""), "smoke");
    uint32_t const seeds = smoke ? 1 : args.count(0, 16), spp = 1u << 20; // spp of the reference
    if (seeds < 1 || seeds >= 1u << 16) {
        std::fprintf(stderr, "cskref fog --progressive: from 1 to 65535 seeds\n");
        return 2;
    }
    std::vector<Vec3f> o; // the rays' origins, on the floor
    auto const at = [&](int a, uint32_t i) {
        return s.lo[a] + r0 +
               (static_cast<float>(i) + 0.5f) * (s.hi[a] - s.lo[a] - 2.0f * r0) / grid;
    };
    for (uint32_t j = 0; j < grid * grid; ++j)
        o.push_back({at(0, j % grid), at(1, j / grid), 0.0f});
    auto const m = static_cast<uint32_t>(o.size());

    std::vector<double> ref(m), var(m); // the reference's channel 0, and that mean's variance
    parallel_for(m, [&](uint32_t j) {
        double m1 = 0.0, m2 = 0.0;
        for (uint32_t k = 0; k < spp; ++k) {
            Rng rng(1, 0, j * spp + k);
            double const L = static_cast<double>(pt_sample(s, o[j], rng).second.x);
            m1 += L;
            m2 += L * L;
        }
        ref[j] = m1 / spp;
        var[j] = (m2 / spp - ref[j] * ref[j]) / (spp - 1);
    });

    csk::Device const dev = new_device();
    double mse[2][9] = {}; // of points and of beams after 1, 2, 4, ..., 256 passes
    for (uint32_t seed = 1; seed <= seeds; ++seed) {
        std::vector<Vec3f> sum[2] = {std::vector<Vec3f>(m), std::vector<Vec3f>(m)};
        csk::PhotonMap points(dev);
        csk::BeamMap beams(dev);
        for (uint32_t k = 0, a = 0; k < passes; ++a) { // a: passes run, failed ones included
            s.beam_radius = csk::radius::global(r0, alpha, k, 1); // [PPB11 eqs. 16-17]
            Beams const pass(dev);
            bool const built = [&] {
                Refusal const refusal(refused(a));
                Pass const photons = trace(dev, s, n, seed, &pass, k * n);
                return photons &&
                       points.build(photons, csk::Radius::global(r0, alpha, k)) && // [PPB11 4]
                       beams.build(pass);
            }();
            if (!built && !not_counted(dev))
                return 1;
            if (!built)
                continue;
            MapView const pv = points.view<csk::RgbPhoton>();
            csk::BeamMapView<csk::RgbBeam> const bv = beams.view<csk::RgbBeam>();
            for (uint32_t j = 0; j < m; ++j) {
                Windows const P = points_on(pv, s, {o[j], kUp, s.lo.z, s.hi.z});
                Windows B;
                // u_width 1: each beam's own radius [CK20 6.2.1]
                if (!beams_on(beams, bv, s, {o[j], kUp, s.lo.z, s.hi.z, 1.0f}, B))
                    return 1;
                sum[0][j] = sum[0][j] + P[0] + P[1];
                sum[1][j] = sum[1][j] + B[0] + B[1];
            }
            for (int e = 0; e < 2; ++e)
                stats::checkpoint(mse[e], seeds, k + 1, sum[e], ref);
            ++k;
        }
    }

    double v = 0.0; // the reference's relative variance, a mean over the rays
    for (uint32_t j = 0; j < m; ++j)
        v += var[j] / (ref[j] * ref[j]) / m;
    std::printf("fog, progressive: %u rays, %u seeds, %u photons a pass, r0 %g, the reference's "
                "relative rms error %.5f\npasses  rmse(points)  rmse(beams)\n",
                m, seeds, n, static_cast<double>(r0), std::sqrt(v));
    for (int l = 0; l < 9; ++l) {
        mse[0][l] -= v;
        mse[1][l] -= v;
        std::printf("%6u  %12.5f  %11.5f\n", 1u << l, std::sqrt(mse[0][l]), std::sqrt(mse[1][l]));
    }
    bool const pts = stats::slope_ok("points", mse[0]), bms = stats::slope_ok("beams", mse[1]);
    std::printf("%s\n", pts && bms ? "passed" : "FAILED");
    return (pts && bms) || smoke ? 0 : 1;
}

} // namespace

// The fog check at 32 seeds per estimator: points and beams against path tracing by Welch's t,
// and against each other on shared photons by the paired t, as one Bonferroni family. With
// --collision, beams against path tracing is left to the run without it. `smoke` runs 2 seeds
// and gates nothing, for sanitizer builds. `aa` runs the A/A calibration on channel 0.
int fog(Args args) {
    S1 s = S1::fog();
    s.collisions = args.n > 0 && !std::strcmp(args.v[0], "--collision");
    if (s.collisions)
        args = {args.n - 1, args.v + 1};
    char const* const mode = args.at(0, "");
    if (!std::strcmp(mode, "--progressive"))
        return progressive(s, {args.n - 1, args.v + 1});
    bool const aa = !std::strcmp(mode, "aa"), smoke = !std::strcmp(mode, "smoke");
    uint32_t const seeds = smoke ? 2 : 32, pairs = args.count(1, 100);
    // scale < 4096 keeps the photon index, below 2^20 scale, within a uint32.
    uint32_t const scale = smoke ? 1 : args.count(aa ? 2 : 0, 1);
    if (scale < 1 || scale > 4095 || (aa && (!pairs || pairs > stats::max_pairs(seeds)))) {
        std::fprintf(stderr, "cskref fog: a scale from 1 to 4095; from 1 to %u pairs\n",
                     stats::max_pairs(seeds));
        return 2;
    }
    std::vector<Estimator> const e = estimators(s, scale);
    std::printf("fog, points at %s, %ux CI's samples\n",
                s.collisions ? "first collisions" : "scatter events", scale);
    if (aa)
        return stats::aa_all(e, args.at(3, ""), S1::kRes, regions, pairs, seeds) ? 0 : 1;
    std::vector<Sums3> const r = {run(e[0], 1, seeds), run(e[1], 1 + seeds, seeds),
                                  run(e[2], 1 + seeds, seeds)};
    struct Pair {
        std::size_t a, b;
        bool paired;
    };
    std::vector<double> p;
    for (Pair const c : {Pair{1, 0, false}, Pair{2, 0, false}, Pair{1, 2, true}})
        if (!(s.collisions && c.a == 2)) // --collision changes points, not beams
            compare(p, e[c.a].name, r[c.a], e[c.b].name, r[c.b], c.paired);
    bool const pass = stats::bonferroni(p);
    std::printf("%s, %u seeds each (Bonferroni over %zu regions, family alpha 0.01)\n",
                pass ? "passed" : "FAILED", seeds, p.size());
    return pass || smoke ? 0 : 1;
}

} // namespace cskref

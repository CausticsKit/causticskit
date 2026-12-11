// SPPM on S0 [HJ09] in the pbrt-v4 fork's two library styles (integrators.cpp:2876-3352 at
// 09aafc6): photon storing, M4's PerQuery flavour, and classic (plan-m4 6.6).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"
#include "stats.h"

namespace cskref {
namespace {

enum class Style { Storing, Classic };

// A pixel's state and its pass's photons (pbrt-v4 SPPMPixel's Phi_i and m).
struct Pixel : csk::radius::PixelState<Vec3f> {
    Vec3f phi{};
    uint32_t m = 0;
};

// A pixel's radiance after n passes: pbrt's tau / (Np pi r^2), with Np = n as each photon
// already carries the power over a pass's count.
Vec3f estimate(Pixel const& p, uint32_t n) {
    return p.tau / (static_cast<float>(n) * csk::pi<float> * p.r * p.r);
}

// SPPM's passes from radius r0, pixel i's visible point uniform in the w x w square about
// xs[i] each pass. Empty if a build failed but as not_counted.
std::vector<Pixel> sppm(csk::Device const& dev, Style style, Scene const& s,
                        std::vector<Vec3f> const& xs, float w, float r0, uint32_t passes,
                        uint32_t photons, uint32_t seed) {
    csk::Guide const guide = power_guide(dev, s.power());
    if (!guide)
        return {};
    csk::guide::GuideView const g = guide.view();
    float const f = s.albedo / csk::pi<float>;
    auto const n = static_cast<uint32_t>(xs.size());
    std::vector<Pixel> px(n);
    for (Pixel& p : px)
        p.r = r0;
    std::vector<Vec3f> vp(n);
    csk::CullMask mask(dev, r0);
    csk::CullMaskView const cull = mask.view();
    csk::PhotonMap map(dev);
    for (uint32_t k = 0, a = 0; k < passes; ++a) { // a: passes run, failed ones included
        for (uint32_t i = 0; i < n; ++i) {
            Rng rng(seed, k, photons + i); // after the photons' streams
            vp[i] = xs[i] + Vec3f{rng.uniform() - 0.5f, rng.uniform() - 0.5f, 0.0f} * w;
        }
        Refusal const refusal(refused(a));
        if (style == Style::Storing) {
            for (uint32_t i = 0; i < n; ++i)
                cull.mark(vp[i], px[i].r);
            Pass pass(dev);
            {
                Pass::Block block = pass.block(0);
                Sink out{[&](csk::Deposit const& d, csk::RgbPhoton const& r) {
                    if (cull.keeps(d.pos))
                        block.push(d, r);
                }};
                for (uint32_t i = 0; i < photons; ++i)
                    emit(g, s, photons, seed, k, i, out);
            }
            bool const built = map.build(pass, csk::Radius::per_query());
            if (!mask.clear() || (!built && !not_counted(dev)))
                return {};
            if (!built)
                continue;
            MapView const view = map.view<csk::RgbPhoton>();
            for (uint32_t i = 0; i < n; ++i)
                csk::gather(view, csk::Query{vp[i], 0.0f, px[i].r}, csk::Kernel::Uniform,
                            [&](uint32_t j, float) {
                                px[i].phi = px[i].phi + view[j].flux * f;
                                ++px[i].m;
                            });
        } else {
            csk::PhotonDeposits<uint32_t> points(dev);
            {
                csk::PhotonDeposits<uint32_t>::Block block = points.block(0);
                for (uint32_t i = 0; i < n; ++i)
                    block.push({vp[i], px[i].r}, i);
            }
            bool const built = map.build(points, csk::Radius::deposited());
            if (!built && !not_counted(dev))
                return {};
            if (!built)
                continue;
            csk::PhotonMapView<uint32_t> const view = map.view<uint32_t>();
            Sink out{[&](csk::Deposit const& d, csk::RgbPhoton const& r) {
                csk::gather(view, csk::Query{d.pos}, csk::Kernel::Uniform, [&](uint32_t j, float) {
                    Pixel& p = px[view[j]];
                    p.phi = p.phi + r.flux * f;
                    ++p.m;
                });
            }};
            for (uint32_t i = 0; i < photons; ++i)
                emit(g, s, photons, seed, k, i, out);
        }
        for (Pixel& p : px) {
            csk::radius::sppm_update(p, p.m, p.phi, 2.0f / 3.0f);
            p.phi = {};
            p.m = 0;
        }
        ++k;
    }
    return px;
}

} // namespace

// The styles, on S0's floor and at C1's points, must agree within 1e-5: they find the same
// pairs (StylesFindTheSamePairs), summed in another order. C1's points are sparse, so they
// also check the cull, which the floor's pixels mark everywhere. There the mean relative error
// over the seeds must be within 4 SE of 0 but for the kernel's bias.
int sppm(Args args) {
    char const* const path = args.at(0, "sppm.pfm");
    uint32_t const seeds = args.count(1, 16);
    csk::Device const dev = new_device();
    Scene const s;
    float const r0 = 0.15f;
    double worst = 0.0; // the styles' largest relative difference
    // Photon storing's radiance after n passes, empty if a build failed.
    auto const styles = [&](std::vector<Vec3f> const& xs, float w, uint32_t n, uint32_t photons,
                            uint32_t seed) {
        std::vector<Pixel> const a = sppm(dev, Style::Storing, s, xs, w, r0, n, photons, seed);
        std::vector<Pixel> const b = sppm(dev, Style::Classic, s, xs, w, r0, n, photons, seed);
        if (a.empty() || b.empty())
            return std::vector<Vec3f>();
        std::vector<Vec3f> l(xs.size());
        for (std::size_t i = 0; i < xs.size(); ++i) {
            l[i] = estimate(a[i], n);
            Vec3f const lb = estimate(b[i], n);
            for (int c = 0; c < 3; ++c) {
                auto const p = static_cast<double>(l[i][c]), q = static_cast<double>(lb[c]);
                if (!std::isfinite(p) || !std::isfinite(q))
                    worst = HUGE_VAL;
                else if (p != q)
                    worst = std::max(worst, std::abs(p - q) / std::max(p, q));
            }
        }
        return l;
    };

    uint32_t const passes = 16;
    std::vector<Vec3f> const img = styles(pixels(), 8.0f / kRes, passes, 1u << 16, 1);
    if (img.empty())
        return 1;

    // An estimate is the mean of its passes' phi / (pi r^2), as tau / r^2 sums them (our
    // derivation, which this gate checks), so its relative bias is mean(r^2) Lap E / (8 E) to
    // leading order [Sil86 as KD13 eq. 6.2: 1/2 h^2 mu_2 Lap f], mu_2 = 1/4 the unit disc's
    // per-coordinate moment [Garcia-Portugues eq. 3.12]. Radii never grow, so r0^2 bounds
    // mean(r^2). Lap E by the five-point stencil (A&S 25.3.30).
    C1 const c(s);
    auto const points = static_cast<uint32_t>(c.xs.size());
    uint32_t const c_passes = 64;
    float const h = 0x1p-7f;
    Vec3f const dx{h, 0.0f, 0.0f}, dy{0.0f, h, 0.0f};
    auto const E = [&](Vec3f y) { return static_cast<double>(s.irradiance(y)); };
    double bias = 0.0;
    for (uint32_t i = 0; i < points; ++i) {
        Vec3f const x = c.xs[i];
        double const lap = (E(x + dx) + E(x - dx) + E(x + dy) + E(x - dy) - 4.0 * c.exact[i]) /
                           static_cast<double>(h * h);
        bias += static_cast<double>(r0 * r0) / 8.0 * std::abs(lap) / c.exact[i] / points;
    }
    std::vector<double> e(seeds); // each seed's mean relative error
    for (uint32_t seed = 1; seed <= seeds; ++seed) {
        std::vector<Vec3f> const l = styles(c.xs, 0.0f, c_passes, 1u << 14, seed);
        if (l.empty())
            return 1;
        for (uint32_t i = 0; i < points; ++i)
            e[seed - 1] += (static_cast<double>(l[i].x) / c.L[i] - 1.0) / points;
    }
    stats::Moments const m = stats::moments(e);
    double const se = std::sqrt(m.var / m.n);

    bool const same = worst <= 1e-5, exact = std::abs(m.mean) <= 4.0 * se + bias;
    std::printf("SPPM, r0 %g: %d^2 pixels, %u passes; C1's %u points, %u seeds, %u passes\n"
                "the styles differ by %.3g at most, 1e-5 allowed\nmean relative error %.5f, SE "
                "%.5f, kernel bias %.5f at most\n%s, %s\n",
                static_cast<double>(r0), kRes, passes, points, seeds, c_passes, worst, m.mean, se,
                bias, same && exact ? "passed" : "FAILED", path);
    return same && exact && write_pfm(path, img, kRes) ? 0 : 1;
}

} // namespace cskref

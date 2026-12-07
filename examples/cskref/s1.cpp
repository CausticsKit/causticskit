// S1's self-checks (plan-m4 8 "GM5", 7): path tracing's next-event estimation against its
// BSDF sampling and their MIS, on the direct and the caustic components, the photon walk's
// caustic against path tracing, and their estimators' A/A calibration; and the runner every
// S1 check shares (checks.h). Phong's chi^2 is a unit test (test_s1.cpp).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "checks.h"

namespace cskref {
namespace {

// The caustic as photons see it: a map with the library's default radius, clipped to the
// pixel's footprint as a hybrid's lookup is (CK20 6.1; MRS integrator.cpp:836), so a kernel
// stays within a pixel of its photon; looked up at one uniform point a pixel; empty if a
// build failed.
Image photon_image(csk::Device const& dev, S1 const& s, uint32_t photons, uint32_t seed) {
    csk::PhotonMap const map = photon_map(dev, s, photons, seed);
    if (!map)
        return {};
    MapView const view = map.view<csk::RgbPhoton>();
    Image img(S1::kRes * S1::kRes);
    parallel_for(static_cast<uint32_t>(img.size()), [&](uint32_t p) {
        Rng rng(seed, 2, p);
        img[p] = radiance(view, s.floor.albedo, s.pixel(p, {rng.uniform(), rng.uniform()}),
                          csk::Kernel::Uniform, s.sensor_size / S1::kRes);
    });
    return img;
}

// The estimators the checks compare, in the enum's order: on shadow()'s scene its direct
// component, on caustic()'s, moving, its caustic, and on shadow()'s again its caustic
// through the sphere.
enum : std::size_t {
    DirectNee,
    DirectBsdf,
    DirectMis,
    CausticNee,
    CausticBsdf,
    CausticMis,
    CausticPhotons,
    SpherePt,
    SpherePhotons
};
std::vector<Estimator> estimators(Sizes z) {
    S1 const sphere = S1::shadow();
    S1 caustic = S1::caustic();
    caustic.velocity = {0.5f, 0.0f, 0.0f};
    csk::Device const dev = new_device();
    auto const pt = [](S1 const& s, Component c, Strategy st, uint32_t spp) {
        return [=](uint32_t seed) { return pt_image(s, c, st, spp, seed); };
    };
    auto const photons = [=](S1 const& s) {
        return [=](uint32_t seed) { return photon_image(dev, s, z.photons, seed); };
    };
    return {
        {"direct, NEE", pt(sphere, Component::Direct, Strategy::Light, z.spp_direct)},
        {"direct, BSDF", pt(sphere, Component::Direct, Strategy::Bsdf, z.spp_direct)},
        {"direct, MIS", pt(sphere, Component::Direct, Strategy::Mis, z.spp_direct)},
        {"caustic, NEE", pt(caustic, Component::Caustic, Strategy::Light, z.spp_caustic)},
        {"caustic, BSDF", pt(caustic, Component::Caustic, Strategy::Bsdf, z.spp_caustic)},
        {"caustic, MIS", pt(caustic, Component::Caustic, Strategy::Mis, z.spp_caustic)},
        {"caustic, photons", photons(caustic)},
        {"sphere, PT", pt(sphere, Component::Caustic, Strategy::Mis, z.spp_caustic)},
        {"sphere, photons", photons(sphere)},
    };
}

// An estimator's region sums over `seeds` seeds from `first`, and their mean image.
struct Run {
    stats::Sums sums;
    Image mean = Image(S1::kRes * S1::kRes);
};
Run run(Estimator const& e, std::vector<stats::Region> const& regions, uint32_t first,
        uint32_t seeds) {
    Run r;
    auto const image = [&](uint32_t seed) {
        Image img = e.image(seed);
        for (std::size_t i = 0; i < img.size(); ++i)
            r.mean[i] = r.mean[i] + img[i] / static_cast<float>(seeds);
        return img;
    };
    r.sums = stats::sums(image, S1::kRes, regions, first, seeds);
    return r;
}

// pt_image's sample index p * spp + k stays below 2^32 up to 4096 times CI's samples.
bool scale_ok(char const* mode, uint32_t scale) {
    if (scale >= 1 && scale <= 4096)
        return true;
    std::fprintf(stderr, "cskref %s: a scale from 1 to 4096\n", mode);
    return false;
}

// Every pair's p over the regions, and the ratio of means of its total and c.report's regions.
void compare(std::vector<double>& p, Check const& c, char const* a, stats::Sums const& sa,
             char const* b, stats::Sums const& sb) {
    std::vector<double> const q = stats::welch_p(sa, sb);
    stats::Ratio const r = stats::ratio(sa[0], sb[0]);
    std::printf("  %s / %s: total %.4f +- %.4f, smallest p %.3g of %zu regions judged\n", a, b, r.r,
                r.ci95, *std::min_element(q.begin(), q.end()), q.size());
    for (auto [k, name] : c.report) {
        stats::Ratio const rk = stats::ratio(sa[k], sb[k]);
        std::printf("    %s: %.4f +- %.4f\n", name, rk.r, rk.ci95);
    }
    p.insert(p.end(), q.begin(), q.end());
}

// The A/A calibration on `pairs` pairs of 32-seed sets at `scale` times CI's samples.
int calibrate(char const* mode, Args args, std::vector<Estimator> (*estimators)(Sizes),
              std::vector<stats::Region> const& regions) {
    uint32_t const pairs = args.count(0, 100), scale = args.count(1, 1), seeds = 32;
    if (!scale_ok(mode, scale))
        return 2;
    if (!pairs || pairs > stats::max_pairs(seeds)) {
        std::fprintf(stderr, "cskref %s aa: from 1 to %u pairs\n", mode, stats::max_pairs(seeds));
        return 2;
    }
    std::printf("%s, %ux CI's samples\n", mode, scale);
    bool const ok = stats::aa_all(estimators(Sizes{}.scaled(scale)), args.at(2, ""), S1::kRes,
                                  regions, pairs, seeds);
    return ok ? 0 : 1;
}

} // namespace

int run_checks(char const* mode, Args args, std::vector<Estimator> (*estimators)(Sizes),
               std::vector<Check> const& checks, std::vector<stats::Region> const& regions,
               std::function<bool(Sizes)> const& gate) {
    if (!std::strcmp(args.at(0, ""), "aa"))
        return calibrate(mode, {args.n - 1, args.v + 1}, estimators, regions);
    bool const smoke = !std::strcmp(args.at(0, ""), "smoke");
    uint32_t const seeds = smoke ? 2 : 32, scale = smoke ? 1 : args.count(0, 1);
    if (!scale_ok(mode, scale))
        return 2;
    Sizes const z = Sizes{}.scaled(scale);
    bool ok = !gate || gate(z);
    std::vector<Estimator> const e = estimators(z);
    std::vector<Run> r;
    for (std::size_t i = 0; i < e.size(); ++i)
        r.push_back(run(e[i], regions, 1 + static_cast<uint32_t>(i) * seeds, seeds));
    for (Check const& c : checks) {
        std::printf("%s, %u seeds each\n", c.name, seeds);
        std::vector<double> p;
        for (auto [a, b] : c.pairs)
            compare(p, c, e[a].name, r[a].sums, e[b].name, r[b].sums);
        bool edges = true;
        for (std::size_t k : c.edges) {
            double const ep = stats::edge_peak(r[k].mean, S1::kRes, S1::kRes / 8);
            std::printf("    %s's edge: %.2g of its peak\n", e[k].name, ep);
            edges = edges && ep <= 1e-4;
        }
        bool const pass = stats::bonferroni(p) && edges;
        std::printf("  %s (Bonferroni over %zu regions, family alpha 0.01%s)\n",
                    pass ? "passed" : "FAILED", p.size(), c.edges.empty() ? "" : "; edges <= 1e-4");
        ok = ok && pass;
    }
    return ok || smoke ? 0 : 1;
}

int s1(Args args) {
    return run_checks(
        "s1", args, estimators,
        {
            {"direct: NEE, BSDF sampling and MIS",
             {{DirectNee, DirectBsdf}, {DirectMis, DirectNee}, {DirectMis, DirectBsdf}},
             {}},
            {"caustic: NEE, BSDF sampling and MIS at the caster",
             {{CausticNee, CausticBsdf}, {CausticMis, CausticNee}, {CausticMis, CausticBsdf}},
             {}},
            {"caustics: photons against path tracing",
             {{CausticPhotons, CausticMis}, {SpherePhotons, SpherePt}},
             {CausticMis, SpherePt}},
        },
        stats::grid(S1::kRes, 8)); // 16 px bins
}

} // namespace cskref

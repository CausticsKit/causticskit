// S1's self-checks (plan-m4 8 "GM5", 7): path tracing's next-event estimation against its
// BSDF sampling and their MIS, on the direct and the caustic components, the photon walk's
// caustic against path tracing, and their estimators' A/A calibration. Phong's chi^2 is a
// unit test (test_s1.cpp).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "pt.h"
#include "stats.h"

namespace ocref {
namespace {

using Image = std::vector<Vec3f>;

// The caustic as photons see it: a map with the library's default radius, clipped to the
// pixel's footprint as a hybrid's lookup is (CK20 6.1; MRS integrator.cpp:836), so a kernel
// stays within a pixel of its photon; looked up at one uniform point a pixel; empty if a
// build failed.
Image photon_image(oc::Device const& dev, S1 const& s, uint32_t photons, uint32_t seed) {
    oc::Guide const guide = power_guide(dev, oc::pi<float> * s.light.area() * max_component(s.le));
    oc::PhotonMap map(dev);
    if (!guide || !map.build(trace(dev, guide.view(), s, photons, seed), oc::Radius::knn()))
        return {};
    MapView const view = map.view<oc::RgbPhoton>();
    Image img(S1::kRes * S1::kRes);
    parallel_for(static_cast<uint32_t>(img.size()), [&](uint32_t p) {
        Rng rng(seed, 2, p);
        img[p] = radiance(view, s.floor.albedo, s.pixel(p, {rng.uniform(), rng.uniform()}),
                          oc::Kernel::Uniform, s.sensor_size / S1::kRes);
    });
    return img;
}

struct Estimator {
    char const* name;
    std::function<Image(uint32_t seed)> image;
};

// CI's samples a seed; the milestone runs multiply them (plan-m4 7, power).
struct Sizes {
    uint32_t spp_direct = 16, spp_caustic = 64, photons = 1u << 18;
    Sizes scaled(uint32_t k) const { return {spp_direct * k, spp_caustic * k, photons * k}; }
};

// The estimators the checks compare, in the enum's order: on C2's scene its direct component,
// on C3's, moving, its caustic, and on C2's again its caustic through the sphere.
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
    oc::Device const dev = new_device();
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

std::vector<stats::Region> const regions = stats::grid(S1::kRes, 8); // 16 px bins

// An estimator's region sums over `seeds` seeds from `first`, and their mean image.
struct Run {
    stats::Sums sums;
    Image mean = Image(S1::kRes * S1::kRes);
};
Run run(Estimator const& e, uint32_t first, uint32_t seeds) {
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
bool scale_ok(uint32_t scale) {
    if (scale >= 1 && scale <= 4096)
        return true;
    std::fprintf(stderr, "ocref s1: a scale from 1 to 4096\n");
    return false;
}

// Every pair's p over the regions, and its total's ratio of means.
void compare(std::vector<double>& p, char const* a, stats::Sums const& sa, char const* b,
             stats::Sums const& sb) {
    std::vector<double> const q = stats::welch_p(sa, sb);
    stats::Ratio const r = stats::ratio(sa[0], sb[0]);
    std::printf("  %s / %s: total %.4f +- %.4f, smallest p %.3g of %zu regions judged\n", a, b, r.r,
                r.ci95, *std::min_element(q.begin(), q.end()), q.size());
    p.insert(p.end(), q.begin(), q.end());
}

} // namespace

// The checks at 32 seeds an estimator, each its own, at `scale` times CI's samples;
// `smoke` runs 2 seeds and gates nothing, for the sanitizers' builds. Against photons, the
// path-traced image's edge must be at most 1e-4 of its peak, so the totals are exact.
int s1(Args args) {
    bool const smoke = !std::strcmp(args.at(0, ""), "smoke");
    uint32_t const seeds = smoke ? 2 : 32, scale = smoke ? 1 : args.count(0, 1);
    if (!scale_ok(scale))
        return 2;
    std::vector<Estimator> const e = estimators(Sizes{}.scaled(scale));
    std::vector<Run> r;
    for (std::size_t i = 0; i < e.size(); ++i)
        r.push_back(run(e[i], 1 + static_cast<uint32_t>(i) * seeds, seeds));
    struct Check {
        char const* name;
        std::vector<std::pair<std::size_t, std::size_t>> pairs;
        bool photons; // its pairs are photons against path tracing
    };
    Check const checks[] = {
        {"direct: NEE, BSDF sampling and MIS",
         {{DirectNee, DirectBsdf}, {DirectMis, DirectNee}, {DirectMis, DirectBsdf}},
         false},
        {"caustic: NEE, BSDF sampling and MIS at the caster",
         {{CausticNee, CausticBsdf}, {CausticMis, CausticNee}, {CausticMis, CausticBsdf}},
         false},
        {"caustics: photons against path tracing",
         {{CausticPhotons, CausticMis}, {SpherePhotons, SpherePt}},
         true},
    };
    bool ok = true;
    for (Check const& c : checks) {
        std::printf("%s, %u seeds each\n", c.name, seeds);
        std::vector<double> p;
        bool edges = true;
        for (auto [a, b] : c.pairs) {
            compare(p, e[a].name, r[a].sums, e[b].name, r[b].sums);
            if (c.photons) {
                double const ep = stats::edge_peak(r[b].mean, S1::kRes, S1::kRes / 8);
                std::printf("    %s's edge: %.2g of its peak\n", e[b].name, ep);
                edges = edges && ep <= 1e-4;
            }
        }
        bool const pass = stats::bonferroni(p) && edges;
        std::printf("  %s (Bonferroni over %zu regions, family alpha 0.01%s)\n",
                    pass ? "passed" : "FAILED", p.size(), c.photons ? "; edges <= 1e-4" : "");
        ok = ok && pass;
    }
    return ok || smoke ? 0 : 1;
}

// The A/A calibration of S1's estimators, or those whose names hold `only`, on `pairs` pairs
// of 32-seed sets at `scale` times CI's samples.
int s1_aa(Args args) {
    uint32_t const pairs = args.count(0, 100), scale = args.count(1, 1), seeds = 32;
    uint32_t const most = ((1u << 16) - 1) / (2 * seeds); // the Rng's seeds stay below 2^16
    char const* const only = args.at(2, "");
    if (!scale_ok(scale))
        return 2;
    if (!pairs || pairs > most) {
        std::fprintf(stderr, "ocref s1 aa: from 1 to %u pairs\n", most);
        return 2;
    }
    bool ok = true;
    for (Estimator const& est : estimators(Sizes{}.scaled(scale))) {
        if (!std::strstr(est.name, only))
            continue;
        stats::Calibration const c =
            stats::aa(est.name, est.image, S1::kRes, regions, pairs, seeds);
        std::printf("%s A/A, %ux CI's samples: %u pairs, %u red; Kolmogorov p %.3g over %zu "
                    "p-values: %s\n",
                    est.name, scale, pairs, c.red, c.ks, c.n, c.pass ? "passed" : "FAILED");
        ok = ok && c.pass;
    }
    return ok ? 0 : 1;
}

} // namespace ocref

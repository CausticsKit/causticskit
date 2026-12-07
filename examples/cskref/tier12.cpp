// Tiers 1 and 2 on S0, and C1 (PLAN.md 4.6, 9), with library defaults only: csk::RgbPhoton
// records, Power emission, the library's radii, kernels and lookups.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"
#include "stats.h"

namespace cskref {

// Tier 1: one pass, a map with the library's default radius (the distance to the 16th
// nearest photon), and one gather per pixel with Jensen's cone filter [Jen01c 2.3.2].
int tier1(Args args) {
    char const* const path = args.at(0, "tier1.pfm");
    csk::Device const dev = new_device();
    Scene const s;
    csk::Guide const guide = power_guide(dev, s.power());
    csk::PhotonMap map(dev);
    if (!guide || !map.build(trace(dev, guide.view(), s, 1u << 18, 1, 0), csk::Radius::knn()))
        return 1;
    MapView const view = map.view<csk::RgbPhoton>();
    std::vector<Vec3f> img = pixels();
    for (Vec3f& x : img)
        x = radiance(view, s.albedo, x, csk::Kernel::Cone);
    std::printf("tier 1: %u photons stored, %s\n", map.size(), path);
    return map.size() > 0 && write_pfm(path, img, kRes) ? 0 : 1; // the scene has a caustic
}

int tier2(Args args) {
    char const* const path = args.at(0, "tier2.pfm");
    uint32_t const passes = args.count(1, 64);
    csk::Device const dev = new_device();
    Scene const s;
    csk::Guide guide = power_guide(dev, s.power());
    if (!guide)
        return 1;
    std::vector<Vec3f> const xs = pixels();
    std::vector<Vec3f> img(xs.size());
    bool const ok = progressive(dev, guide, s, xs, 0.45f, 2.0f / 3.0f, passes, 1u << 16, 1,
                                [&](uint32_t n, std::vector<Vec3f> const& sum, MapView const&) {
                                    for (std::size_t i = 0; i < img.size(); ++i)
                                        img[i] = sum[i] / static_cast<float>(n);
                                });
    std::printf("tier 2: %u passes, %s\n", passes, path);
    return ok && write_pfm(path, img, kRes) ? 0 : 1;
}

// C1 on tier 2, at alpha 2/3 and 1.
int c1(Args args, char const* name, csk::Guide (*guide)(csk::Device const&, Scene const&)) {
    uint32_t const seeds = args.count(0, 16);
    Scene const s;
    C1 const c(s);
    double mse[2][9] = {}; // after 1, 2, 4, ..., 256 passes
    csk::Device const dev = new_device();
    float const alphas[2] = {2.0f / 3.0f, 1.0f};
    for (int a = 0; a < 2; ++a)
        for (uint32_t seed = 1; seed <= seeds; ++seed) {
            csk::Guide g = guide(dev, s);
            if (!g || !progressive(dev, g, s, c.xs, static_cast<float>(C1::r0), alphas[a],
                                   C1::passes, C1::photons, seed,
                                   [&](uint32_t n, std::vector<Vec3f> const& sum, MapView const&) {
                                       stats::checkpoint(mse[a], seeds, n, sum, c.L);
                                   }))
                return 1;
        }

    std::printf("%s: %zu points, %u seeds, %u photons a pass, r0 %g\npasses  rmse(2/3)  rmse(1)\n",
                name, c.xs.size(), seeds, C1::photons, C1::r0);
    for (int j = 0; j < 9; ++j)
        std::printf("%6u  %9.5f  %7.5f\n", 1u << j, std::sqrt(mse[0][j]), std::sqrt(mse[1][j]));
    double const b2 = c.bias2(), plateau = std::sqrt(mse[1][8] / b2);
    bool const ok = stats::slope_ok("alpha 2/3", mse[0]) && std::abs(plateau - 1.0) <= 0.1;
    std::printf("alpha 1: rmse %.5f over the kernel's bias %.5f: %.3f, 1 +- 0.1 expected\n%s\n",
                std::sqrt(mse[1][8]), std::sqrt(b2), plateau, ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}

int c1(Args args) {
    return c1(args, "C1",
              [](csk::Device const& dev, Scene const& s) { return power_guide(dev, s.power()); });
}

} // namespace cskref

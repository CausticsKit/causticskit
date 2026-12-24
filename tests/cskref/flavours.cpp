// Two more lookups on S0, the mirror scene (s0.h): Jensen's caustic map with the k nearest
// photons, and C1, the convergence check, through csk::KList<3>.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"
#include "stats.h"

namespace cskref {

// Jensen's caustic map [Jen01c 2.3]: a map without radii, and at each pixel up to k nearest
// photons within r_max, over the area pi r^2 they fill (eq. 2.8). k = 60 and r_max are from
// Jen01c 2.5.1, whose 0.15 in a box 5 deep is scaled to S0's 8-wide view.
int caustic_map_knn(Args args) {
    char const* const path = args.at(0, "caustic_map_knn.pfm");
    csk::Device const dev = new_device();
    Scene const s{};
    csk::Guide const guide = power_guide(dev, s.power());
    csk::PhotonMap map(dev);
    if (!guide || !map.build(trace(dev, guide.view(), s, 1u << 18, 1, 0), csk::Radius::per_query()))
        return 1;
    MapView const view = map.view<csk::RgbPhoton>();
    uint32_t const k = 60;
    float const r_max = 0.24f;
    std::vector<csk::HeapEntry> heap(k);
    auto const estimate = [&](Vec3f x) {
        Vec3f sum{};
        float const r2 = csk::gather_knn(view, csk::Query{x}, k, r_max, heap.data(),
                                         [&](uint32_t i, float) { sum = sum + view[i].flux; });
        return sum * (s.albedo / csk::pi<float> / (csk::pi<float> * r2));
    };
    std::vector<Vec3f> img = pixels();
    for (Vec3f& x : img)
        x = estimate(x);
    C1 const c(s);
    std::vector<Vec3f> est(c.xs.size());
    std::transform(c.xs.begin(), c.xs.end(), est.begin(), estimate);
    double e2 = 0;
    stats::checkpoint(&e2, 1, 1, est, c.L);
    // For Poisson photons, pi r^2 times their density is Gamma(k, 1), so the estimate's relative
    // MSE is (k + 2) / ((k - 1)(k - 2)) (our derivation).
    double const rmse = std::sqrt(e2), expected = std::sqrt((k + 2.0) / ((k - 1.0) * (k - 2.0)));
    std::printf(
        "caustic map knn: %u photons stored, rmse %.4f at C1's %zu points (%.4f expected, at "
        "most 1.5x), %s\n",
        map.size(), rmse, c.xs.size(), expected, path);
    return rmse <= 1.5 * expected && write_pfm(path, img, kRes) ? 0 : 1;
}

// C1 at alpha 2/3 through csk::KList<3> [Kern23 3.8], beside the full gather that the list
// samples. The kernel is Cone because S0's photons carry equal flux, so under Uniform any 3
// would replay the gather's sum. A list is unbiased given the photons, so its MSE is the
// gather's plus the list's own variance. While n >> K that variance is near constant per pass,
// so the excess falls as 1/N (our derivation).
int c1_klist(Args args) {
    uint32_t const seeds = args.count(0, 16);
    Scene const s{};
    C1 const c(s);
    auto const points = static_cast<uint32_t>(c.xs.size());
    float const f = s.albedo / csk::pi<float>;
    double mse[2][9] = {}; // of the list and of the gather after 1, 2, 4, ..., 256 passes
    csk::Device const dev = new_device();
    csk::Guide guide = power_guide(dev, s.power());
    if (!guide)
        return 1;
    for (uint32_t seed = 1; seed <= seeds; ++seed) {
        std::vector<Vec3f> sum(points), gsum(points);
        if (!ppm(dev, guide, s, static_cast<float>(C1::r0), 2.0f / 3.0f, C1::passes, C1::photons,
                 seed, [&](uint32_t k, MapView const& view) {
                     for (uint32_t i = 0; i < points; ++i) {
                         csk::KList<3> list{((seed - 1) * C1::passes + k) * points + i};
                         csk::gather(view, csk::Query{c.xs[i]}, csk::Kernel::Cone, list);
                         list.replay([&](uint32_t j, float w) {
                             sum[i] = sum[i] + view[j].flux * (f * w);
                         });
                         gsum[i] = gsum[i] + radiance(view, s.albedo, c.xs[i], csk::Kernel::Cone);
                     }
                     stats::checkpoint(mse[0], seeds, k + 1, sum, c.L);
                     stats::checkpoint(mse[1], seeds, k + 1, gsum, c.L);
                 }))
            return 1;
    }

    std::printf("C1, KList<3>: %u points, %u seeds, %u photons a pass, r0 %g\n"
                "passes  rmse(list)  rmse(gather)\n",
                points, seeds, C1::photons, C1::r0);
    double excess[9];
    for (int j = 0; j < 9; ++j) {
        excess[j] = mse[0][j] - mse[1][j];
        std::printf("%6u  %10.5f  %12.5f\n", 1u << j, std::sqrt(mse[0][j]), std::sqrt(mse[1][j]));
    }
    bool const gather = stats::slope_ok("alpha 2/3", mse[1]);
    double const slope = stats::slope(excess);
    bool const ok = gather && std::abs(slope + 0.5) <= 0.05;
    std::printf("the lists' excess: slope %.3f, -1/2 +- 0.05 expected\n%s\n", slope,
                ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}

} // namespace cskref

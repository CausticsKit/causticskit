// C1: progressive photon mapping on S0, the mirror scene (s0.h), converges to the exact caustic.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"
#include "stats.h"

namespace cskref {

// Runs C1 at alpha 2/3, where the RMSE slope must be -1/3, and at alpha 1, where the RMSE must
// settle at the kernel's bias.
int c1(Args args, char const* name, csk::Guide (*guide)(csk::Device const&, Scene const&)) {
    uint32_t const seeds = args.count(0, 16);
    Scene const s{};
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

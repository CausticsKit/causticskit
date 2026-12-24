// Progressive photon mapping [HJ09]. Each pass stores new photons in a new map whose
// one radius shrinks [KZ11 eq. 15, alpha 2/3 as KD13]; a pixel's estimate is the passes'
// average, which converges to the caustic [KZ11 eq. 7].
#include <causticskit/causticskit.hpp>

#include <cstdio>
#include <vector>

#include "scene.h"

int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 16, passes = 32;
    csk::Device const dev{csk::DeviceDesc()};
    csk::PhotonDeposits<csk::RgbPhoton> deposits(dev); // each build takes its deposits
    csk::PhotonMap map(dev);
    std::vector<csk::Vec3f> img(scene::kPixels);
    for (uint32_t k = 0; k < passes; ++k) {
        {
            auto block = deposits.block(0);
            for (uint32_t i = 0; i < n; ++i)
                s.emit(k, i, n, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                    block.push({x}, {wi, flux});
                });
        }
        // r0 = 0.45, the scene's choice: larger is smoother at first, smaller sharper.
        if (!map.build(deposits, csk::Radius::global(0.45f, 2.0f / 3.0f, k)))
            return util::fail(dev);
        auto const view = map.view<csk::RgbPhoton>();
        float const f = s.albedo / (csk::pi<float> * static_cast<float>(passes));
        for (uint32_t i = 0; i < scene::kPixels; ++i)
            csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Uniform,
                        [&](uint32_t j, float w) { img[i] = img[i] + view[j].flux * (w * f); });
    }
    std::printf("%u passes: progressive.pfm\n", passes);
    return util::write_pfm("progressive.pfm", img, scene::kRes, scene::kRes) ? 0 : 1;
}

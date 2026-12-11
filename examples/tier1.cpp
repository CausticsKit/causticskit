// Tier 1: a caustic map [Jen01c 2.1]. Photons from the light are stored where the mirror throws
// them on the floor, one map is built, and each pixel gathers its photons with the library's
// default radius and Jensen's cone filter.
#include <causticskit/causticskit.hpp>

#include <cstdio>
#include <vector>

#include "scene.h"

int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 18;
    csk::Device const dev{csk::DeviceDesc()};
    csk::PhotonDeposits<csk::RgbPhoton> photons(dev);
    {
        auto block = photons.block(0); // a block a work item, one thread at a time
        for (uint32_t i = 0; i < n; ++i)
            s.emit(0, i, n, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                block.push({x}, {wi, flux});
            });
    }
    csk::PhotonMap map(dev);
    if (!map.build(photons, csk::Radius::knn()))
        return scene::fail(dev);

    // The floor's radiance: its BSDF, albedo / pi, times each photon's flux and weight.
    auto const view = map.view<csk::RgbPhoton>();
    std::vector<csk::Vec3f> img(scene::kPixels);
    for (uint32_t i = 0; i < scene::kPixels; ++i)
        csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Cone, [&](uint32_t j, float w) {
            img[i] = img[i] + view[j].flux * (w * s.albedo / csk::pi<float>);
        });
    std::printf("%u photons stored: tier1.pfm\n", map.size());
    return map.size() > 0 && scene::write_pfm("tier1.pfm", img) ? 0 : 1;
}

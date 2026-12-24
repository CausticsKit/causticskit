// Motion blur [CJ02]: the light and the mirror move along x over the shutter and the
// camera follows them, so the exact image is caustic_map.cpp's still caustic, which photons without
// times would smear by the travel. Each photon path takes a time of its own, the build sets each
// deposit's time kernel from its neighbours in time, and a pixel averages lookups across the
// shutter.
#include <causticskit/causticskit.hpp>

#include <cstdio>
#include <vector>

#include "scene.h"

int main() {
    scene::Scene const s{};
    float const travel = 2.0f; // along x, of the light, the mirror and the camera
    uint32_t const n = 1u << 18, times = 8;
    csk::Device const dev{csk::DeviceDesc()};
    csk::DepositsDesc desc;
    desc.timed = true;
    csk::PhotonDeposits<csk::RgbPhoton> deposits(dev, desc);
    {
        auto block = deposits.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            util::Rng rng(0, i);
            float const t = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
            scene::Scene at = s;
            at.light.x += travel * (t - 0.5f);
            at.centre.x += travel * (t - 0.5f);
            // h = 0: every path meets what moves, so the build sets its width.
            at.walk(scene::Scene::uniform_sphere(u1, u2),
                    csk::Vec3f(s.power() / static_cast<float>(n)),
                    [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                        block.push({x}, {wi, flux}, csk::PhotonTime{t, 0.0f});
                    });
        }
    }
    csk::PhotonMap map(dev);
    if (!map.build(deposits, csk::Radius::knn())) // timed: Knn only
        return util::fail(dev);

    auto const view = map.view<csk::RgbPhoton>();
    std::vector<csk::Vec3f> img(scene::kPixels);
    for (uint32_t i = 0; i < scene::kPixels; ++i)
        for (uint32_t j = 0; j < times; ++j) {
            float const u = (static_cast<float>(j) + 0.5f) / times;
            csk::Query q{s.pixel(i) + csk::Vec3f{travel * (u - 0.5f), 0.0f, 0.0f}};
            q.time = u;
            csk::gather(view, q, csk::Kernel::Cone, [&](uint32_t d, float w) {
                img[i] = img[i] + view[d].flux * (w * s.albedo / csk::pi<float> / times);
            });
        }
    std::printf("%u photons stored: motion.pfm\n", map.size());
    return map.size() > 0 && util::write_pfm("motion.pfm", img, scene::kRes, scene::kRes) ? 0 : 1;
}

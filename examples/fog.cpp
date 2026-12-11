// Tier 5, a volume caustic by volume points [Sik25 4.1-4.2]: fog fills z < 0.8, below the
// mirror, and the camera looks down through it. Each photon is stored at its first collision in
// the fog, in a map of volume points, and each pixel's ray gathers the ones near it by the beam
// radiance estimate [Jar08 eq. 21]. The image is the fog's in-scattering of the mirror's light
// alone.
#include <causticskit/causticskit.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "scene.h"

int main() {
    scene::Scene const s{};
    float const top = 0.8f, sigma_s = 0.5f, sigma_t = 0.6f, g = 0.3f;
    uint32_t const n = 1u << 20;
    csk::Device const dev{csk::DeviceDesc()};
    csk::PhotonDeposits<csk::RgbPhoton> points(dev);
    {
        auto block = points.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            scene::Rng rng(0, i);
            float const u1 = rng.uniform(), u2 = rng.uniform(), u3 = rng.uniform();
            s.walk(scene::Scene::uniform_sphere(u1, u2),
                   csk::Vec3f(s.power() / static_cast<float>(n)),
                   [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                       // Back from the floor to the fog's top, then the first collision at a
                       // distance of pdf sigma_t exp(-sigma_t d). A record holds Phi / c,
                       // c = sigma_t for a walk that stores at every collision.
                       float const d = -std::log(1.0f - u3) / sigma_t, len = top / wi.z;
                       if (d < len)
                           block.push({x + wi * (len - d)}, {wi, flux / sigma_t});
                   });
        }
    }
    csk::PhotonMap map(dev);
    if (!map.build(points, csk::Radius::knn(32))) // radii from the 32 nearest [Jar08 4]
        return scene::fail(dev);

    auto const view = map.view<csk::RgbPhoton>();
    csk::HgMedium const fog{csk::Vec3f(sigma_s), csk::Vec3f(sigma_t), g};
    std::vector<csk::Vec3f> img(scene::kPixels);
    for (uint32_t i = 0; i < scene::kPixels; ++i) {
        // Down from the fog's top: above it the air is clear.
        csk::RayQuery const q{
            s.pixel(i) + csk::Vec3f{0.0f, 0.0f, top}, {0.0f, 0.0f, -1.0f}, 0.0f, top};
        csk::gather_ray(view, q, csk::Kernel::Biweight, [&](uint32_t j, float t, float w) {
            img[i] = img[i] + fog(view[j], t, q) * w;
        });
    }
    std::printf("%u photons stored: fog.pfm\n", map.size());
    return map.size() > 0 && scene::write_pfm("fog.pfm", img) ? 0 : 1;
}

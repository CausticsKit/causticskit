// Tier 3: tier 2 with guided emission [CK20 4-5]. A Pairs guide aims the light's photons at the
// mirror, and the lookups credit each photon's guide cell with what it adds to a pixel, so the
// guide learns which directions reach the caustic: later passes store more photons.
#include <causticskit/causticskit.hpp>

#include <cstdio>
#include <vector>

#include "scene.h"

int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 16, passes = 16;
    csk::Device const dev{csk::DeviceDesc()};

    // One pair [CK20 4.1]: the light and the mirror's bounding sphere. A lone pair's prior is 1.
    CSKEmitter const light{0, 0};
    CSKCaster const mirror{1, {s.centre.x, s.centre.y, s.centre.z}, csk::length(s.u + s.v)};
    float const prior = 1.0f;
    csk::Guide guide(dev);
    if (!guide.build(csk::GuideDesc::pairs(&light, 1, &mirror, 1, &prior)))
        return scene::fail(dev);

    csk::PhotonDeposits<csk::RgbPhoton> photons(dev);
    csk::PhotonMap map(dev);
    std::vector<csk::Vec3f> img(scene::kPixels);
    uint32_t first = 0;
    for (uint32_t k = 0; k < passes; ++k) {
        if (k > 0 && !guide.update(k)) // folds in the credits so far
            return scene::fail(dev);
        csk::guide::GuideView const g = guide.view();
        {
            auto block = photons.block(0);
            for (uint32_t i = 0; i < n; ++i) {
                scene::Rng rng(k, i);
                csk::Vec2f const u_point{rng.uniform(), rng.uniform()};
                csk::Vec2f const u_dir{rng.uniform(), rng.uniform()};
                csk::guide::Sample const l = csk::guide::sample(g, i, u_point, u_dir);
                if (!l)
                    continue;
                csk::guide::Aim const a = csk::guide::aim(g, l, s.light);
                s.walk(a.dir, csk::Vec3f(s.intensity * a.power_scale / static_cast<float>(n)),
                       [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                           block.push({x}, {wi, flux, l.id});
                       });
            }
        }
        if (!map.build(photons, csk::Radius::global(0.45f, 2.0f / 3.0f, k)))
            return scene::fail(dev);
        auto const view = map.view<csk::RgbPhoton>();
        csk::guide::FeedbackView const feedback = guide.feedback();
        float const f = s.albedo / csk::pi<float>;
        csk::Luminance const rec709{{0.2126f, 0.7152f, 0.0722f}};
        for (uint32_t i = 0; i < scene::kPixels; ++i)
            csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Uniform,
                        [&](uint32_t j, float w) {
                            csk::Vec3f const c = view[j].flux * (w * f); // this pass's
                            csk::guide::credit(feedback, csk::guide::Channel::Surface,
                                               view[j].guide, rec709(c));
                            img[i] = img[i] + c / static_cast<float>(passes);
                        });
        if (k == 0)
            first = map.size();
    }
    // A quarter of the first pass's photons reach the mirror: a learning guide stores twice that.
    std::printf("photons stored: %u in the first pass, %u in the last\n", first, map.size());
    if (map.size() <= 2 * first)
        return 1;
    return scene::write_pfm("tier3.pfm", img) ? 0 : 1;
}

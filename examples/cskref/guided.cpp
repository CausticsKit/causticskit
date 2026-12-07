// Tier 3 on S0: a Pairs guide aims the light's photons at the mirror and learns from the
// lookups which of its directions reach the caustic [CK20 4-5]; and C1 under it (plan-m4 6.2).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"

namespace cskref {

// One pair [CK20 4.1]: the light and the mirror's bounding sphere, which holds the light, so
// guide::aim's cone is the whole sphere. A lone pair's prior normalises to 1, so it needs no
// guide::ck20_prior.
csk::Guide pairs_guide(csk::Device const& dev, Scene const& s) {
    CSKEmitter const light{0, 0};
    CSKCaster const mirror{static_cast<uint32_t>(Surface::Mirror),
                           {s.centre.x, s.centre.y, s.centre.z},
                           csk::length(s.u + s.v)};
    float const prior = 1.0f;
    csk::Guide g(dev);
    return g.build(csk::GuideDesc::pairs(&light, 1, &mirror, 1, &prior)) ? g : csk::Guide();
}

// Tier 2 with a Pairs guide, which learns from the lookups (s0.h's trace, radiance and ppm).
// Photons that miss the mirror store nothing, and about a quarter of the first pass's reach it,
// so a guide that learns stores over twice as many in its last pass.
int tier3(Args args) {
    char const* const path = args.at(0, "tier3.pfm");
    uint32_t const passes = args.count(1, 64);
    csk::Device const dev = new_device();
    Scene const s;
    csk::Guide guide = pairs_guide(dev, s);
    if (!guide)
        return 1;
    std::vector<Vec3f> const xs = pixels();
    std::vector<Vec3f> img(xs.size());
    uint32_t first = 0, last = 0; // photons stored
    bool const ok =
        progressive(dev, guide, s, xs, 0.45f, 2.0f / 3.0f, passes, 1u << 16, 1,
                    [&](uint32_t n, std::vector<Vec3f> const& sum, MapView const& view) {
                        if (n == 1)
                            first = view.n;
                        last = view.n;
                        for (std::size_t i = 0; i < img.size(); ++i)
                            img[i] = sum[i] / static_cast<float>(n);
                    });
    bool const learnt = last > 2 * first;
    std::printf("tier 3: %u passes, photons stored %u in the first and %u in the last, %s, %s\n",
                passes, first, last, learnt ? "learnt" : "not learnt", path);
    return ok && (learnt || passes < 2) && write_pfm(path, img, kRes) ? 0 : 1;
}

// A Pairs guide refused memory falls back to Power (PLAN.md 7).
int c1_pairs(Args args) {
    return c1(args, "C1, Pairs", [](csk::Device const& dev, Scene const& s) {
        csk::Guide g = [&] {
            Refusal const refusal(faults.guide);
            return pairs_guide(dev, s);
        }();
        if (g || dev.error() != CSK_ERROR_OUT_OF_MEMORY)
            return g;
        ++faults.failed;
        return power_guide(dev, s.power());
    });
}

} // namespace cskref

// The Pairs guide [CK20 4.1] on S0, the mirror scene (s0.h), and C1, the convergence check of
// progressive passes, with that guide.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "s0.h"

namespace cskref {

// One pair: the light and the mirror's bounding sphere. The sphere contains the light, so
// guide::aim's cone is the whole sphere. A single pair's prior normalises to 1, so
// guide::ck20_prior is not needed.
csk::Guide pairs_guide(csk::Device const& dev, Scene const& s) {
    CSKEmitter const light{0, 0};
    CSKCaster const mirror{static_cast<uint32_t>(Surface::Mirror),
                           {s.centre.x, s.centre.y, s.centre.z},
                           csk::length(s.u + s.v)};
    float const prior = 1.0f;
    csk::Guide g(dev);
    return g.build(csk::GuideDesc::pairs(&light, 1, &mirror, 1, &prior)) ? g : csk::Guide();
}

// C1 with the Pairs guide. If the guide is refused memory, emission falls back to Power.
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

// C5, motion blur on S1 (plan-m4 6.4; PLAN.md 9's C5, Sik19 Fig. 7's setup): C3's light and
// caster translate rigidly under a sensor that tracks them, so over the infinite floor the
// image is C3's, while photons and camera paths each take their own time.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "checks.h"

namespace cskref {
namespace {

// C3's scene moving by v over the shutter, its sensor tracking, its deposits timed.
S1 c5(Vec3f v) {
    S1 s = S1::c3();
    s.velocity = v;
    s.tracking = s.timed = true;
    return s;
}

// Over the shutter the caustic crosses the sensor, 8 bins (plan-m4 6.4: >= 4), so photons
// without their time kernels would blur it off the sensor.
Vec3f const kVelocity{10.0f, 0.0f, 0.0f};

std::vector<Estimator> estimators(Sizes z) {
    S1 const s = c5(kVelocity);
    csk::Device const dev = new_device();
    return {
        {"C5, hybrid",
         [=](uint32_t seed) { return hybrid_image(dev, s, Component::Caustic, z, seed); }},
        caustic_pt("C5, path tracing", s, z),
        caustic_pt("C3, path tracing", S1::c3(), z),
    };
}

// The total, then 8 strips of whole rows along v: a deposit's time kernel moves its mass along
// v alone, so no strip loses any but past the sensor's ends (plan-m4 6.4).
std::vector<stats::Region> strips() {
    std::vector<stats::Region> r{{0, 0, S1::kRes, S1::kRes}};
    for (int y = 0; y < S1::kRes; y += S1::kRes / 8)
        r.push_back({0, y, S1::kRes, y + S1::kRes / 8});
    return r;
}

// The pilot (plan-m4 6.4): how far the time kernels reach along v, in pixels, over the
// hybrid's first map.
bool pilot(Sizes z) {
    S1 const s = c5(kVelocity);
    csk::Device const dev = new_device();
    csk::PhotonMap const map = photon_map(dev, s, z.photons, 1);
    MapView const m = map.view<csk::RgbPhoton>();
    if (!m.times) // a failed build, or an untimed one
        return false;
    double mean = 0.0, max = 0.0;
    for (uint32_t i = 0; i < m.n; ++i) {
        mean += static_cast<double>(m.times[i].h) / m.n;
        max = std::max(max, static_cast<double>(m.times[i].h));
    }
    double const px = static_cast<double>(csk::length(s.velocity) * S1::kRes / s.sensor_size);
    std::printf("v h: mean %.2f px, largest %.2f px\n", px * mean, px * max);
    return true;
}

// --static: C3's hybrid image, bitwise, through deposits timed but still (h 1).
int still() {
    csk::Device const dev = new_device();
    Image const a = hybrid_image(dev, S1::c3(), Component::Caustic, Sizes{}, 1);
    Image const b = hybrid_image(dev, c5(Vec3f(0.0f)), Component::Caustic, Sizes{}, 1);
    bool const ok = !a.empty() && a.size() == b.size() &&
                    !std::memcmp(a.data(), b.data(), a.size() * sizeof(Vec3f));
    std::printf("C5 still: C3's hybrid image through timed deposits, %s\n",
                ok ? "bitwise" : "DIFFERS: FAILED");
    return ok ? 0 : 1;
}

} // namespace

int motion(Args args) {
    if (!std::strcmp(args.at(0, ""), "--static"))
        return still();
    return run_checks("motion", args, estimators,
                      {{"C5: the hybrid, moving, against path tracing, moving", {{0, 1}}, {1}},
                       {"C5: the hybrid, moving, against C3's path tracing", {{0, 2}}, {2}}},
                      strips(), [](Sizes z) {
                          return pilot(z) && sides_carry(c5(kVelocity), {0, 0, S1::kRes, S1::kRes});
                      });
}

} // namespace cskref

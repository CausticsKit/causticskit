// C5, the motion-blur check on S1, the area-light scene (s1.h), after Sik19 Fig. 7. The light
// and caster of C3 (the hybrid against path tracing, hybrid.cpp) translate under a sensor that
// tracks them, so the image is C3's while photons and camera paths each take their own time.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "checks.h"

namespace cskref {
namespace {

// C3's scene moving by v over the shutter, with a tracking sensor and timed deposits.
S1 c5(Vec3f v) {
    S1 s = S1::c3();
    s.velocity = v;
    s.tracking = s.timed = true;
    return s;
}

// Over the shutter the caustic crosses the whole sensor, so photons without time kernels would
// blur it off the sensor.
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

// The whole image, then 8 strips of whole rows along v. A time kernel moves mass along v only,
// so a strip loses none except past the sensor's ends.
std::vector<stats::Region> strips() {
    std::vector<stats::Region> r{{0, 0, S1::kRes, S1::kRes}};
    for (int y = 0; y < S1::kRes; y += S1::kRes / 8)
        r.push_back({0, y, S1::kRes, y + S1::kRes / 8});
    return r;
}

// Prints how far the time kernels reach along v, in pixels, in the first seed's map. False if
// the map has no times.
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

// --static: timed deposits that do not move (h = 1) must give C3's hybrid image bitwise.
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

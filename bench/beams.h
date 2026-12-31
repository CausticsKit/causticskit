// Synthetic photon beams shared by the CPU benchmark (beams.cpp) and the GPU benchmarks (gpu.cu).
#pragma once

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "photons.h"

namespace bench {

inline constexpr uint32_t kBeams[] = {10000, 100000};
inline constexpr float kMet = 32.0f; // beams a camera ray meets on average

inline csk::RgbBeam const kBeam{csk::Vec3f(1.f), csk::Vec3f(0.5f), csk::kNone,
                                std::numeric_limits<float>::infinity()};

// n beams in the unit cube's fog, each running to its next collision (mean free path 0.5) or to
// the cube's wall. Every second beam leaves a spot light on one face in a cone; the others are
// random. All have the radius at which a camera ray meets kMet beams on average.
inline std::vector<csk::beam::Header> beams(uint32_t n) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::normal_distribution<float> g;
    std::exponential_distribution<float> flight(2.0f);
    std::vector<csk::beam::Header> v(n);
    double shadow = 0.0; // the sum of the beams' lengths as the camera sees them
    for (uint32_t i = 0; i < n; ++i) {
        bool const spot = i % 2 == 0;
        csk::Vec3f const x =
            spot ? csk::Vec3f{0.5f, 0.f, 0.5f} : csk::Vec3f{u(rng), u(rng), u(rng)};
        csk::Vec3f d = spot ? csk::Vec3f{0.2f * g(rng), 1.f, 0.2f * g(rng)}
                            : csk::Vec3f{g(rng), g(rng), g(rng)};
        d = d / length(d);
        float t = flight(rng);
        for (int a = 0; a < 3; ++a)
            t = std::min(t, ((d[a] > 0.f ? 1.f : 0.f) - x[a]) / d[a]);
        v[i].p0 = x;
        v[i].p1 = x + d * t;
        shadow += static_cast<double>(std::hypot(d.x, d.y) * t);
    }
    for (csk::beam::Header& b : v)
        b.radius = static_cast<float>(static_cast<double>(kMet) / (2.0 * shadow));
    return v;
}

// The camera's rays through the fog (image_rays), as beam queries.
inline std::vector<csk::beam::Query> image_windows(uint32_t tile_width, uint32_t tile_height) {
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<csk::beam::Query> v;
    for (csk::RayQuery const& r : image_rays(tile_width, tile_height)) {
        csk::beam::Query q;
        q.origin = r.o;
        q.dir = r.d;
        q.t_far = r.t1;
        q.u_width = u(rng);
        q.w_pixel = 0.5f / kHeight;
        v.push_back(q);
    }
    return v;
}

} // namespace bench

// The statistical checks on S1, the area-light scene (s1.h). Each estimator of an image runs
// over 32 seeds of its own and is reduced to region sums. Estimators are compared in pairs, and
// a check fails by Bonferroni over its regions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "pt.h"
#include "stats.h"

namespace cskref {

using stats::Estimator;
using stats::Image;

// Samples per seed in CI. Longer runs multiply them, for statistical power.
struct Sizes {
    uint32_t spp_direct = 16, spp_caustic = 64, photons = 1u << 18;
    Sizes scaled(uint32_t k) const { return {spp_direct * k, spp_caustic * k, photons * k}; }
};

struct Check {
    char const* name;
    std::vector<std::pair<std::size_t, std::size_t>> pairs; // estimators a against b
    // Path-traced estimators of the caustics that photons look up. Their image edge must be at
    // most 1e-4 of the peak, so that a kernel's mass stays on the sensor.
    std::vector<std::size_t> edges;
    // Regions whose ratios are printed in addition to the total's.
    std::vector<std::pair<std::size_t, char const*>> report = {};
};

// One pass of the hybrid (hybrid.cpp): builds a photon map, then path traces with it. `part`
// receives the photons' share. A pass refused memory or capacity is rendered without photons.
// Empty on any other build failure.
Image hybrid_image(csk::Device const& dev, S1 const& s, Component c, Sizes z, uint32_t seed,
                   Image* part = nullptr);

// Whether photons carry 20-80% of the hybrid's caustic in region r, over 4 seeds. Outside that
// range a check would exercise only one side of the MIS.
bool sides_carry(S1 const& s, stats::Region r);

inline Estimator caustic_pt(char const* name, S1 const& s, Sizes z) {
    return {name, [=](uint32_t seed) {
                return pt_image(s, Component::Caustic, Strategy::Mis, z.spp_caustic, seed);
            }};
}

// Runs a mode's checks (s1.cpp). With `[scale | smoke]`: `gate`, a deterministic check given
// the run's sizes, then the checks at `scale` times CI's samples; `smoke` runs 2 seeds and gates
// nothing, for sanitizer builds. With `aa [pairs] [scale] [only]`: the A/A calibration of the
// estimators whose names contain `only`.
int run_checks(char const* mode, Args args, std::vector<Estimator> (*estimators)(Sizes),
               std::vector<Check> const& checks, std::vector<stats::Region> const& regions,
               std::function<bool(Sizes)> const& gate = {});

} // namespace cskref

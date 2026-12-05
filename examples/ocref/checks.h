// S1's checks (plan-m4 7): estimators of one image, each run over 32 seeds of its own and
// reduced to region sums, compared in pairs, a check failing by Bonferroni over its regions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "pt.h"
#include "stats.h"

namespace ocref {

using stats::Estimator;
using stats::Image;

// CI's samples a seed; the milestone runs multiply them (plan-m4 7, power).
struct Sizes {
    uint32_t spp_direct = 16, spp_caustic = 64, photons = 1u << 18;
    Sizes scaled(uint32_t k) const { return {spp_direct * k, spp_caustic * k, photons * k}; }
};

struct Check {
    char const* name;
    std::vector<std::pair<std::size_t, std::size_t>> pairs; // estimators a against b
    // Path tracing of the caustics photons look up, whose edge must be at most 1e-4 of the
    // peak, so a kernel's mass stays on the sensor and the totals are exact.
    std::vector<std::size_t> edges;
    // Regions whose ratios are printed, as the total's is.
    std::vector<std::pair<std::size_t, char const*>> report = {};
};

// `[scale | smoke]`: `gate`, a deterministic check, then the checks at `scale` times CI's
// samples, or at 2 seeds gating nothing for the sanitizers' builds. `aa [pairs] [scale]
// [only]`: the A/A calibration of the estimators, or of those whose names hold `only`. s1.cpp.
int run_checks(char const* mode, Args args, std::vector<Estimator> (*estimators)(Sizes),
               std::vector<Check> const& checks, std::vector<stats::Region> const& regions,
               std::function<bool()> const& gate = {});

} // namespace ocref

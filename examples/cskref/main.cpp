// cskref: CausticsKit's minimal CPU host (PLAN.md 4.5, 4.6, 9).
#include <cstdio>
#include <cstring>

#include "common.h"

namespace cskref {
int tier1(Args);
int tier1_knn(Args);
int tier2(Args);
int tier3(Args);
int c1(Args);
int c1_pairs(Args);
int c1_klist(Args);
int s1(Args);
int c2(Args);
int c3(Args);
int motion(Args);
int sppm(Args);
int fog(Args);
} // namespace cskref

int main(int argc, char** argv) {
    using namespace cskref;
    struct Mode {
        char const* name;
        char const* variant; // a second word, or none
        int (*run)(Args);
        char const* args;
        char const* what;
    };
    // checks.h's run_checks: the checks, or the A/A calibration of their estimators.
    static char const kChecks[] = "[scale | smoke | aa [pairs] [scale] [only]]";
    static Mode const modes[] = {
        {"tier1", "knn", tier1_knn, "[out.pfm]", "Jensen's caustic map, k nearest photons"},
        {"tier1", nullptr, tier1, "[out.pfm]",
         "tier 1, store and look up: a caustic map [Jen01c ch. 2]"},
        {"tier2", nullptr, tier2, "[out.pfm] [passes]",
         "tier 2, progressive with one global radius [KZ11]"},
        {"tier3", nullptr, tier3, "[out.pfm] [passes]", "tier 3, guided emission [CK20 4-5]"},
        {"c1", "pairs", c1_pairs, "[seeds]", "C1 under tier 3's emission"},
        {"c1", "klist", c1_klist, "[seeds]", "C1 through csk::KList<3>"},
        {"c1", nullptr, c1, "[seeds]", "C1: tier 2's convergence to the exact caustic"},
        {"s1", nullptr, s1, kChecks, "S1's path tracer and photon walk against each other"},
        {"c2", nullptr, c2, kChecks, "C2: an IOR-1 sphere leaves the hybrid's image unchanged"},
        {"c3", nullptr, c3, kChecks, "C3: tier 4's hybrid against path tracing"},
        {"motion", nullptr, motion, "[--static | scale | smoke | aa [pairs] [scale] [only]]",
         "C5: motion blur against path tracing"},
        {"sppm", nullptr, sppm, "[out.pfm] [seeds]",
         "SPPM, photon storing and classic, against C1's exact caustic"},
        {"fog", nullptr, fog,
         "[--collision] [scale | smoke | aa [pairs] [scale] [only] | --dump file | --progressive "
         "[seeds | smoke]]",
         "tier 5: volume points, beams and path tracing"},
    };
    for (Mode const& m : modes) {
        int const words = m.variant ? 2 : 1;
        if (argc > words && !std::strcmp(argv[1], m.name) &&
            (!m.variant || !std::strcmp(argv[2], m.variant)))
            return m.run({argc - 1 - words, argv + 1 + words});
    }
    std::fprintf(stderr, "usage:\n");
    for (Mode const& m : modes)
        std::fprintf(stderr, "  cskref %s%s%s%s%s\n      %s\n", m.name, m.variant ? " " : "",
                     m.variant ? m.variant : "", *m.args ? " " : "", m.args, m.what);
    return 2;
}

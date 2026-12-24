// cskref: a minimal CPU renderer on CausticsKit. Its modes are the statistical checks on two
// scenes: S0, the mirror scene (s0.h), and S1, the area-light scene (s1.h).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common.h"

namespace cskref {
int caustic_map_knn(Args);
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
    // The arguments of run_checks (checks.h).
    static char const kChecks[] = "[scale | smoke | aa [pairs] [scale] [only]]";
    static Mode const modes[] = {
        {"caustic_map", "knn", caustic_map_knn, "[out.pfm]",
         "Jensen's caustic map, k nearest photons"},
        {"c1", "pairs", c1_pairs, "[seeds]", "C1 under guided emission"},
        {"c1", "klist", c1_klist, "[seeds]", "C1 through csk::KList<3>"},
        {"c1", nullptr, c1, "[seeds]", "C1: progressive passes' convergence to the exact caustic"},
        {"s1", nullptr, s1, kChecks, "S1's path tracer and photon walk against each other"},
        {"c2", nullptr, c2, kChecks, "C2: an IOR-1 sphere leaves the hybrid's image unchanged"},
        {"c3", nullptr, c3, kChecks, "C3: the hybrid against path tracing"},
        {"motion", nullptr, motion, "[--static | scale | smoke | aa [pairs] [scale] [only]]",
         "C5: motion blur against path tracing"},
        {"sppm", nullptr, sppm, "[out.pfm] [seeds]",
         "SPPM's photon-storing and visible-points styles against C1's exact caustic"},
        {"fog", nullptr, fog,
         "[--collision] [scale | smoke | aa [pairs] [scale] [only] | --progressive "
         "[seeds | smoke]]",
         "the fog: volume points, beams and path tracing"},
    };
    // The failure options (Faults, common.h) are taken out of the arguments.
    int n = 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--refuse-passes") && i + 1 < argc)
            faults.every = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--capacity") && i + 1 < argc)
            faults.capacity = std::strtoll(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--refuse-guide"))
            faults.guide = true;
        else
            argv[n++] = argv[i];
    }
    argc = n;
    for (Mode const& m : modes) {
        int const words = m.variant ? 2 : 1;
        if (argc > words && !std::strcmp(argv[1], m.name) &&
            (!m.variant || !std::strcmp(argv[2], m.variant)) && faults.every != 1 &&
            faults.capacity >= 0) {
            int const r = m.run({argc - 1 - words, argv + 1 + words});
            if (!faults.any())
                return r;
            // A run that met no failure tested nothing, so it fails.
            std::printf("%u passes failed or guides refused%s\n", faults.failed.load(),
                        faults.failed ? "" : ": FAILED");
            return faults.failed ? r : 1;
        }
    }
    std::fprintf(stderr, "usage:\n");
    for (Mode const& m : modes)
        std::fprintf(stderr, "  cskref %s%s%s%s%s\n      %s\n", m.name, m.variant ? " " : "",
                     m.variant ? m.variant : "", *m.args ? " " : "", m.args, m.what);
    std::fprintf(stderr,
                 "after the mode, failures: --refuse-passes m (m >= 2) refuses the "
                 "memory of passes p, p mod m = m - 1; --capacity n gives S0's passes n deposits; "
                 "--refuse-guide refuses the Pairs guide's memory\n");
    return 2;
}

// S1's self-checks: the Phong lobe's chi^2, path tracing's NEE against BSDF sampling, and
// the A/A calibration of plan-m4 7 (GM5).
#include "common.h"

namespace ocref {

int s1(Args) {
    return pending("s1", "GM5");
}

} // namespace ocref

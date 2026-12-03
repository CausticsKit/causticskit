// Radius schedules and per-pixel progressive updates.
#pragma once

#include <opencaustics/math.h>

#include <cstdint>

OC_NAMESPACE_BEGIN
namespace radius {

// One global radius shrinking over passes by Knaus & Zwicker 2011's recurrence (eq. 15),
// r_{i+1}^d = r_i^d (i + alpha) / (i + 1) with r_1 = r0 and passes i from 1; `pass`
// counts from 0, so pass k is i = k + 1. d is the kernel's dimension: 2 on surfaces, 3
// in volumes (eq. 20). The averaged error's variance falls as N^-alpha and its bias as
// N^(alpha-1) (eqs. 14, 19); alpha = 1 keeps r0. O(pass), in double so long runs keep
// their precision; a 64-bit count so pass = UINT32_MAX ends.
OC_HD inline float global(float r0, float alpha, uint32_t pass, int dims = 2) {
    double f = 1.0;
    for (uint64_t i = 1; i <= pass; ++i)
        f *= (static_cast<double>(i) + static_cast<double>(alpha)) / static_cast<double>(i + 1);
    return r0 * static_cast<float>(dims == 3 ? std::cbrt(f) : std::sqrt(f));
}

// A pixel's SPPM state (Hachisuka & Jensen 2009, as pbrt-v3 sppm.cpp): its radius, its
// photon count and its accumulated flux; S is the host's spectrum.
template <class S> struct PixelState {
    float r = 0.0f;
    float n = 0.0f;
    S tau{};
};

// After an iteration in which the pixel's visible point found m photons whose
// contributions (beta x f x flux) sum to phi: pbrt-v3's update, alpha = 2/3 there.
// pbrt-v3 sums f x flux and passes beta x that; pbrt-v4's sum already holds beta.
template <class S>
OC_HD inline void sppm_update(PixelState<S>& p, uint32_t m, S const& phi, float alpha) {
    if (m == 0)
        return;
    float const n_new = p.n + alpha * static_cast<float>(m);
    float const r_new = p.r * std::sqrt(n_new / (p.n + static_cast<float>(m)));
    p.tau = (p.tau + phi) * (r_new * r_new) / (p.r * p.r);
    p.n = n_new;
    p.r = r_new;
}

} // namespace radius
OC_NAMESPACE_END

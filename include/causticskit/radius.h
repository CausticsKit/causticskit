// Radius schedules and per-pixel progressive updates.
#pragma once

#include <causticskit/math.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace radius {

// One global radius shrinking over passes by Knaus & Zwicker 2011's recurrence (eq. 15),
// r_{i+1}^d = r_i^d (i + alpha) / (i + 1) with r_1 = r0 and passes i from 1; `pass`
// counts from 0, so pass k is i = k + 1. d is the kernel's dimension (eq. 20): 2 on
// surfaces and for gather_ray [PPB11 4], 3 at a point in a volume, 1 for a beam's radius
// [PPB11 eqs. 16-17]. The averaged error's variance falls as N^-alpha and its bias as
// N^(alpha-1) (eqs. 14, 19); alpha = 1 keeps r0. O(pass), in double so long runs keep
// their precision; a 64-bit count so pass = UINT32_MAX ends.
CSK_HD inline float global(float r0, float alpha, uint32_t pass, int dims = 2) {
    double f = 1.0;
    for (uint64_t i = 1; i <= pass; ++i)
        f *= (static_cast<double>(i) + static_cast<double>(alpha)) / static_cast<double>(i + 1);
    return r0 * static_cast<float>(dims == 1 ? f : dims == 3 ? std::cbrt(f) : std::sqrt(f));
}

// A pixel's SPPM state (Hachisuka & Jensen 2009, as pbrt-v3 sppm.cpp): its radius, its
// photon count and its accumulated flux; S is the host's spectrum and F its float (pbrt's
// Float, double under PBRT_FLOAT_AS_DOUBLE), and sppm_update takes S + S, S * F and S / F,
// as pbrt's RGB with Float. A host that keeps its own pixel struct passes its fields to
// sppm_update instead.
template <class S, class F = float> struct PixelState {
    F r = 0;
    F n = 0;
    S tau{};
};

// After an iteration in which the pixel's visible point found m photons whose
// contributions (beta x f x flux) sum to phi, on the host's own fields: pbrt's update in
// pbrt's order (pbrt-v3 sppm.cpp, and pbrt-v4 integrators.cpp 3197-3213 at 20e41fd), alpha
// = 2/3 there, so a host gets its own bits for any S and F. pbrt-v3 sums f x flux and
// passes beta x that; pbrt-v4's sum already holds beta. F comes from the fields, not
// alpha, which converts to it, so 2.0 / 3.0 compiles for a float host too.
template <class S, class F>
CSK_HD inline void sppm_update(F& r, F& n, S& tau, uint32_t m, S const& phi,
                               detail::identity_t<F> alpha) {
    if (m == 0)
        return;
    F const n_new = n + alpha * static_cast<F>(m);
    F const r_new = r * std::sqrt(n_new / (n + static_cast<F>(m)));
    tau = (tau + phi) * (r_new * r_new) / (r * r);
    n = n_new;
    r = r_new;
}
template <class S, class F>
CSK_HD inline void sppm_update(PixelState<S, F>& p, uint32_t m, S const& phi,
                               detail::identity_t<F> alpha) {
    sppm_update(p.r, p.n, p.tau, m, phi, alpha);
}

} // namespace radius
CSK_NAMESPACE_END

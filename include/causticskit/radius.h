// Radius schedules and per-pixel progressive updates.
#pragma once

#include <causticskit/math.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace radius {

// One global radius that shrinks over passes [KZ11 eq. 15]: r_{i+1}^d = r_i^d (i + alpha) /
// (i + 1) with r_1 = r0. `pass` counts from 0. d is the kernel's dimension, `dims`: 2 on
// surfaces and for gather_ray [PPB11 4], 3 at a point in a volume, 1 for a beam's radius
// [PPB11 eqs. 16-17]. Variance falls as N^-alpha and bias as N^(alpha-1); alpha = 1 keeps r0.
// The cost is O(pass). The loop counter is 64-bit so that pass = UINT32_MAX ends.
CSK_HD inline float global(float r0, float alpha, uint32_t pass, int dims = 2) {
    double f = 1.0;
    for (uint64_t i = 1; i <= pass; ++i)
        f *= (static_cast<double>(i) + static_cast<double>(alpha)) / static_cast<double>(i + 1);
    return r0 * static_cast<float>(dims == 1 ? f : dims == 3 ? std::cbrt(f) : std::sqrt(f));
}

// The SPPM state of a pixel [HJ09]: radius, photon count and accumulated flux. S is the host's
// spectrum and F its float type. sppm_update needs S + S, S * F and S / F. A host with its own
// pixel struct passes its fields to sppm_update instead.
template <class S, class F = float> struct PixelState {
    F r = 0;
    F n = 0;
    S tau{};
};

// Updates a pixel after an iteration in which its visible point found m photons whose contributions
// (beta x f x flux) sum to phi. The operations are in pbrt's order (pbrt-v3 sppm.cpp; pbrt-v4
// integrators.cpp 3197-3213 at 20e41fd, where alpha = 2/3), so a host that follows pbrt keeps its
// bits. F is deduced from the fields, and alpha converts to it.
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

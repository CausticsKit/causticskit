// Helpers for a host's photon walk: Russian roulette and the two corrections of the adjoint
// BSDF that a photon scatters by [Vea97 3.7.6].
#pragma once

#include <causticskit/math.h>

CSK_NAMESPACE_BEGIN

// Constant-power Russian roulette [Jen01c 2.1.2]: the probability that a photon survives when
// its throughput goes from `before` to `after`. The host chooses the scalar, e.g. the largest
// component or the luminance. A survivor divides its throughput by the result, so the scalar
// stays constant.
CSK_HD inline float roulette_survival(float before, float after) {
    return (detail::min)(1.f, after / before);
}

// The shading-normal factor of the adjoint BSDF [Vea97 5.3; pbrt-v3 CorrectShadingNormal]: |wo.ns|
// |wi.ng| / (|wo.ng| |wi.ns|), or 0 where that is undefined. wo points back along the photon's
// incoming ray and wi along its scattered ray.
CSK_HD inline float adjoint_shading_factor(Vec3f wo, Vec3f wi, Vec3f ng, Vec3f ns) {
    float const num = std::abs(dot(wo, ns)) * std::abs(dot(wi, ng));
    float const denom = std::abs(dot(wo, ng)) * std::abs(dot(wi, ns));
    return denom == 0.0f ? 0.0f : num / denom;
}

// A BSDF in radiance form divides a refraction by eta^2, where eta is the relative index along the
// scattered direction [Vea97 5.2; pbrt-v4 bxdfs.cpp]. Flux is not scaled that way, so a photon
// multiplies the value of such a BSDF by this.
CSK_HD inline float adjoint_refraction_scale(float eta) {
    return eta * eta;
}

CSK_NAMESPACE_END

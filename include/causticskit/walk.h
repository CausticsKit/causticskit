// What a host's photon walk needs and most often gets wrong: roulette and the two
// corrections of the adjoint BSDF a photon scatters by (Veach 1997 sec. 3.7.6).
#pragma once

#include <causticskit/math.h>

CSK_NAMESPACE_BEGIN

// Constant-power Russian roulette [Jen01c 2.1.2]: the chance that a photon whose
// throughput goes from `before` to `after` survives, the host choosing the scalar: the
// largest component (Jen01c, pbrt-v4 SPPM) or the luminance (pbrt-v3 SPPM). A survivor
// divides its throughput by it, so that scalar stays constant.
CSK_HD inline float roulette_survival(float before, float after) {
    return (detail::min)(1.f, after / before);
}

// The shading-normal factor of the adjoint BSDF [Vea97 5.3; pbrt-v3 bdpt.cpp
// CorrectShadingNormal]: |wo.ns| |wi.ng| / (|wo.ng| |wi.ns|), 0 where it is undefined.
// wo points back along the photon's incoming ray, wi along its scattered one.
CSK_HD inline float adjoint_shading_factor(Vec3f wo, Vec3f wi, Vec3f ng, Vec3f ns) {
    float const num = std::abs(dot(wo, ns)) * std::abs(dot(wi, ng));
    float const denom = std::abs(dot(wo, ng)) * std::abs(dot(wi, ns));
    return denom == 0.0f ? 0.0f : num / denom;
}

// A BSDF in radiance form divides a refraction by eta^2, eta the relative index along
// the scattered direction [Vea97 5.2; pbrt-v4 bxdfs.cpp]. Flux takes no such
// compression: a photon multiplies such a BSDF's value by this.
CSK_HD inline float adjoint_refraction_scale(float eta) {
    return eta * eta;
}

CSK_NAMESPACE_END

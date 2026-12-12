// Ready-made records and functors, so a simple host needs no types of its own.
#pragma once

#include <causticskit/beam.h>
#include <causticskit/photon.h>

CSK_NAMESPACE_BEGIN

// A photon's payload: the direction it arrived from, its flux, its guide cell
// (guide::Sample::id) and the light's pdf for MIS (mis.h).
struct RgbPhoton {
    Vec3f dir;
    Vec3f flux;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};

// N spectral samples and their wavelengths.
template <std::size_t N> struct SpectralPhoton {
    Vec3f dir;
    float flux[N] = {};
    float lambda[N] = {};
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};

// A beam's payload: the flux entering it and the medium's extinction along it.
struct RgbBeam {
    Vec3f flux;
    Vec3f sigma_t;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};

// The host's RGB-to-luminance weights: the library assumes no colour space.
struct Luminance {
    Vec3f w;
    CSK_HD float operator()(Vec3f c) const { return w.x * c.x + w.y * c.y + w.z * c.z; }
};

// A pick weight on a record: the luminance of its flux, whatever host data a GPU pick
// carries (optix_programs.h).
template <class R> struct RecordLuminance {
    Luminance lum;
    template <class... H> CSK_HD float operator()(R const& r, H const&...) const {
        return lum(r.flux);
    }
};

// A pick weight: the luminance of each photon's flux.
template <class R> struct FluxLuminance {
    PhotonMapView<R> m;
    Luminance lum;
    CSK_HD float operator()(uint32_t i) const { return RecordLuminance<R>{lum}(m[i]); }
};

// Henyey-Greenstein's phase (pbrt-v4 HenyeyGreenstein, g clamped as Cycles'); wi and wo point
// away from the scatter. Its denominator 1 + g^2 + 2 g cos is (1 - |g|)^2 + |g| |wi + sign(g) wo|^2
// exactly, non-negative terms that do not cancel near the peak, as pbrt-v4's AngleBetween takes
// |v1 +- v2| for its dot (util/vecmath.h).
CSK_HD inline float hg_phase(float g, Vec3f wi, Vec3f wo) {
    g = std::abs(g) < 1e-3f ? 0.f : std::copysign((detail::min)(std::abs(g), 1.f - 1e-3f), g);
    float const a = std::abs(g);
    Vec3f const h = wi + std::copysign(1.f, g) * wo;
    float const den = (1.f - a) * (1.f - a) + a * length_squared(h);
    return (1.f - a) * (1.f + a) / (4.0f * pi<float> * den * std::sqrt(den));
}

// The functor for a homogeneous medium with a constant HG phase: what one RgbBeam adds to
// a window of the camera ray, the transmittance along both legs divided by the cull's
// survival exp(-sigma_cull d_cam) [CK20 6.2.2], or one volume point to a RayQuery.
struct HgMedium {
    Vec3f sigma_s, sigma_t;
    float g = 0.0f;
    float sigma_cull = 0.0f;

    CSK_HD Vec3f operator()(RgbBeam const& b, beam::Hit const& h, beam::Query const& q) const {
        float const p = hg_phase(g, -h.dir, -q.dir);
        auto const leg = [&](float sb, float sq) {
            return std::exp(-sb * h.s - (sq - sigma_cull) * h.d_cam);
        };
        Vec3f const Tr{leg(b.sigma_t.x, sigma_t.x), leg(b.sigma_t.y, sigma_t.y),
                       leg(b.sigma_t.z, sigma_t.z)};
        // flux x (the rest): another association changes the bits.
        return b.flux * (sigma_s * Tr * (p * h.k / h.sin_theta));
    }

    // What a volume point at gather_ray's t adds, besides its w [Jar08 eq. 21]: its record's
    // flux, Phi / c (conventions.md, Volume points), times sigma_s, the camera leg's
    // transmittance from q.t0 and the phase from its arrival to the camera. Nothing culls a
    // RayQuery, so sigma_cull is the beams' alone.
    CSK_HD Vec3f operator()(RgbPhoton const& p, float t, RayQuery const& q) const {
        float const s = t - q.t0;
        Vec3f const Tr{std::exp(-sigma_t.x * s), std::exp(-sigma_t.y * s),
                       std::exp(-sigma_t.z * s)};
        return p.flux * (sigma_s * Tr * hg_phase(g, p.dir, -q.d));
    }
};

CSK_NAMESPACE_END

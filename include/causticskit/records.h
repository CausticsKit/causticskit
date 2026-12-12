// Ready-made records and functors, so a simple host needs no types of its own. Each takes its
// channels as S: a Vec3f's RGB, or a Spectrum<N>'s samples (math.h).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/photon.h>

CSK_NAMESPACE_BEGIN

// A photon's payload: the direction it arrived from, its flux, its guide cell
// (guide::Sample::id) and the light's pdf for MIS (mis.h).
template <class S> struct BasicPhoton {
    Vec3f dir;
    S flux;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
using RgbPhoton = BasicPhoton<Vec3f>;

// A photon's flux at the N wavelengths of its pass, one set that every photon and camera path of
// the pass carries and the host keeps, as pbrt-v4's SPPM samples one an iteration
// (cpu/integrators.cpp, SPPMIntegrator::Render).
template <std::size_t N> using SpectralPassPhoton = BasicPhoton<Spectrum<N>>;

// A photon's own N wavelengths and its flux at each, where photons and camera paths sample
// wavelengths apart.
template <std::size_t N> struct SpectralPhoton {
    Vec3f dir;
    Spectrum<N> flux;
    float lambda[N] = {};
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};

// A beam's payload: the flux entering it and the medium's extinction along it.
template <class S> struct BasicBeam {
    S flux;
    S sigma_t;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
using RgbBeam = BasicBeam<Vec3f>;
// SpectralPassPhoton's and SpectralPhoton's beams.
template <std::size_t N> using SpectralPassBeam = BasicBeam<Spectrum<N>>;
template <std::size_t N> struct SpectralBeam {
    Spectrum<N> flux;
    Spectrum<N> sigma_t;
    float lambda[N] = {};
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};

// The host's weights from its channels to luminance, the library assuming no colour space: its
// colour space's for RGB, its own for a pass's wavelengths. Where photons have their own
// wavelengths, fixed weights (the mean, say) still pick without bias; a luminance at each
// photon's is the host's own pick weight, a callable of its record. A GPU pick's CSKRecordEnergy
// holds 4 weights; past 4 samples, csk::pick with FluxLuminance or csk::optix::pick with
// RecordLuminance weighs every one, as a pick's weight must be > 0 wherever flux is: 4 of 8 can
// bias it.
template <class S> struct BasicLuminance {
    S w;
    CSK_HD float operator()(S const& c) const { return dot(w, c); }
};
using Luminance = BasicLuminance<Vec3f>;

// A pick weight on a record: the luminance of its flux, whatever host data a GPU pick
// carries (optix_programs.h).
template <class R> struct RecordLuminance {
    BasicLuminance<decltype(R::flux)> lum;
    template <class... H> CSK_HD float operator()(R const& r, H const&...) const {
        return lum(r.flux);
    }
};

// A pick weight: the luminance of each photon's flux.
template <class R> struct FluxLuminance {
    PhotonMapView<R> m;
    BasicLuminance<decltype(R::flux)> lum;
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

// The functor for a homogeneous medium with a constant HG phase: what one beam adds to a window
// of the camera ray, the transmittance along both legs divided by the cull's survival
// exp(-sigma_cull d_cam) [CK20 6.2.2], or one volume point to a RayQuery.
template <class S> struct BasicHgMedium {
    S sigma_s, sigma_t;
    float g = 0.0f;
    float sigma_cull = 0.0f;

    CSK_HD S operator()(BasicBeam<S> const& b, beam::Hit const& h, beam::Query const& q) const {
        float const p = hg_phase(g, -h.dir, -q.dir);
        S const Tr = detail::each(b.sigma_t, sigma_t, [&](float sb, float sq) {
            return std::exp(-sb * h.s - (sq - sigma_cull) * h.d_cam);
        });
        // flux x (the rest): another association changes the bits.
        return b.flux * (sigma_s * Tr * (p * h.k / h.sin_theta));
    }

    // What a volume point at gather_ray's t adds, besides its w [Jar08 eq. 21]: its record's
    // flux, Phi / c (conventions.md, Volume points), times sigma_s, the camera leg's
    // transmittance from q.t0 and the phase from its arrival to the camera. Nothing culls a
    // RayQuery, so sigma_cull is the beams' alone.
    CSK_HD S operator()(BasicPhoton<S> const& p, float t, RayQuery const& q) const {
        float const s = t - q.t0;
        S const Tr =
            detail::each(sigma_t, sigma_t, [&](float st, float) { return std::exp(-st * s); });
        return p.flux * (sigma_s * Tr * hg_phase(g, p.dir, -q.d));
    }
};
using HgMedium = BasicHgMedium<Vec3f>;

CSK_NAMESPACE_END

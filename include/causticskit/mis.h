// Approximate MIS between path tracing and photon lookups (Conty & Kulla 2020 sec. 7.1,
// eqs. 8-9): pb is the receiver's sampling pdf toward the caster, pl the light's at the
// path's last vertex, and a lookup stands for np photons.
#pragma once

#include <causticskit/common.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace mis {

CSK_HD inline float light_weight(float pb, float pl, int np = 16) {
    return 1.0f / (1.0f + static_cast<float>(np) * pl / pb);
}

CSK_HD inline float photon_weight(float pb, float pl, int np = 16) {
    return 1.0f / (1.0f + pb / (static_cast<float>(np) * pl));
}

// Eqs. 8-9's pl: the light's pdf, or the last ray's BSDF pdf where that is smaller.
CSK_HD inline float pl(float light_pdf, float bsdf_pdf, bool bsdf_delta) {
    return bsdf_delta || light_pdf < bsdf_pdf ? light_pdf : bsdf_pdf;
}

// A photon path seen from the camera: a receiver's sample, then the casters it crosses
// [CK20 Fig. 5, 7.2]. Hosts wrap it with what else they track.
struct Chain {
    float pb = 0.0f;
    int32_t length = -1; // casters since the receiver; -1: none
    uint8_t caster = 0;  // the latest vertex is a caster
};

// A caster extends the chain.
CSK_HD inline Chain through(Chain c) {
    if (c.length >= 0) {
        ++c.length;
        c.caster = 1;
    }
    return c;
}

// Any other surface starts one if it sampled a non-delta lobe, its pdf being pb.
CSK_HD inline Chain receiver(float pdf, bool has_nondelta, bool is_delta) {
    return {pdf, has_nondelta && !is_delta ? 0 : -1, 0};
}

// A medium scatter against the beams; its phase pdf is pb.
CSK_HD inline Chain scatter(float pb) {
    return {pb, 0, 0};
}

// The light ending this chain is also what the photons hold, for photons of at most
// max_bounces casters.
CSK_HD inline bool lit(Chain const& c, int32_t max_bounces) {
    return c.length >= 1 && c.length < max_bounces && c.caster;
}

} // namespace mis
CSK_NAMESPACE_END

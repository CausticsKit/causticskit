// Approximate MIS between path tracing and photon lookups [CK20 7.1, eqs. 8-9]. pb is the
// receiver's sampling pdf toward the caster, pl the light's pdf at the path's last vertex, and
// np the number of photons that a lookup stands for.
#pragma once

#include <causticskit/common.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace mis {

// The weight of the path-traced sample. A pl of 0 gives 1, even at a pb of 0.
CSK_HD inline float light_weight(float pb, float pl, int np = 16) {
    float const a = static_cast<float>(np) * pl;
    return a > 0.0f ? 1.0f / (1.0f + a / pb) : 1.0f;
}

CSK_HD inline float photon_weight(float pb, float pl, int np = 16) {
    float const a = static_cast<float>(np) * pl;
    return a > 0.0f ? 1.0f / (1.0f + pb / a) : 0.0f;
}

// The pl of eqs. 8-9: the light's pdf, or the BSDF pdf of the last ray if that is smaller.
CSK_HD inline float pl(float light_pdf, float bsdf_pdf, bool bsdf_delta) {
    return bsdf_delta || light_pdf < bsdf_pdf ? light_pdf : bsdf_pdf;
}

// A photon path as seen from the camera: a sample at a receiver, then the casters it crosses
// [CK20 7.2]. A host wraps it with whatever else it tracks.
struct Chain {
    float pb = 0.0f;
    int32_t length = -1; // casters since the receiver; -1: no chain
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

// Any other surface starts a chain if it sampled a non-delta lobe. Its pdf becomes pb.
CSK_HD inline Chain receiver(float pdf, bool has_nondelta, bool is_delta) {
    return {pdf, has_nondelta && !is_delta ? 0 : -1, 0};
}

// A scatter in a medium starts a chain for the beams. Its phase pdf becomes pb.
CSK_HD inline Chain scatter(float pb) {
    return {pb, 0, 0};
}

// True if the photons also hold the light that ends this chain, given that photons cross
// fewer than max_bounces casters.
CSK_HD inline bool lit(Chain const& c, int32_t max_bounces) {
    return c.length >= 1 && c.length < max_bounces && c.caster;
}

} // namespace mis
CSK_NAMESPACE_END

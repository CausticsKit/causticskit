// Whole beams cut into pieces for a map's primitives, on the CPU and on a device (BS1,
// out/m6/BS1/result.md): each piece is k of its start's widths long, k = 16 under the CPU's
// BVH and 8 under OptiX's, the least render time measured, and a hit counts in the piece
// whose [s0, s1) holds its s (Jarosz et al. 2011 sec. 8.3's sub-beams), so the cut changes
// the speed, not the image. mr-sanders cut 16 widths, each piece its end's width.
#pragma once

#include <causticskit/beam.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

inline constexpr float kCpuPieceWidths = 16.0f, kOptixPieceWidths = 8.0f;
// A beam's pieces, the last taking the rest: a bound on the cut's work, not on the image.
inline constexpr uint32_t kMaxPieces = 1u << 16;

// cskBeamMapBuild's test: radius and cone_slope >= 0, and the box the kernel reaches within
// +-1.844e18, past which Embree's builders drop a box [Emb rtcCommitScene].
CSK_HD inline bool valid_beam(beam::Header const& b, beam::PixelFootprint const& f) {
    if (!(b.radius >= 0.0f && b.cone_slope >= 0.0f))
        return false;
    Bounds3f const x = beam::bounds(b, f);
    for (int c = 0; c < 3; ++c)
        if (!(x.lo[c] > -1.844e18f && x.hi[c] < 1.844e18f))
            return false;
    return true;
}

// push(Piece) for beam i's pieces k widths long, in order. The rest of the beam within 1e-5
// joins the last piece, as it joined mr-sanders' last chunk. A beam of width 0 at p0 (radius 0,
// no footprint) is one piece.
template <class Push>
CSK_HD inline uint32_t cut(beam::Header const& b, beam::PixelFootprint const& f, float k,
                           uint32_t i, Push&& push) {
    Vec3f const d = b.p1 - b.p0;
    float const len = length(d);
    Vec3f const v = len < 1e-9f ? Vec3f(0.0f) : d / len;
    float s0 = -INFINITY;
    for (uint32_t n = 1;; ++n) {
        float const at = (max)(s0, 0.0f);
        float const s1 = at + k * beam::width(b, f, b.p0 + v * at, at);
        bool const last = n == kMaxPieces || !(s1 > at) || !(s1 < len - 1e-5f);
        push(beam::Piece{i, s0, last ? INFINITY : s1});
        if (last)
            return n;
        s0 = s1;
    }
}

// What a cut beam's pieces are padded by for the rounding of the points beam::hit tests at their
// ends: well within 64 ulps of the beam's largest coordinate (BM4's parts).
CSK_HD inline float cut_pad(beam::Header const& b, beam::PixelFootprint const& f) {
    Bounds3f const x = beam::bounds(b, f);
    float most = 0.0f;
    for (int k = 0; k < 3; ++k)
        most = (max)(most, (max)(std::abs(x.lo[k]), std::abs(x.hi[k])));
    return 64.0f * FLT_EPSILON * most;
}

// The box the kernel reaches over piece p of beam b: its ends' widest (beam::bounds), padded by
// cut_pad's pad unless p is the whole beam.
CSK_HD inline Bounds3f bounds(beam::Header const& b, beam::PixelFootprint const& f,
                              beam::Piece const& p, float pad) {
    Vec3f const d = b.p1 - b.p0;
    float const len = length(d);
    Vec3f const v = len < 1e-9f ? Vec3f(0.0f) : d / len;
    bool const first = !(p.s0 > 0.0f), last = !(p.s1 < len);
    float const sa = first ? 0.0f : p.s0, sb = last ? len : p.s1;
    Vec3f const a = first ? b.p0 : b.p0 + v * sa, c = last ? b.p1 : b.p0 + v * sb;
    float const w =
        (max)(beam::width(b, f, a, sa), beam::width(b, f, c, sb)) + (first && last ? 0.0f : pad);
    Vec3f const r{w, w, w};
    return {(csk::min)(a, c) - r, (csk::max)(a, c) + r};
}

} // namespace detail
CSK_NAMESPACE_END

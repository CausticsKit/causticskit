// Cuts beams into pieces for a map's primitives (Jarosz et al. 2011 sec. 8.3). A piece is k times
// as long as the kernel is wide at its start; k is the fastest value tested per backend. A hit
// counts in the piece whose [s0, s1) contains its s, so up to rounding the image is unchanged.
#pragma once

#include <causticskit/beam.h>

#include <cmath>
#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

inline constexpr float kCpuPieceWidths = 16.0f, kOptixPieceWidths = 8.0f,
                       kInstancePieceWidths = 16.0f;
// The most pieces per beam. The last piece takes the rest, so this bounds the work, not the image.
inline constexpr uint32_t kMaxPieces = 1u << 16;

// cskBeamMapBuild's test: radius and cone_slope >= 0, finite ends, and the box the kernel reaches
// within +-1.844e18, past which Embree's builders drop a box [Emb rtcCommitScene].
CSK_HD inline bool valid_beam(beam::Header const& b, beam::PixelFootprint const& f) {
    if (!(b.radius >= 0.0f && b.cone_slope >= 0.0f && finite(b.p0) && finite(b.p1)))
        return false;
    Bounds3f const x = beam::bounds(b, f);
    for (int c = 0; c < 3; ++c)
        if (!(x.lo[c] > -1.844e18f && x.hi[c] < 1.844e18f))
            return false;
    return true;
}

// Beam b's unit axis and its length; 0 for a beam beam::hit refuses for its length.
CSK_HD inline Vec3f beam_axis(beam::Header const& b, float& len) {
    Vec3f const d = b.p1 - b.p0;
    len = length(d);
    return len < kMinBeamSize ? Vec3f(0.0f) : d / len;
}

// Calls push(Piece) for the pieces of beam i in order, each k widths long, and returns their
// count. A beam of width 0 at p0 (radius 0 and no footprint) is one piece.
template <class Push>
CSK_HD inline uint32_t cut(beam::Header const& b, beam::PixelFootprint const& f, float k,
                           uint32_t i, Push&& push) {
    float len;
    Vec3f const v = beam_axis(b, len);
    float s0 = -INFINITY;
    for (uint32_t n = 1;; ++n) {
        float const at = (max)(s0, 0.0f);
        float const s1 = at + k * beam::width(b, f, b.p0 + v * at, at);
        bool const last = n == kMaxPieces || !(s1 > at) || !(s1 < len);
        push(beam::Piece{i, s0, last ? INFINITY : s1});
        if (last)
            return n;
        s0 = s1;
    }
}

// The ends of piece p on the axis v of beam b: a at sa and c at sb from p0, clamped to the beam.
struct PieceEnds {
    Vec3f v, a, c;
    float sa, sb;
};
CSK_HD inline PieceEnds ends(beam::Header const& b, beam::Piece const& p) {
    float len;
    Vec3f const v = beam_axis(b, len);
    bool const first = !(p.s0 > 0.0f), last = !(p.s1 < len);
    float const sa = first ? 0.0f : p.s0, sb = last ? len : p.s1;
    return {v, first ? b.p0 : b.p0 + v * sa, last ? b.p1 : b.p0 + v * sb, sa, sb};
}

// The kernel's largest width between the ends e, as the width is convex along the beam.
CSK_HD inline float widest(beam::Header const& b, beam::PixelFootprint const& f,
                           PieceEnds const& e) {
    return (max)(beam::width(b, f, e.a, e.sa), beam::width(b, f, e.c, e.sb));
}

// How far rounding takes a hit of beam::hit out of its piece's box, if neither |p0| + s + w nor
// |o| exceeds r. A rounding moves a point by at most 2^-24 of a length, and at most 52 r add up: 3
// in the ray's point, 4 in the beam's and the ends, 20 in the distance and the widths, and 25 in s
// and the box's sides.
CSK_HD inline float hit_pad(float r) {
    return gamma(52) * r;
}

// The padding of piece p of beam b, for rays that start no farther from 0 than the piece and a
// perspective footprint's eye together. |o| is in 9 of hit_pad's roundings. A hit of a ray from
// farther off is lost if it is within rounding of the box's side.
CSK_HD inline float cut_pad(beam::Header const& b, beam::PixelFootprint const& f,
                            beam::Piece const& p) {
    PieceEnds const e = ends(b, p);
    float const eye = f.angle > 0.0f ? length(f.eye) : 0.0f;
    return hit_pad(length(b.p0) + e.sb + widest(b, f, e)) + gamma(9) * eye;
}

// The box the kernel reaches over piece p of beam b, padded by pad (cut_pad): the hull of the
// kernel's disks at the piece's ends (SmallUPBP PhotonBeam.hxx getSegmentAABB). It contains
// every exact hit because the width is convex along the beam.
CSK_HD inline Bounds3f bounds(beam::Header const& b, beam::PixelFootprint const& f,
                              beam::Piece const& p, float pad) {
    PieceEnds const e = ends(b, p);
    Vec3f const& v = e.v;
    // A unit disk's reach along axis i, sqrt(1 - v_i^2)
    Vec3f const r{std::sqrt(v.y * v.y + v.z * v.z), std::sqrt(v.x * v.x + v.z * v.z),
                  std::sqrt(v.x * v.x + v.y * v.y)};
    Vec3f const ra = r * beam::width(b, f, e.a, e.sa) + Vec3f(pad),
                rc = r * beam::width(b, f, e.c, e.sb) + Vec3f(pad);
    return {(csk::min)(e.a - ra, e.c - rc), (csk::max)(e.a + ra, e.c + rc)};
}

// The oriented box of piece p as the row-major 3x4 object-to-world matrix of the unit box
// [-1, 1]^3 [Wal20]. The box spans the piece's length and the larger width of its two ends, padded
// by pad (cut_pad). Returns false, with a cube of pad at p0, for a beam too short for beam::hit.
CSK_HD inline bool obb(beam::Header const& b, beam::PixelFootprint const& f, beam::Piece const& p,
                       float pad, float m[12]) {
    PieceEnds const e = ends(b, p);
    float const r = (max)(pad, 1e-12f); // OptiX inverts m, so r^3 must be a normal float
    bool const ok = dot(e.v, e.v) > 0.0f;
    Vec3f x{r, 0.0f, 0.0f}, y{0.0f, r, 0.0f}, z{0.0f, 0.0f, r}, o = b.p0;
    if (ok) {
        Frame const fr(e.v);
        float const w = widest(b, f, e) + r;
        x = e.v * (0.5f * (e.sb - e.sa) + r);
        y = fr.t * w;
        z = fr.b * w;
        o = 0.5f * (e.a + e.c);
    }
    float const t[12] = {x.x, y.x, z.x, o.x, x.y, y.y, z.y, o.y, x.z, y.z, z.z, o.z};
    for (int i = 0; i < 12; ++i)
        m[i] = t[i];
    return ok;
}

} // namespace detail
CSK_NAMESPACE_END

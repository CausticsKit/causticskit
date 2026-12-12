// Photon beams: the beam x camera-ray geometry and its kernel. The host's functor
// applies medium, phase and MIS (Jarosz et al. 2011 sec. 7.3; Conty & Kulla 2020 sec. 6.2).
#pragma once

#include <causticskit/math.h>
#include <causticskit/photon.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace beam {

// The segment a photon traversed in a medium and its kernel's width: `radius` at p0, growing
// by `cone_slope` a unit of length along it, as the photon's cone [CK20 eq. 5]. The host's
// record is a separate payload array in the same order.
struct Header {
    Vec3f p0, p1;
    float radius = 0.0f;
    uint16_t csk_reserved = 0; // the library's
    uint16_t host_bits = 0;    // free for the host, as PhotonNode's
    float cone_slope = 0.0f;   // last, so a 32 B header's initializers keep their meaning
};
static_assert(sizeof(Header) == 36, "a beam, shared with the device");

// The width no beam is narrower than where the camera sees it, the pixel's footprint: angle
// times the distance from the eye [CK20 6.2.1]. Angle 0 for none.
struct PixelFootprint {
    Vec3f eye;
    float angle = 0.0f;
};

// [s0, s1) of a beam's axis, a map's primitive: a beam's first piece starts at -inf and its last
// ends at +inf, so a hit lies in one of them.
struct Piece {
    uint32_t beam;
    float s0, s1;
};

// A GPU map's primitive (BeamMapView::pieces): a piece with a copy of its beam's header, so a
// hit reads one record, not the piece and then the header.
struct alignas(16) GpuPiece {
    Header header;
    Piece piece;
};
static_assert(sizeof(GpuPiece) == 48, "a GPU map's primitive, shared with the device");

// The kernel's width at x, s along the beam from p0.
CSK_HD inline float width(Header const& b, PixelFootprint const& f, Vec3f const& x, float s) {
    return (detail::max)(b.radius + b.cone_slope * s, f.angle * length(x - f.eye));
}

// The box the kernel reaches along the whole beam: its width is largest at an end, the cone's
// being linear and the footprint's convex. Its lo and hi are the API; the rest of
// detail::Bounds3f is the library's.
CSK_HD inline detail::Bounds3f bounds(Header const& b, PixelFootprint const& f = {}) {
    float const w = (detail::max)(width(b, f, b.p0, 0.0f), width(b, f, b.p1, length(b.p1 - b.p0)));
    Vec3f const r{w, w, w};
    return {(csk::min)(b.p0, b.p1) - r, (csk::max)(b.p0, b.p1) + r};
}

// One window of a camera ray.
struct Query {
    Vec3f origin, dir;
    float t_near = 0.0f;  // >= 0, as Embree's ray segments
    float t_far = 0.0f;   // at the culling distance or the window's end
    float u_width = 0.0f; // one width draw for every beam [CK20 6.2.1]
    float w_pixel = 0.0f; // the pixel's footprint; <= 0: the map's at the hit, else w
    float time = -1.0f;   // the camera path's, a fraction of the shutter; < 0 for none
};

// A window Embree takes as a ray [Emb RayK::valid]: t_near and t_far >= 0, origin and dir within
// +-1.844e18. From six times that, hit's dot of the two overflows and the NaN that follows
// passes its tests.
CSK_HD inline bool valid(Query const& q) {
    bool ok = q.t_near >= 0.0f && q.t_far >= 0.0f;
    for (int c = 0; c < 3; ++c)
        ok = ok && std::abs(q.origin[c]) <= 1.844e18f && std::abs(q.dir[c]) <= 1.844e18f;
    return ok;
}

// Where a beam meets the window: s along the beam from p0 (dir its unit direction), tc
// along the camera ray, d_cam = tc - t_near (>= 0), and the box kernel k = 1 / (2 w) over
// the randomised width w. The estimate is flux x sigma_s x Tr x phase x k / sin_theta.
struct Hit {
    Vec3f dir;
    float s, tc, d_cam, k, sin_theta;
};

// With a piece, only where s lies in its [s0, s1).
CSK_HD inline bool hit(Header const& b, Query const& q, Hit& h, PixelFootprint const& f = {},
                       Piece const* piece = nullptr) {
    Vec3f const bdir = b.p1 - b.p0;
    float const blen = length(bdir);
    if (blen < 1e-9f)
        return false;
    Vec3f const v = bdir / blen;
    Vec3f const u = q.dir;

    float const uv = dot(u, v);
    float const denom = 1.0f - uv * uv; // sin^2 between the lines
    // A parallel pair has no closest approach: GPUUPBP's test [MJ23], |cos^2 - 1| < 1e-5
    // (kernel/intersection.cuh:153); Jar11 7.3.1 finds 1/sin causes no numerical trouble.
    if (denom < 1e-5f)
        return false;

    Vec3f const w0 = q.origin - b.p0;
    float const a = dot(u, w0);
    float const bb = dot(v, w0);
    float const s = (bb - uv * a) / denom;
    if (s < 0.0f || s > blen || (piece && (s < piece->s0 || !(s < piece->s1))))
        return false;
    float const tc = (uv * bb - a) / denom;
    if (tc < q.t_near || tc > q.t_far)
        return false;

    // A width between the pixel's and the beam's own [CK20 6.2.1, Appendix A]. An unknown
    // pixel width is the footprint's at the hit, or where that is 0, w: the beam's own width
    // unrandomised, as Jar11 8.1's (on cskref's fog, a lower RMSE than Appendix A's 0 from 128
    // passes on).
    Vec3f const x = b.p0 + v * s;
    float const w = width(b, f, x, s);
    float const foot = f.angle * length(x - f.eye);
    float const wp = (detail::min)(q.w_pixel > 0.0f ? q.w_pixel : foot > 0.0f ? foot : w, w);
    float const wr = wp + (w - wp) * std::sqrt(detail::clamp(q.u_width, 0.0f, 1.0f));
    if (!(wr > 1e-7f)) // a NaN u_width too, which clamp keeps: no width
        return false;
    if (length((q.origin + u * tc) - x) >= wr)
        return false;

    h.dir = v;
    h.s = s;
    h.tc = tc;
    h.d_cam = (detail::max)(0.0f, tc - q.t_near);
    h.k = 1.0f / (2.0f * wr);
    h.sin_theta = std::sqrt(denom);
    return true;
}

// How far past a window's start the camera gathers beams: one draw of an exponential at
// sigma_cull [CK20 6.2.2], whose survival the host divides out as exp(-sigma_cull d_cam).
CSK_HD inline float cull_distance(float sigma_cull, float u) {
    return -std::log(1.0f - detail::clamp(u, 0.0f, 0.999999f)) / sigma_cull;
}

} // namespace beam

template <class R> struct BeamMapView {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint32_t n = 0;
    beam::GpuPiece const* pieces = nullptr; // a GPU map's primitives, where it has a structure
    beam::PixelFootprint footprint;
    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
    // Primitive p's beam.
    CSK_HD uint32_t beam(uint32_t p) const { return pieces ? pieces[p].piece.beam : p; }
    // beam::hit for primitive p: its beam's, within its piece.
    CSK_HD bool hit(uint32_t p, beam::Query const& q, beam::Hit& h) const {
        if (!pieces)
            return beam::hit(headers[p], q, h, footprint);
        return beam::hit(pieces[p].header, q, h, footprint, &pieces[p].piece);
    }
    // What cskBeamMapGather's visit of beam b gets, e.g. for a beam find's pair: h, and the time
    // weight returned, 0 where q misses b; bit for bit where both compile without a fused
    // multiply-add (conventions.md, Bits).
    CSK_HD float visit(uint32_t b, beam::Query const& q, beam::Hit& h) const {
        return beam::hit(headers[b], q, h, footprint)
                   ? time_kernel(times ? times + b : nullptr, q.time)
                   : 0.0f;
    }
};

// N channels summed in unsigned fixed point at 2^32 (OpenMM's scale, platforms/cuda/src/kernels/
// common.cu realToFixedPoint), so a sum does not depend on the order the traversal visits beams
// in (neither the CPU map's nor OptiX's is specified). A term rounds to the nearest 2^-32
// (detail::round_fixed), so one of at most 2^-33 adds nothing; one of 2^32 or more, +Inf too, is
// clamped below it, where the cast is defined; NaN and non-positive terms add nothing. A sum
// saturates at 2^64 - 1 (2^32), as detail::atomic_add's does. A host scales its terms into range.
// On the CPU, cskref fog's beam gather took 1.37x as long as with float sums.
template <std::size_t N> struct FixedSum {
    static constexpr float kFix = 4294967296.0f; // 2^32, so the products are exact in float
    uint64_t fx[N] = {};

    CSK_HD void add(int c, float v) {
        // A guard, not an early return on !(v > 0), which GCC's -ffinite-math-only folds to
        // v <= 0, letting a NaN in.
        if (v > 0.0f) {
            uint64_t const s = fx[c] + detail::round_fixed((detail::min)(v, 0x1.fffffep31f) * kFix);
            fx[c] = s < fx[c] ? ~uint64_t{0} : s; // the add first (docs/conventions.md, Bits)
        }
    }
    CSK_HD float value(int c) const { return static_cast<float>(fx[c]) / kFix; }
};

CSK_NAMESPACE_END

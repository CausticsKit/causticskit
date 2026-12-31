// Photon beams: the geometry and kernels of beam x camera ray and beam x point [Jar11 6.2,
// 7.3; CK20 6.2]. The host's functor applies the medium, the phase function and MIS.
#pragma once

#include <causticskit/math.h>
#include <causticskit/photon.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {
// beam::hit refuses a shorter beam and a kernel no wider. The squares of anything longer lose no
// more than a rounding when subnormals are flushed to zero (fp_env.h).
inline constexpr float kMinBeamSize = 0x1p-50f;
} // namespace detail

namespace beam {

// The segment a photon travelled in a medium, and the width of its kernel: `radius` at p0,
// growing by `cone_slope` per unit of length along the beam, like the photon's cone [CK20
// 4.3]. The host's records are a separate array in the same order.
struct Header {
    Vec3f p0, p1;
    float radius = 0.0f;
    uint16_t csk_reserved = 0; // used by the library
    uint16_t host_bits = 0;    // free for the host, like PhotonHeader::host_bits
    float cone_slope = 0.0f;   // last, so a braced initialiser may omit it
};
static_assert(sizeof(Header) == 36, "a beam, shared with the device");

// The pixel footprint: where the camera sees a beam, the beam is no narrower than a pixel [CK20
// 6.2.1]. A perspective camera's pixel has an angle and an orthographic one's a width. 0 for both
// means no footprint.
struct PixelFootprint {
    Vec3f eye;
    float angle = 0.0f;
    float width = 0.0f;

    CSK_HD float at(Vec3f const& x) const { return width + angle * length(x - eye); }
};

// A primitive of a map: the part [s0, s1) of a beam's axis. A beam's first piece starts at
// -inf and its last ends at +inf, so every hit lies in one piece.
struct Piece {
    uint32_t beam;
    float s0, s1;
};

// A primitive of a GPU map (BeamMapView::pieces): a piece with a copy of its beam's header,
// so a hit test reads one record.
struct alignas(16) GpuPiece {
    Header header;
    Piece piece;
};
static_assert(sizeof(GpuPiece) == 48, "a GPU map's primitive, shared with the device");

// The kernel's width at the point x, which lies s along the beam from p0.
CSK_HD inline float width(Header const& b, PixelFootprint const& f, Vec3f const& x, float s) {
    return (detail::max)(b.radius + b.cone_slope * s, f.at(x));
}

// The box that the kernel reaches along the whole beam. The width is largest at one end,
// because the cone's width is linear and the footprint's is convex. Only lo and hi of the
// result are public API.
CSK_HD inline detail::Bounds3f bounds(Header const& b, PixelFootprint const& f = {}) {
    float const w = (detail::max)(width(b, f, b.p0, 0.0f), width(b, f, b.p1, length(b.p1 - b.p0)));
    Vec3f const r{w, w, w};
    return {(csk::min)(b.p0, b.p1) - r, (csk::max)(b.p0, b.p1) + r};
}

// One window of a camera ray.
struct Query {
    Vec3f origin, dir;               // dir has unit length
    float t_near = 0.0f;             // >= 0
    float t_far = detail::kInfinity; // the end of the window, or the culling distance
    float u_width = 0.0f;            // one uniform sample for every beam's width [CK20 6.2.1]
    float w_pixel = 0.0f;            // the pixel's width; <= 0: the map's footprint at the hit
    float time = -1.0f;              // camera time as a fraction of the shutter; < 0 for none
};

// Whether Embree accepts the window as a ray [Emb RayK::valid]: t_near and t_far >= 0, origin
// and dir within +-1.844e18. From six times that range, a dot product in beam::hit overflows to
// a NaN that passes its tests.
CSK_HD inline bool valid(Query const& q) {
    bool ok = q.t_near >= 0.0f && q.t_far >= 0.0f;
    for (int c = 0; c < 3; ++c)
        ok = ok && std::abs(q.origin[c]) <= 1.844e18f && std::abs(q.dir[c]) <= 1.844e18f;
    return ok;
}

// Where a beam meets the window: s along the beam from p0, dir the beam's unit direction, tc
// along the camera ray, d_cam = tc - t_near (>= 0) and the box kernel k = 1 / (2 w) for the
// randomised width w. The estimate is flux x sigma_s x Tr x phase x k / sin_theta.
struct Hit {
    Vec3f dir;
    float s, tc, d_cam, k, sin_theta;
};

// Tests beam b against window q and fills h. With a piece, a hit needs s in [s0, s1).
CSK_HD inline bool hit(Header const& b, Query const& q, Hit& h, PixelFootprint const& f = {},
                       Piece const* piece = nullptr) {
    Vec3f const bdir = b.p1 - b.p0;
    float const blen = length(bdir);
    if (blen < detail::kMinBeamSize)
        return false;
    Vec3f const v = bdir / blen;
    Vec3f const u = q.dir;

    float const uv = dot(u, v);
    float const denom = 1.0f - uv * uv; // sin^2 of the angle between the lines
    // Near-parallel lines have no closest approach: GPUUPBP's test and threshold [MJ23]
    // (kernel/intersection.cuh:153).
    if (denom < 1e-5f)
        return false;

    Vec3f const w0 = q.origin - b.p0;
    float const a = dot(u, w0);
    float const bb = dot(v, w0);
    float const tc = (uv * bb - a) / denom;
    if (tc < q.t_near || tc > q.t_far)
        return false;
    // The projection of the ray's point at tc. (bb - uv * a) / denom has an error that grows as
    // 1 / denom, which would take a hit out of its piece's box.
    float const s = bb + uv * tc;
    if (s < 0.0f || s > blen || (piece && (s < piece->s0 || !(s < piece->s1))))
        return false;

    // A random width between the pixel's and the beam's own [CK20 6.2.1, Appendix A]. Without
    // q.w_pixel, the pixel's width is the map's footprint at the hit. Without a footprint it
    // is w, so the beam keeps its own width [Jar11 8.1]: tested a lower RMSE than Appendix A's 0
    // in long runs.
    Vec3f const x = b.p0 + v * s;
    float const w = width(b, f, x, s);
    float const foot = f.at(x);
    float const wp = (detail::min)(q.w_pixel > 0.0f ? q.w_pixel : foot > 0.0f ? foot : w, w);
    float const wr = wp + (w - wp) * std::sqrt(detail::clamp(q.u_width, 0.0f, 1.0f));
    if (!(wr > detail::kMinBeamSize)) // also a NaN u_width, which clamp passes through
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

// Where a beam's kernel holds a point: the point x beam estimate with a 2D blur [Jar11 6.2, eq.
// 24], UPBP's B-P2D [KGH14]. s is the distance along the beam from p0 to the point's projection, d2
// the squared distance from the axis, r the kernel radius there and k = 1 / (pi r^2), the Uniform
// kernel. The estimate is flux x sigma_s x Tr(s) x phase x k. For another 2D kernel, replace k by
// csk::kernel(K, 1, d2, r).
struct PointHit {
    Vec3f dir;
    float s, d2, r, k;
};

// Tests beam b against the point q.x and fills h. r is the beam's width at s, clipped by
// q.r > 0 like a photon's radius (kernel_radius). A hit needs d2 < r^2 and r above the least
// width. With a piece, a hit needs s in [s0, s1). q.time is not read here: the host applies
// the beam's time kernel.
CSK_HD inline bool hit(Header const& b, csk::Query const& q, PointHit& h,
                       PixelFootprint const& f = {}, Piece const* piece = nullptr) {
    Vec3f const bdir = b.p1 - b.p0;
    float const blen = length(bdir);
    if (blen < detail::kMinBeamSize)
        return false;
    Vec3f const v = bdir / blen;
    float const s = dot(v, q.x - b.p0);
    if (!(s >= 0.0f && s <= blen) || (piece && !(s >= piece->s0 && s < piece->s1)))
        return false;
    Vec3f const a = b.p0 + v * s;
    Vec3f const e = q.x - a;
    float const d2 = dot(e, e);
    float const r = kernel_radius(width(b, f, a, s), q.r);
    // Positive tests, so a NaN fails them
    if (!(r > detail::kMinBeamSize && d2 < r * r))
        return false;
    h.dir = v;
    h.s = s;
    h.d2 = d2;
    h.r = r;
    h.k = 1.0f / (pi<float> * r * r);
    return true;
}

// How far past the start of a window the camera gathers beams: one exponential sample at rate
// sigma_cull [CK20 6.2.2]. The host divides each hit by the survival exp(-sigma_cull d_cam).
// A sigma_cull of 0 gives infinity: no culling.
CSK_HD inline float cull_distance(float sigma_cull, float u) {
    return sigma_cull > 0.0f ? -std::log(1.0f - detail::clamp(u, 0.0f, 1.0f)) / sigma_cull
                             : detail::kInfinity;
}

} // namespace beam

template <class R> struct BeamMapView {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint32_t n = 0;
    beam::GpuPiece const* pieces = nullptr; // the primitives of a GPU map with an IAS or GAS
    beam::PixelFootprint footprint;
    bool instanced = false; // the primitives are instances (optix::beam_primitive)
    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
    CSK_HD uint32_t beam(uint32_t p) const { return pieces ? pieces[p].piece.beam : p; }
    // beam::hit for primitive p: the hit of its beam within its piece.
    CSK_HD bool hit(uint32_t p, beam::Query const& q, beam::Hit& h) const {
        if (!pieces)
            return beam::hit(headers[p], q, h, footprint);
        return beam::hit(pieces[p].header, q, h, footprint, &pieces[p].piece);
    }
    // What cskBeamMapGather's visit gets for beam b, e.g. for a pair of a beam find: fills h
    // and returns the time weight, or 0 if q misses b. The bits are the gather's when both
    // compile without FMA (docs/reference/determinism.md).
    CSK_HD float visit(uint32_t b, beam::Query const& q, beam::Hit& h) const {
        return beam::hit(headers[b], q, h, footprint)
                   ? time_kernel(times ? times + b : nullptr, q.time)
                   : 0.0f;
    }
    // The same for the point q.x [Jar11 6.2]. A host's OptiX program traces from q.x along +z
    // over [0, FLT_MIN], like a photon lookup (docs/reference/gpu.md), tests q in world space
    // and reports at optixGetRayTmax().
    CSK_HD bool hit(uint32_t p, Query const& q, beam::PointHit& h) const {
        if (!pieces)
            return beam::hit(headers[p], q, h, footprint);
        return beam::hit(pieces[p].header, q, h, footprint, &pieces[p].piece);
    }
    CSK_HD float visit(uint32_t b, Query const& q, beam::PointHit& h) const {
        return beam::hit(headers[b], q, h, footprint)
                   ? time_kernel(times ? times + b : nullptr, q.time)
                   : 0.0f;
    }
};

// N channels summed in unsigned fixed point at 2^32 (the scale of OpenMM's realToFixedPoint,
// platforms/cuda/src/kernels/common.cu), so a sum does not depend on the order in which a traversal
// visits beams. A term rounds to the nearest 2^-32, so one of at most 2^-33 adds nothing. One of
// 2^32 or more is clamped just below 2^32. NaN and non-positive terms add nothing. A sum saturates
// at 2^64 - 1, which is 2^32 in host units. The host scales its terms into this range.
template <std::size_t N> struct FixedSum {
    static constexpr float kFix = 4294967296.0f; // 2^32, so the quotients are exact in float
    uint64_t fx[N] = {};

    CSK_HD void add(int c, float v) {
        // A guard, not an early return on !(v > 0), which GCC's -ffinite-math-only folds to
        // v <= 0, letting a NaN in.
        if (v > 0.0f)
            fx[c] =
                detail::add_saturating(fx[c], detail::to_fixed((detail::min)(v, 0x1.fffffep31f)));
    }
    CSK_HD float value(int c) const { return static_cast<float>(fx[c]) / kFix; }
};

CSK_NAMESPACE_END

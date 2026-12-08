// Photon beams: the beam x camera-ray geometry and its kernel. The host's functor
// applies medium, phase and MIS (Jarosz et al. 2011 sec. 7.3; Conty & Kulla 2020 sec. 6.2).
#pragma once

#include <causticskit/math.h>
#include <causticskit/photon.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace beam {

// The segment a photon traversed in a medium and its kernel radius; the host's record
// is a separate payload array in the same order.
struct Header {
    Vec3f p0, p1;
    float radius = 0.0f;
    uint16_t csk_reserved = 0; // the library's
    uint16_t host_bits = 0;    // free for the host, as PhotonNode's (mr-sanders: refracted)
};
static_assert(sizeof(Header) == 32, "a beam, shared with the device");

// The box a beam's kernel reaches (mr-sanders beam_gather.h beam_bounds). Its lo and hi are
// the API; the rest of detail::Bounds3f is the library's.
CSK_HD inline detail::Bounds3f bounds(Header const& b) {
    Vec3f const r{b.radius, b.radius, b.radius};
    return {(csk::min)(b.p0, b.p1) - r, (csk::max)(b.p0, b.p1) + r};
}

// One window of a camera ray.
struct Query {
    Vec3f origin, dir;
    float t_near = 0.0f;  // >= 0, as Embree's ray segments and MRS's windows
    float t_far = 0.0f;   // at the culling distance or the window's end
    float u_width = 0.0f; // one width draw for every beam [CK20 6.2.1]
    float w_pixel = 0.0f; // the pixel's footprint; <= 0: unknown
    float time = -1.0f;   // the camera path's, a fraction of the shutter; < 0 for none
};

// Where a beam meets the window: s along the beam from p0 (dir its unit direction), tc
// along the camera ray, d_cam = tc - t_near (>= 0), and the box kernel k = 1 / (2 w) over
// the randomised width w. The estimate is flux x sigma_s x Tr x phase x k / sin_theta.
struct Hit {
    Vec3f dir;
    float s, tc, d_cam, k, sin_theta;
};

CSK_HD inline bool hit(Header const& b, Query const& q, Hit& h) {
    Vec3f const bdir = b.p1 - b.p0;
    float const blen = length(bdir);
    if (blen < 1e-9f)
        return false;
    Vec3f const v = bdir / blen;
    Vec3f const u = q.dir;

    float const uv = dot(u, v);
    float const denom = 1.0f - uv * uv; // sin^2 between the lines
    // A parallel pair has no closest approach; sin^2 < 1e-5: unsourced (SmallUPBP's test),
    // and Jar11 7.3.1 finds 1/sin causes no numerical trouble.
    if (denom < 1e-5f)
        return false;

    Vec3f const w0 = q.origin - b.p0;
    float const a = dot(u, w0);
    float const bb = dot(v, w0);
    float const s = (bb - uv * a) / denom;
    if (s < 0.0f || s > blen)
        return false;
    float const tc = (uv * bb - a) / denom;
    if (tc < q.t_near || tc > q.t_far)
        return false;

    // A width between the pixel's and the beam's own [CK20 6.2.1, Appendix A]; an unknown
    // pixel width is 0.05 w (unsourced, mr-sanders).
    float const w = b.radius;
    float const wp = (detail::min)(q.w_pixel > 0.0f ? q.w_pixel : 0.05f * w, w);
    float const wr = wp + (w - wp) * std::sqrt(detail::clamp(q.u_width, 0.0f, 1.0f));
    if (!(wr > 1e-7f)) // a NaN u_width too, which clamp keeps: no width
        return false;
    if (length((q.origin + u * tc) - (b.p0 + v * s)) >= wr)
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
    CSK_HD R const& operator[](uint32_t i) const { return records[i]; }
};

// N channels summed in 32.32 fixed point, so a sum does not depend on the order the
// traversal visits beams in (neither the CPU map's nor OptiX's is specified). As mr-sanders, a
// term is clamped at 1e6, +Inf too, so a firefly cannot overflow; NaN and non-positive
// terms add nothing. A term rounds to the nearest 2^-32, ties to even, as AMBER's SPFP
// rounds forces (pmemd.cuda's fast_llrintf), so small terms sum without bias (mr-sanders
// truncates: about half a unit low an add). The split into integer and fraction is exact,
// so the bits are the same on a device and on a host in any rounding mode.
template <std::size_t N> struct FixedSum {
    static constexpr float kFix = 4294967296.0f; // 2^32, so the products are exact in float
    uint64_t fx[N] = {};

    CSK_HD void add(int c, float v) {
        // A guard, not an early return on !(v > 0), which GCC's -ffinite-math-only folds to
        // v <= 0, letting a NaN in.
        if (v > 0.0f) {
            float const x = (detail::min)(v, 1.0e6f) * kFix;
            uint64_t const i = static_cast<uint64_t>(x);
            float const f = x - static_cast<float>(i);
            fx[c] += i + uint64_t{f > 0.5f || (f == 0.5f && (i & 1u))};
        }
    }
    CSK_HD float value(int c) const { return static_cast<float>(fx[c]) / kFix; }
};

CSK_NAMESPACE_END

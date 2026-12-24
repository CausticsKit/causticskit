// The beam gathers for a ray window and for a point: traversals of a map's BVH (beam_bvh.h) on
// Embree's SIMD types, four lanes per test with SSE2 or NEON and eight with AVX. Each lane
// computes what the scalar beam::hit computes, so results do not depend on the instruction set.
#include <cmath>
#include <common/simd/simd.h>
#include <limits>

#include "beam_bvh.h"
#include "isa.h"

CSK_NAMESPACE_BEGIN
namespace detail {
CSK_ISA_BEGIN

namespace {

#if defined(__AVX__)
constexpr int kLanes = 8;
#else
constexpr int kLanes = 4;
#endif
static_assert(kBeamWide % kLanes == 0);
using F = embree::vfloat<kLanes>;

// Widens a slab's far side for rounding: 1 + 2 gamma(3) (pbrt-v4 Bounds3::IntersectP).
constexpr float kUlp = 0.5f * std::numeric_limits<float>::epsilon();
constexpr float kFar = 1.0f + 2.0f * (3.0f * kUlp / (1.0f - 3.0f * kUlp));

// The same sum in the same order as csk::dot.
inline F dot3(F const* a, F const* b) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

} // namespace

void gather_beams(uintptr_t root, beam::PixelFootprint const& f, beam::Query const& q,
                  PhotonTime const* times, CSKBeamVisitFunction visit, void* user) {
    float const origin[3] = {q.origin.x, q.origin.y, q.origin.z};
    float const dir[3] = {q.dir.x, q.dir.y, q.dir.z};
    F o[3], u[3], rd[3];
    bool neg[3];
    for (int a = 0; a < 3; ++a) {
        // As Embree's rcp_safe: a ray parallel to a slab never computes 0 x inf. A valid ray's
        // reciprocal is also never 0 under FTZ; 0 times an empty slot's inf would be a NaN.
        float const r = 1.0f / (std::abs(dir[a]) < 1e-18f ? 1e-18f : dir[a]);
        o[a] = origin[a];
        u[a] = dir[a];
        rd[a] = r;
        neg[a] = r < 0.0f;
    }
    F const tn = q.t_near, tf = q.t_far;
    // The terms of beam::hit's width that depend only on the query.
    bool const pixel = q.w_pixel > 0.0f;
    float const sqrt_u = std::sqrt(clamp(q.u_width, 0.0f, 1.0f));

    // A node pops itself and pushes at most its children, and the builder stops at kBeamDepth.
    uintptr_t todo[1 + (kBeamWide - 1) * kBeamDepth];
    int top = 0;
    todo[top++] = root;
    while (top) {
        uintptr_t const p = todo[--top];
        if (!(p & 1u)) {
            BeamNode const& n = *reinterpret_cast<BeamNode const*>(p);
            for (int h = 0; h < kBeamWide; h += kLanes) {
                F t0 = tn, t1 = tf;
                for (int a = 0; a < 3; ++a) {
                    F const front = F::load((neg[a] ? n.hi[a] : n.lo[a]) + h);
                    F const back = F::load((neg[a] ? n.lo[a] : n.hi[a]) + h);
                    t0 = embree::max((front - o[a]) * rd[a], t0);
                    t1 = embree::min((back - o[a]) * rd[a], t1);
                }
                for (size_t m = embree::movemask(t0 <= t1 * kFar); m; m &= m - 1)
                    todo[top++] = n.child[size_t(h) + embree::bsf(m)];
            }
            continue;
        }
        BeamLeaf const& l = *reinterpret_cast<BeamLeaf const*>(p & ~uintptr_t{1});
        for (uint32_t h = 0; h < l.n; h += kLanes) {
            // beam::hit with one piece per lane: the same operations in the same order. The tests
            // use only < and <=, which are false on a NaN in every instruction set.
            F const len = F::load(l.len + h);
            F const v[3] = {F::load(l.dir[0] + h), F::load(l.dir[1] + h), F::load(l.dir[2] + h)};
            F const p0[3] = {F::load(l.p0[0] + h), F::load(l.p0[1] + h), F::load(l.p0[2] + h)};
            F const uv = dot3(u, v);
            F const denom = 1.0f - uv * uv;
            F const w0[3] = {o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]};
            F const a = dot3(u, w0), bb = dot3(v, w0);
            F const s = (bb - uv * a) / denom, tc = (uv * bb - a) / denom;
            // beam::width at x; the select matches detail::max
            F const x[3] = {p0[0] + v[0] * s, p0[1] + v[1] * s, p0[2] + v[2] * s};
            F const xe[3] = {x[0] - f.eye.x, x[1] - f.eye.y, x[2] - f.eye.z};
            F const cone = F::load(l.radius + h) + F::load(l.cone_slope + h) * s;
            F const foot = f.angle * embree::sqrt(dot3(xe, xe));
            F const w = select(cone < foot, foot, cone);
            F const wpx = pixel ? F(q.w_pixel) : select(0.0f < foot, foot, w);
            F const wp = select(w < wpx, w, wpx); // unqualified: vfloat4's is a friend
            F const wr = wp + (w - wp) * sqrt_u;
            F const e[3] = {(o[0] + u[0] * tc) - x[0], (o[1] + u[1] * tc) - x[1],
                            (o[2] + u[2] * tc) - x[2]};
            auto const miss = (len < kMinBeamLength) | (denom < 1e-5f) | (s < 0.0f) | (len < s) |
                              (s < F::load(l.s0 + h)) | (F::load(l.s1 + h) <= s) | (tc < tn) |
                              (tf < tc) | (wr <= embree::sqrt(dot3(e, e)));
            for (size_t m = embree::movemask(!miss & (kMinBeamWidth < wr)); m; m &= m - 1) {
                size_t const j = embree::bsf(m);
                uint32_t const index = l.index[h + j];
                float const kt = time_kernel(times ? times + index : nullptr, q.time);
                if (!(kt > 0.0f))
                    continue;
                CSKBeamHit const hit{{v[0][j], v[1][j], v[2][j]},
                                     s[j],
                                     tc[j],
                                     (max)(0.0f, tc[j] - q.t_near),
                                     1.0f / (2.0f * wr[j]),
                                     std::sqrt(denom[j])};
                visit(user, index, &hit, kt);
            }
        }
    }
}

// The same traversal for a point: a box must contain it, and a leaf runs beam::hit for a PointHit.
void gather_point_beams(uintptr_t root, beam::PixelFootprint const& f, Query const& q,
                        PhotonTime const* times, CSKBeamPointVisitFunction visit, void* user) {
    F const x[3] = {q.x.x, q.x.y, q.x.z};
    bool const clip = q.r > 0.0f; // as kernel_radius
    F const qr = q.r;

    uintptr_t todo[1 + (kBeamWide - 1) * kBeamDepth];
    int top = 0;
    todo[top++] = root;
    while (top) {
        uintptr_t const p = todo[--top];
        if (!(p & 1u)) {
            BeamNode const& n = *reinterpret_cast<BeamNode const*>(p);
            for (int h = 0; h < kBeamWide; h += kLanes) {
                auto in = (F::load(n.lo[0] + h) <= x[0]) & (x[0] <= F::load(n.hi[0] + h));
                for (int a = 1; a < 3; ++a)
                    in = in & (F::load(n.lo[a] + h) <= x[a]) & (x[a] <= F::load(n.hi[a] + h));
                for (size_t m = embree::movemask(in); m; m &= m - 1)
                    todo[top++] = n.child[size_t(h) + embree::bsf(m)];
            }
            continue;
        }
        BeamLeaf const& l = *reinterpret_cast<BeamLeaf const*>(p & ~uintptr_t{1});
        for (uint32_t h = 0; h < l.n; h += kLanes) {
            F const len = F::load(l.len + h);
            F const v[3] = {F::load(l.dir[0] + h), F::load(l.dir[1] + h), F::load(l.dir[2] + h)};
            F const p0[3] = {F::load(l.p0[0] + h), F::load(l.p0[1] + h), F::load(l.p0[2] + h)};
            F const w0[3] = {x[0] - p0[0], x[1] - p0[1], x[2] - p0[2]};
            F const s = dot3(v, w0);
            F const a[3] = {p0[0] + v[0] * s, p0[1] + v[1] * s, p0[2] + v[2] * s};
            F const e[3] = {x[0] - a[0], x[1] - a[1], x[2] - a[2]};
            F const d2 = dot3(e, e);
            // beam::width at a, then kernel_radius; the selects match detail::max and detail::min
            F const ae[3] = {a[0] - f.eye.x, a[1] - f.eye.y, a[2] - f.eye.z};
            F const cone = F::load(l.radius + h) + F::load(l.cone_slope + h) * s;
            F const foot = f.angle * embree::sqrt(dot3(ae, ae));
            F const w = select(cone < foot, foot, cone);
            F const r = clip ? select(qr < w, qr, w) : w;
            auto const ok = (kMinBeamLength <= len) & (0.0f <= s) & (s <= len) &
                            (F::load(l.s0 + h) <= s) & (s < F::load(l.s1 + h)) &
                            (kMinBeamWidth < r) & (d2 < r * r);
            for (size_t m = embree::movemask(ok); m; m &= m - 1) {
                size_t const j = embree::bsf(m);
                uint32_t const index = l.index[h + j];
                float const kt = time_kernel(times ? times + index : nullptr, q.time);
                if (!(kt > 0.0f))
                    continue;
                CSKBeamPointHit const hit{{v[0][j], v[1][j], v[2][j]},
                                          s[j],
                                          d2[j],
                                          r[j],
                                          1.0f / (pi<float> * r[j] * r[j])};
                visit(user, index, &hit, kt);
            }
        }
    }
}

CSK_ISA_END
} // namespace detail
CSK_NAMESPACE_END

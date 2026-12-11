// The beam gather's walk over a map's BVH (beam_bvh.h) on Embree's SIMD types: four lanes a
// test at SSE2 or AArch64's NEON, eight from AVX. Every lane's floats are the scalar code's,
// so the beams visited and their hits do not depend on the instruction set, nor on which of
// this source's objects (isa.h) a device picks.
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

// A slab's far side grown for the three roundings of (plane - o) * (1 / d) [pbrt-v4
// Bounds3::IntersectP, 1 + 2 gamma(3)].
constexpr float kUlp = 0.5f * std::numeric_limits<float>::epsilon();
constexpr float kFar = 1.0f + 2.0f * (3.0f * kUlp / (1.0f - 3.0f * kUlp));

// csk::dot's sum in its order.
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
        // Embree's rcp_safe (min_rcp_input): a ray along a slab meets no 0 x inf. Nor is a
        // valid ray's reciprocal 0 under FTZ, which an empty slot's inf would make a NaN.
        float const r = 1.0f / (std::abs(dir[a]) < 1e-18f ? 1e-18f : dir[a]);
        o[a] = origin[a];
        u[a] = dir[a];
        rd[a] = r;
        neg[a] = r < 0.0f;
    }
    F const tn = q.t_near, tf = q.t_far;
    // beam::hit's width terms that are the query's alone.
    bool const pixel = q.w_pixel > 0.0f;
    float const sqrt_u = std::sqrt(clamp(q.u_width, 0.0f, 1.0f));

    // A node pops itself and pushes at most its children; the builder stops at kBeamDepth.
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
            // beam::hit, a lane a piece: its operations in its order, and its tests by < and <=
            // alone, which every instruction set's compare leaves false on a NaN.
            F const len = F::load(l.len + h);
            F const v[3] = {F::load(l.dir[0] + h), F::load(l.dir[1] + h), F::load(l.dir[2] + h)};
            F const p0[3] = {F::load(l.p0[0] + h), F::load(l.p0[1] + h), F::load(l.p0[2] + h)};
            F const uv = dot3(u, v);
            F const denom = 1.0f - uv * uv;
            F const w0[3] = {o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]};
            F const a = dot3(u, w0), bb = dot3(v, w0);
            F const s = (bb - uv * a) / denom, tc = (uv * bb - a) / denom;
            // beam::width at x, detail::max's select
            F const x[3] = {p0[0] + v[0] * s, p0[1] + v[1] * s, p0[2] + v[2] * s};
            F const xe[3] = {x[0] - f.eye.x, x[1] - f.eye.y, x[2] - f.eye.z};
            F const cone = F::load(l.radius + h) + F::load(l.cone_slope + h) * s;
            F const foot = f.angle * embree::sqrt(dot3(xe, xe));
            F const w = select(cone < foot, foot, cone);
            F const wpx = pixel ? F(q.w_pixel) : select(0.0f < foot, foot, 0.05f * w);
            F const wp = select(w < wpx, w, wpx); // unqualified: vfloat4's is a friend
            F const wr = wp + (w - wp) * sqrt_u;
            F const e[3] = {(o[0] + u[0] * tc) - x[0], (o[1] + u[1] * tc) - x[1],
                            (o[2] + u[2] * tc) - x[2]};
            auto const miss = (len < 1e-9f) | (denom < 1e-5f) | (s < 0.0f) | (len < s) |
                              (s < F::load(l.s0 + h)) | (F::load(l.s1 + h) <= s) | (tc < tn) |
                              (tf < tc) | (wr <= embree::sqrt(dot3(e, e)));
            for (size_t m = embree::movemask(!miss & (1e-7f < wr)); m; m &= m - 1) {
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

CSK_ISA_END
} // namespace detail
CSK_NAMESPACE_END

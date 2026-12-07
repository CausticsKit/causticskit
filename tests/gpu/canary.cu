// The miscompile canary (critic G12): mr-sanders' texture_lookup loop before 6585c76
// (src/sanders/gpu/kernel/texture.h:66-110, 202-228 at 64dafe0), which OptiX 9.1 on driver
// 615.78 compiled inside mr-sanders' OSL groups into a peeled first probe and a body unrolled
// by two behind an always-true guard, so a lookup summed only its probes 0 and 1; its PTX was
// right and level 0 correct. Verbatim, with what the function computed before the loop read
// from the launch params, and OSL's TextureOpt cut to the interpolation mode the loop reads.
#include "programs.h"

#include <algorithm>
#include <optix.h>

extern "C" __constant__ CanaryParams params;

namespace {

enum : int { kProbeBilinear, kProbeClosest, kProbeFilters };
enum class Interp { Closest, Bilinear, Bicubic, SmartBicubic };

__device__ ::float4 texture_lookup(CanaryParams const& dt, CanaryLookup const& l) {
    struct {
        Interp interpmode;
    } const o{static_cast<Interp>(l.interp)};
    int const wrap = dt.wrap;
    float const s = l.s, t = l.t, aspect = l.aspect, major = l.major, minor = l.minor,
                theta = l.theta, blend = l.blend;
    int const lo = l.lo, hi = l.hi, nat_s = l.nat_s, nat_t = l.nat_t;
    auto const dim = [](int d, int m) { return d >> m > 1 ? d >> m : 1; };
    auto const add = [](::float4& a, float w, ::float4 b) {
        a.x += w * b.x; a.y += w * b.y; a.z += w * b.z; a.w += w * b.w;
    };
    auto const fetch = [&](int probe, int m, float x, float y) {
        return tex2DLod<::float4>(static_cast<cudaTextureObject_t>(dt.tex[probe][wrap]),
                                  x, y, static_cast<float>(m));
    };
    // sample_closest, sample_bilinear and sample_bicubic. The bicubic is OIIO's
    // B-spline, as four bilinear taps (Sigg and Hadwiger 2005).
    auto const probe = [&](Interp mode, int m, float x, float y) {
        float const w = static_cast<float>(dim(dt.width, m));
        float const h = static_cast<float>(dim(dt.height, m));
        if (mode == Interp::Closest) {
            // OIIO's rounding, then that texel's centre: the unit's fixed-point
            // addressing rounds near a boundary its own way.
            auto const texel = [](float c) {
                float const i = floorf(c);
                return (c - i > 0.5f ? i + 1.0f : i) + 0.5f;
            };
            return fetch(kProbeClosest, m, texel(x * w - 0.5f) / w, texel(y * h - 0.5f) / h);
        }
        if (mode != Interp::Bicubic) return fetch(kProbeBilinear, m, x, y);
        // A texel's two taps and their weights, in texel-centre units.
        auto const taps = [](float c, float& g0, float& g1, float& p0, float& p1) {
            float const i = floorf(c), f = c - i, e = 1.0f - f;
            float const w0 = (1.0f / 6.0f) * e * e * e;
            float const w1 = (2.0f / 3.0f) - 0.5f * f * f * (2.0f - f);
            float const w2 = (2.0f / 3.0f) - 0.5f * e * e * (2.0f - e);
            float const w3 = (1.0f / 6.0f) * f * f * f;
            g0 = w0 + w1;
            g1 = w2 + w3;
            p0 = i - 0.5f + w1 / g0;
            p1 = i + 1.5f + w3 / g1;
        };
        float gx0, gx1, x0, x1, gy0, gy1, y0, y1;
        taps(x * w - 0.5f, gx0, gx1, x0, x1);
        taps(y * h - 0.5f, gy0, gy1, y0, y1);
        ::float4 r{0.0f, 0.0f, 0.0f, 0.0f};
        add(r, gx0 * gy0, fetch(kProbeBilinear, m, x0 / w, y0 / h));
        add(r, gx1 * gy0, fetch(kProbeBilinear, m, x1 / w, y0 / h));
        add(r, gx0 * gy1, fetch(kProbeBilinear, m, x0 / w, y1 / h));
        add(r, gx1 * gy1, fetch(kProbeBilinear, m, x1 / w, y1 / h));
        return r;
    };
    ::float4 r{0.0f, 0.0f, 0.0f, 0.0f};

    // compute_ellipse_sampling, its axis already halved: these derivatives
    // span a pixel, so the ellipse's semi-axes are half of them.
    int const   n  = std::max(1, static_cast<int>(2.0f * aspect - 1.0f));
    float const LL = 2.0f * (major - minor);
    float const sm = 0.5f * LL * cosf(theta), tm = 0.5f * LL * sinf(theta);
    auto const pos = [&](int i) {
        return n == 2 ? (i ? 0.5f : -0.5f)
                      : 2.0f * (static_cast<float>(i) + 0.5f) / static_cast<float>(n) - 1.0f;
    };
    auto const weight = [&](int i) {
        if (n <= 2) return 1.0f;
        float const x = pos(i) * major / LL;
        return __expf(-2.0f * x * x);
    };
    float wsum = 0.0f;
    for (int i = 0; i < n; ++i) wsum += weight(i);

    for (int k = 0; k < 2; ++k) {
        float const lw = k ? blend : 1.0f - blend;
        if (lw == 0.0f) continue;
        int const m = k ? hi : lo;
        Interp mode = o.interpmode;
        if (mode == Interp::SmartBicubic)
            mode = m == 0 || dim(dt.width, m) < nat_s / 2 || dim(dt.height, m) < nat_t / 2
                 ? Interp::Bicubic : Interp::Bilinear;
        for (int i = 0; i < n; ++i)
            add(r, lw * weight(i) / wsum, probe(mode, m, s + pos(i) * sm, t + pos(i) * tm));
    }
    return r;
}

} // namespace

extern "C" __global__ void __raygen__canary() {
    uint32_t const i = optixGetLaunchIndex().x;
    ::float4 const r = texture_lookup(params, params.lookups[i]);
    float* const out = params.out + 4 * i;
    out[0] = r.x;
    out[1] = r.y;
    out[2] = r.z;
    out[3] = r.w;
}

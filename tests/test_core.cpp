// The header-only core against mr-sanders (verbatim copies in mrs/core_ref.h), pbrt and
// the papers' formulas (PLAN.md 9).
#include <causticskit/core.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "mrs/core_ref.h"
#include "support.h"

CSK_NAMESPACE_USE
using namespace csk;

// ---- pbrt-v3, github.com/mmp/pbrt-v3 at 13d871f: integrators/sppm.cpp's per-pixel update
// (lines 422-438) and integrators/bdpt.cpp's CorrectShadingNormal (lines 54-67), with the
// parts of core/spectrum.h and core/geometry.h they use. Casts are spelled for -Wconversion.
//
// pbrt source code is Copyright(c) 1998-2016 Matt Pharr, Greg Humphreys, and Wenzel Jakob.
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the following conditions are met:
// - Redistributions of source code must retain the above copyright notice, this list of
//   conditions and the following disclaimer.
// - Redistributions in binary form must reproduce the above copyright notice, this list of
//   conditions and the following disclaimer in the documentation and/or other materials
//   provided with the distribution.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
// OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
// MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
// TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
namespace pbrt3 {
using Float = float;

struct Spectrum { // CoefficientSpectrum<3>
    static const int nSamples = 3;
    Float c[nSamples] = {};

    Spectrum operator+(const Spectrum& s2) const {
        Spectrum ret = *this;
        for (int i = 0; i < nSamples; ++i)
            ret.c[i] += s2.c[i];
        return ret;
    }
    Spectrum operator*(const Spectrum& sp) const {
        Spectrum ret = *this;
        for (int i = 0; i < nSamples; ++i)
            ret.c[i] *= sp.c[i];
        return ret;
    }
    Spectrum operator*(Float a) const {
        Spectrum ret = *this;
        for (int i = 0; i < nSamples; ++i)
            ret.c[i] *= a;
        return ret;
    }
    Spectrum operator/(Float a) const {
        Spectrum ret = *this;
        for (int i = 0; i < nSamples; ++i)
            ret.c[i] /= a;
        return ret;
    }
};

struct SPPMPixel {
    Float radius = 0;
    struct {
        Spectrum beta;
    } vp;
    Float Phi[Spectrum::nSamples] = {};
    int M = 0;
    Float N = 0;
    Spectrum tau;
};

inline void update(SPPMPixel& p) {
    if (p.M > 0) {
        Float gamma = Float(2) / Float(3);
        Float Nnew = p.N + gamma * static_cast<Float>(p.M);
        Float Rnew = p.radius * std::sqrt(Nnew / (p.N + static_cast<Float>(p.M)));
        Spectrum Phi;
        for (int j = 0; j < Spectrum::nSamples; ++j)
            Phi.c[j] = p.Phi[j];
        p.tau = (p.tau + p.vp.beta * Phi) * (Rnew * Rnew) / (p.radius * p.radius);
        p.N = Nnew;
        p.radius = Rnew;
        p.M = 0;
        for (int j = 0; j < Spectrum::nSamples; ++j)
            p.Phi[j] = Float(0);
    }
}

struct Vector3f {
    Float x, y, z;
};
using Normal3f = Vector3f;
inline Float AbsDot(const Vector3f& v1, const Normal3f& n2) {
    return std::abs(v1.x * n2.x + v1.y * n2.y + v1.z * n2.z);
}
struct SurfaceInteraction {
    Normal3f n;
    struct {
        Normal3f n;
    } shading;
};
enum class TransportMode { Radiance, Importance };

inline Float CorrectShadingNormal(const SurfaceInteraction& isect, const Vector3f& wo,
                                  const Vector3f& wi, TransportMode mode) {
    if (mode == TransportMode::Importance) {
        Float num = AbsDot(wo, isect.shading.n) * AbsDot(wi, isect.n);
        Float denom = AbsDot(wo, isect.n) * AbsDot(wi, isect.shading.n);
        // wi is occasionally perpendicular to isect.shading.n; this is
        // fine, but we don't want to return an infinite or NaN value in
        // that case.
        if (denom == 0)
            return 0;
        return num / denom;
    } else
        return 1;
}
} // namespace pbrt3

// ---- pbrt-v4, github.com/mmp/pbrt-v4 at 20e41fd: util/sampling.h SampleDiscrete (lines
// 79-111), its span as a pointer and a count, and util/float.h's NextFloatDown, which for
// the positive finite floats it gets here is std::nextafter toward 0.
//
// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
namespace pbrt4 {
using Float = float;
static constexpr float OneMinusEpsilon = 0x1.fffffep-1f;

inline int SampleDiscrete(const Float* weights, int n, Float u, Float* pmf, Float* uRemapped) {
    // Handle empty _weights_ for discrete sampling
    if (n == 0) {
        if (pmf)
            *pmf = 0;
        return -1;
    }

    // Compute sum of _weights_
    Float sumWeights = 0;
    for (int i = 0; i < n; ++i)
        sumWeights += weights[i];

    // Compute rescaled $u'$ sample
    Float up = u * sumWeights;
    if (up == sumWeights)
        up = std::nextafter(up, Float(0));

    // Find offset in _weights_ corresponding to $u'$
    int offset = 0;
    Float sum = 0;
    while (sum + weights[offset] <= up) {
        sum += weights[offset++];
    }

    // Compute PMF and remapped _u_ value, if necessary
    if (pmf)
        *pmf = weights[offset] / sumWeights;
    if (uRemapped)
        *uRemapped = std::min((up - sum) / weights[offset], OneMinusEpsilon);

    return offset;
}
} // namespace pbrt4

namespace {

using csktest::beam_case;
using csktest::kInf;
using csktest::kNaN;
using csktest::Rng;
using csktest::same;

long double ld(float f) {
    return static_cast<long double>(f);
}

bool same(Vec2f a, mrs::Vec2f b) {
    return same(a.x, b.x) && same(a.y, b.y);
}
bool same(Vec3f a, mrs::Vec3f b) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}
bool same(Vec3f a, mrs::Color3f b) {
    return same(a.x, b.r) && same(a.y, b.g) && same(a.z, b.b);
}
bool same(pbrt3::Spectrum const& a, pbrt3::Spectrum const& b) {
    return std::memcmp(a.c, b.c, sizeof a.c) == 0;
}
mrs::Vec2f M(Vec2f v) {
    return {v.x, v.y};
}
mrs::Vec3f M(Vec3f v) {
    return {v.x, v.y, v.z};
}
pbrt3::Vector3f P(Vec3f v) {
    return {v.x, v.y, v.z};
}

} // namespace

// ---- kernels

TEST(Kernel, IntegratesToOneOverTheDisc) {
    // The photon kernels are 2D [Jen01c eq. 2.11 with k = 1; HJ09; Jar08 eq. 22]: the
    // midpoint rule in s.
    for (Kernel const k : {Kernel::Cone, Kernel::Uniform, Kernel::Biweight})
        for (float const r : {1e-3f, 0.37f, 1.0f, 250.0f}) {
            int const n = 1 << 16;
            long double const h = ld(r) / n;
            long double sum = 0;
            for (int i = 0; i < n; ++i) {
                long double const s = (i + 0.5L) * h;
                float const w = kernel(k, 1.0f, static_cast<float>(s * s), r);
                sum += ld(w) * 2 * pi<long double> * s * h;
            }
            EXPECT_NEAR(static_cast<double>(sum), 1.0, 1e-5) << static_cast<int>(k) << ' ' << r;
        }
}

TEST(TimeKernel, IntegratesToOneOnTheShutter) {
    // The box [CJ02 eq. 10] reflected at both ends [Sil86 2.10] is constant between these
    // cuts, so each piece's midpoint gives its integral.
    for (float const t : {0.0f, 1e-3f, 0.05f, 0.3f, 0.5f, 0.77f, 0.95f, 0.999f, 1.0f})
        for (float const h : {1e-3f, 0.01f, 0.2f, 0.5f, 0.7f, 0.999f}) {
            PhotonTime const d{t, h};
            long double const T = ld(t), H = ld(h);
            std::array<long double, 6> cut{0.0L, 1.0L, T - H, T + H, H - T, 2.0L - T - H};
            for (long double& c : cut)
                c = std::clamp(c, 0.0L, 1.0L);
            std::sort(cut.begin(), cut.end());
            long double sum = 0;
            for (size_t i = 0; i + 1 < cut.size(); ++i)
                sum += (cut[i + 1] - cut[i]) *
                       ld(time_kernel(&d, static_cast<float>((cut[i] + cut[i + 1]) / 2)));
            EXPECT_NEAR(static_cast<double>(sum), 1.0, 1e-4) << t << ' ' << h;
        }
}

TEST(TimeKernel, MatchesMrs) {
    Rng rng{1};
    float const special[] = {0.0f, 1.0f, 0.5f, -1.0f, kNaN, 1e-3f, 0.999f};
    for (int i = 0; i < 100000; ++i) {
        auto const draw = [&](float a, float b) {
            return i % 5 ? rng.in(a, b) : special[rng.next() % 7];
        };
        PhotonTime const d{draw(0.0f, 1.0f), draw(0.0f, 1.0f)};
        mrs::PhotonTime const m{d.t, d.h};
        float const u = draw(-0.1f, 1.0f);
        ASSERT_TRUE(same(time_kernel(&d, u), mrs::time_kernel(&m, u)))
            << d.t << ' ' << d.h << ' ' << u;
        ASSERT_TRUE(same(time_kernel(nullptr, u), mrs::time_kernel(nullptr, u)));
    }
}

// ---- MIS [CK20 eqs. 8-9]

TEST(Mis, WeightsSumToOne) {
    Rng rng{2};
    for (int i = 0; i < 100000; ++i) {
        float const pb = rng.log_in(-20.0f, 20.0f), pl = rng.log_in(-20.0f, 20.0f);
        int const np = 1 << (i % 7);
        float const sum = mis::light_weight(pb, pl, np) + mis::photon_weight(pb, pl, np);
        ASSERT_NEAR(static_cast<double>(sum), 1.0, 1e-6) << pb << ' ' << pl << ' ' << np;
    }
    // A delta light, and a light NEE never draws (volatile: no constant division by 0).
    volatile float zero = 0.0f;
    EXPECT_EQ(mis::light_weight(1.0f, kInf), 0.0f);
    EXPECT_EQ(mis::photon_weight(1.0f, kInf), 1.0f);
    EXPECT_EQ(mis::light_weight(1.0f, zero), 1.0f);
    EXPECT_EQ(mis::photon_weight(1.0f, zero), 0.0f);
}

TEST(Mis, MatchesMrs) {
    Rng rng{3};
    float const special[] = {0.0f, 1e-30f, 1.0f, 1e30f, kInf, kNaN};
    for (int i = 0; i < 100000; ++i) {
        auto const draw = [&] {
            return i % 4 ? rng.log_in(-30.0f, 30.0f) : special[rng.next() % 6];
        };
        float const pb = draw(), pl = draw();
        bool const delta = rng.next() & 1;
        ASSERT_TRUE(same(mis::light_weight(pb, pl), mrs::caustic_light_weight(pb, pl)));
        ASSERT_TRUE(same(mis::photon_weight(pb, pl), mrs::caustic_photon_weight(pb, pl)));
        ASSERT_TRUE(same(mis::pl(pb, pl, delta), mrs::caustic_pl(pb, pl, delta)));
    }
}

TEST(Mis, ChainMatchesMrs) {
    // MRS's chain also holds what the host keeps (medium, refracted, held); receivers
    // here are held, so its lit() is the core's.
    Rng rng{4};
    mis::Chain c;
    mrs::CausticChain m;
    int longest = 0;
    for (int i = 0; i < 100000; ++i) {
        float const pdf = rng.u();
        uint32_t const step = rng.next() % 8;
        if (step < 6) {
            c = mis::through(c);
            mrs::caustic_chain_step(m, false, true, false, pdf, true, rng.next() & 1);
        } else if (step == 6) {
            bool const nondelta = rng.next() & 1, delta = rng.next() & 1;
            c = mis::receiver(pdf, nondelta, delta);
            mrs::caustic_chain_step(m, nondelta, true, delta, pdf, false, false);
        } else {
            c = mis::scatter(pdf);
            mrs::caustic_chain_scatter(m, pdf);
        }
        ASSERT_TRUE(same(c.pb, m.pb));
        ASSERT_EQ(c.length, m.length);
        ASSERT_EQ(c.caster, m.caster);
        ASSERT_EQ(mis::lit(c, mrs::kMaxCausticBounces), mrs::caustic_chain_lit(m));
        longest = std::max(longest, c.length);
    }
    EXPECT_GT(longest, mrs::kMaxCausticBounces);
}

// ---- fixed point

TEST(FixedSum, ExactWhateverTheOrder) {
    // Each term rounded to the nearest 2^-32, ties to even, and summed in integers.
    Rng rng{5};
    std::vector<float> terms(4000);
    for (float& t : terms)
        t = rng.next() % 16 ? rng.log_in(-40.0f, 21.0f) : -rng.u();
    uint64_t expect = 0;
    FixedSum<2> a;
    for (float const t : terms) {
        a.add(1, t);
        if (t > 0.0f)
            expect += static_cast<uint64_t>(std::nearbyint(std::ldexp(std::min(ld(t), 1e6L), 32)));
    }
    EXPECT_EQ(a.fx[0], 0u);
    EXPECT_EQ(a.fx[1], expect);
    std::reverse(terms.begin(), terms.end());
    std::rotate(terms.begin(), terms.begin() + 1234, terms.end());
    for (int const mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) { // beam.h
        FixedSum<2> b;
        std::fesetround(mode);
        for (float const t : terms)
            b.add(1, t);
        std::fesetround(FE_TONEAREST);
        EXPECT_EQ(b.fx[1], expect) << mode;
    }
}

TEST(FixedSum, ClampsATermAtAMillion) {
    // +Inf saturates, as in mr-sanders; PLAN.md 7 has non-finite values become 0 (open).
    uint64_t const max = 1000000ull << 32;
    for (float const v : {1e6f, 1e7f, std::numeric_limits<float>::max(), kInf}) {
        FixedSum<1> s;
        s.add(0, v);
        EXPECT_EQ(s.fx[0], max) << v;
    }
    for (float const v : {0.0f, -0.0f, -1.0f, -kInf, kNaN, 1e-10f}) {
        FixedSum<1> s;
        s.add(0, v);
        EXPECT_EQ(s.fx[0], 0u) << v;
    }
    // 4294 clamped terms still fit 64 bits: a sum wraps only past that many fireflies.
    EXPECT_EQ(std::numeric_limits<uint64_t>::max() / max, 4294u);
    FixedSum<1> s;
    for (int i = 0; i < 4294; ++i)
        s.add(0, kInf);
    EXPECT_EQ(s.fx[0], 4294 * max);
    EXPECT_EQ(s.value(0), 4294e6f);
}

// Terms k / 2^34, k = 1..2^16, sum to exactly 2^13 (2^16 + 1) units of 2^-32: their roundings
// cancel over every 8 k, where truncation loses 1.5 units every 4, 3 2^13 in all.
TEST(FixedSum, SmallTermsSumWithoutBias) {
    constexpr uint64_t n = 1u << 16;
    FixedSum<1> s;
    for (uint64_t k = 1; k <= n; ++k)
        s.add(0, std::ldexp(static_cast<float>(k), -34));
    EXPECT_EQ(s.fx[0], n * (n + 1) / 8);
}

// mr-sanders' BeamSum truncates each term where FixedSum rounds it: MRS's or one unit more.
TEST(FixedSum, RoundsWhereMrsBeamSumTruncates) {
    Rng rng{6};
    for (int i = 0; i < 1000; ++i) {
        mrs::Color3f const flux{rng.log_in(-20.0f, 10.0f), rng.u() - 0.1f,
                                rng.log_in(-20.0f, 20.0f)};
        float const w = rng.log_in(-10.0f, 10.0f);
        FixedSum<3> s;
        s.add(0, flux.r * w);
        s.add(1, flux.g * w);
        s.add(2, flux.b * w);
        mrs::BeamSum m;
        m.add(flux, w);
        for (int c = 0; c < 3; ++c)
            ASSERT_LE(s.fx[c] - m.fx[c], 1u) << i; // unsigned: below MRS's fails too
    }
}

TEST(Credit, QuantizeMatchesMrsAndSaturates) {
    Rng rng{7};
    float const special[] = {0.0f, -0.0f, -1.0f, 1e6f, 1e7f, kInf, -kInf, kNaN, 1e-8f};
    for (int i = 0; i < 100000; ++i) {
        float const w = i % 8 ? rng.log_in(-30.0f, 25.0f) : special[rng.next() % 9];
        uint64_t const q = guide::quantize(w);
        ASSERT_EQ(q, mrs::quantize_visibility(w)) << w;
        uint64_t const expect =
            w > 0.0f ? static_cast<uint64_t>(std::ldexp(std::min(ld(w), 1e6L), 24)) : 0;
        ASSERT_EQ(q, expect) << w;
    }
    // A credit saturates at 1e6, +Inf too as in mr-sanders, so a cell stops at 2^64 - 1 only
    // after about 10^6 such credits in one pass (PLAN.md 6).
    uint64_t const max = guide::quantize(kInf);
    EXPECT_EQ(max, 1000000ull << 24);
    EXPECT_EQ(std::numeric_limits<uint64_t>::max() / max, 1099511u);
}

TEST(Credit, SumsDoNotDependOnOrderOrThreads) {
    constexpr uint32_t n = 64;
    struct Credit {
        guide::Channel c;
        uint32_t id;
        float w;
    };
    Rng rng{8};
    std::vector<Credit> credits(20000);
    for (Credit& c : credits)
        c = {rng.next() & 1 ? guide::Channel::Beam : guide::Channel::Surface, rng.next() % (n + 8),
             rng.next() % 8 ? rng.log_in(-30.0f, 25.0f) : -1.0f};
    std::vector<uint64_t> s1(n), b1(n), s2(n), b2(n), s3(n), b3(n);
    for (Credit const& c : credits) { // the expected sums
        if (c.id < n)
            (c.c == guide::Channel::Surface ? s1 : b1)[c.id] += guide::quantize(c.w);
    }
    guide::FeedbackView const f2{s2.data(), b2.data(), n}, f3{s3.data(), b3.data(), n};
    for (auto it = credits.rbegin(); it != credits.rend(); ++it)
        guide::credit(f2, it->c, it->id, it->w);
    auto const on_4_threads = [&](guide::FeedbackView const& f) {
        std::vector<std::thread> threads;
        for (size_t t = 0; t < 4; ++t)
            threads.emplace_back([&, t] {
                for (size_t i = t; i < credits.size(); i += 4)
                    guide::credit(f, credits[i].c, credits[i].id, credits[i].w);
            });
        for (std::thread& t : threads)
            t.join();
    };
    on_4_threads(f3);
    EXPECT_EQ(s1, s2);
    EXPECT_EQ(b1, b2);
    EXPECT_EQ(s1, s3);
    EXPECT_EQ(b1, b3);

    // Started near 2^64 - 1, a cell ends at min(start + sum, 2^64 - 1) while the threads' adds
    // cross it: a third of the cells end below it, a third at it, a third past it.
    uint64_t constexpr top = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> s4(n), b4(n);
    for (uint32_t i = 0; i < n; ++i) {
        s4[i] = top - (i % 3 == 0 ? s1[i] + 1 : i % 3 == 1 ? s1[i] : s1[i] / 2);
        b4[i] = top - (i % 3 == 0 ? b1[i] + 1 : i % 3 == 1 ? b1[i] : b1[i] / 2);
    }
    std::vector<uint64_t> const s0 = s4, b0 = b4;
    on_4_threads({s4.data(), b4.data(), n});
    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_EQ(s4[i], s0[i] > top - s1[i] ? top : s0[i] + s1[i]) << i;
        EXPECT_EQ(b4[i], b0[i] > top - b1[i] ? top : b0[i] + b1[i]) << i;
    }
}

// ---- radius

TEST(Radius, GlobalMatchesKz11AndPpb11) {
    // KZ11 eq. 16, r_i^2 = r_1^2 (prod_{k<i} (k + alpha) / k) / i for pass i - 1, the same
    // product giving r_i^3 in a volume (eq. 20) and a beam's r_i [PPB11 eq. 17].
    float const r1 = 0.37f;
    for (float const alpha : {0.1f, 0.5f, 2.0f / 3.0f, 0.9f})
        for (int const dims : {1, 2, 3}) {
            long double prod = 1;
            uint32_t k = 1;
            for (uint32_t const pass : {0u, 1u, 2u, 3u, 10u, 100u, 1000u, 100000u}) {
                for (; k <= pass; ++k)
                    prod *= (k + ld(alpha)) / k;
                long double const expect = ld(r1) * std::pow(prod / (pass + 1), 1.0L / dims);
                float const r = radius::global(r1, alpha, pass, dims);
                EXPECT_NEAR(static_cast<double>(ld(r) / expect), 1.0, 2.5e-7)
                    << alpha << ' ' << dims << ' ' << pass;
            }
        }
    for (uint32_t const pass : {0u, 1u, 7u, 1000u}) // alpha = 1: a fixed radius
        EXPECT_EQ(radius::global(r1, 1.0f, pass), r1);
}

TEST(Radius, GlobalEndsAtTheLastPass) {
    // pass P = UINT32_MAX (about 5 s): KZ11's product Gamma(P + 1 + alpha) / (Gamma(1 +
    // alpha) Gamma(P + 2)) is (P + 1)^(alpha - 1) / Gamma(1 + alpha) to O(1/P) (DLMF 5.11.12).
    float const alpha = 2.0f / 3.0f;
    double const a = static_cast<double>(alpha);
    double const expect = std::sqrt(std::pow(4294967296.0, a - 1.0) / std::tgamma(1.0 + a));
    EXPECT_NEAR(static_cast<double>(radius::global(1.0f, alpha, UINT32_MAX)) / expect, 1.0, 2.5e-7);
}

TEST(Radius, SppmUpdateMatchesPbrtV3) {
    Rng rng{9};
    auto const spectrum = [&](float hi) {
        return pbrt3::Spectrum{{rng.in(0.0f, hi), rng.in(0.0f, hi), rng.in(0.0f, hi)}};
    };
    for (int px = 0; px < 1000; ++px) {
        pbrt3::SPPMPixel p;
        p.radius = px % 2 ? 1.0f : rng.log_in(-10.0f, 4.0f); // pbrt-v3's default, or a scene's
        radius::PixelState<pbrt3::Spectrum> s{p.radius, 0.0f, {}};
        for (int it = 0; it < 64; ++it) {
            p.vp.beta = spectrum(1.0f);
            p.M = rng.next() % 4 ? static_cast<int>(rng.next() % 200) : 0;
            pbrt3::Spectrum Phi = spectrum(10.0f); // the sum of f x flux
            std::copy(Phi.c, Phi.c + 3, p.Phi);
            radius::sppm_update(s, static_cast<uint32_t>(p.M), p.vp.beta * Phi, 2.0f / 3.0f);
            pbrt3::update(p);
            ASSERT_TRUE(same(s.r, p.radius) && same(s.n, p.N) && same(s.tau, p.tau))
                << px << ' ' << it;
        }
    }
}

namespace {

// pbrt3::update's expressions with Float a parameter, as PBRT_FLOAT_AS_DOUBLE makes it, any
// gamma, and the sum already holding beta, as pbrt-v4's (integrators.cpp 3197-3213 at
// 20e41fd, the same expressions in the same order).
template <class Float, class Spectrum>
void pbrt_update(Float& radius, Float& N, Spectrum& tau, int M, Spectrum const& Phi, Float gamma) {
    if (M > 0) {
        Float Nnew = N + gamma * static_cast<Float>(M);
        Float Rnew = radius * std::sqrt(Nnew / (N + static_cast<Float>(M)));
        tau = (tau + Phi) * (Rnew * Rnew) / (radius * radius);
        N = Nnew;
        radius = Rnew;
    }
}

template <class T> bool same_bits(T const& a, T const& b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <class F> void expect_sppm_update_is_pbrts(uint64_t seed) {
    Rng rng{seed};
    using S = Vec3<F>;
    auto const spectrum = [&](float hi) {
        return S{F(rng.in(0.0f, hi)), F(rng.in(0.0f, hi)), F(rng.in(0.0f, hi))};
    };
    for (int px = 0; px < 1000; ++px) {
        F const alpha = px % 3 ? F(rng.in(0.05f, 1.0f)) : F(2) / F(3);
        F r = px % 2 ? F(1) : F(rng.log_in(-10.0f, 4.0f)), n = 0;
        S tau{};
        radius::PixelState<S, F> s{r, n, tau};
        F fr = r, fn = n;
        S ftau = tau;
        for (int it = 0; it < 64; ++it) {
            int const m = rng.next() % 4 ? static_cast<int>(rng.next() % 200) : 0;
            S const phi = spectrum(10.0f);
            radius::sppm_update(s, static_cast<uint32_t>(m), phi, alpha);
            radius::sppm_update(fr, fn, ftau, static_cast<uint32_t>(m), phi, alpha);
            pbrt_update(r, n, tau, m, phi, alpha);
            ASSERT_TRUE(same_bits(s.r, r) && same_bits(s.n, n) && same_bits(s.tau, tau))
                << px << ' ' << it;
            ASSERT_TRUE(same_bits(fr, r) && same_bits(fn, n) && same_bits(ftau, tau))
                << px << ' ' << it;
        }
    }
}

} // namespace

// Both overloads, the host's fields' and PixelState's, are pbrt's bits for F = float and
// double.
TEST(Radius, SppmUpdateIsPbrtsForFloatAndDouble) {
    expect_sppm_update_is_pbrts<float>(11);
    expect_sppm_update_is_pbrts<double>(12);
}

TEST(PhotonMapView, HostBitsAreTheNodes) {
    PhotonNode nodes[3];
    for (uint16_t i = 0; i < 3; ++i)
        nodes[i].host_bits = static_cast<uint16_t>(0x8001u * i + 7u);
    PhotonMapView<int> const v{nodes, nullptr, nullptr, 3};
    for (uint32_t i = 0; i < 3; ++i)
        EXPECT_EQ(v.host_bits(i), nodes[i].host_bits);
}

// A slot takes the deposit as a CPU pass's node, its reserved fields zeroed, and a timed
// slot its time or, without one, the whole shutter; nothing else is written.
TEST(DepositSlots, StoreFillsOneSlot) {
    PhotonNode nodes[2];
    for (PhotonNode& n : nodes) { // as an earlier wave left them
        n.csk_reach = 1.0f;
        n.csk_axis = 2;
        n.host_bits = 3;
    }
    RgbPhoton records[2];
    PhotonTime times[2] = {{0.5f, 0.5f}, {0.5f, 0.5f}};
    uint8_t stored[2] = {};
    gpu::DepositSlots<RgbPhoton> const slots{nodes, records, times, stored, 2};
    RgbPhoton const r{{0.0f, 0.0f, 1.0f}, {1.0f, 2.0f, 3.0f}, 7u, 0.5f};
    PhotonTime const t{0.25f, 0.5f};
    slots.store(1, {{1.0f, 2.0f, 3.0f}, 0.5f, 0xBEEF}, r, &t);
    EXPECT_EQ(nodes[1].pos, (Vec3f{1.0f, 2.0f, 3.0f}));
    EXPECT_EQ(nodes[1].radius, 0.5f);
    EXPECT_EQ(nodes[1].host_bits, 0xBEEF);
    EXPECT_EQ(nodes[1].csk_reach, 0.0f);
    EXPECT_EQ(nodes[1].csk_axis, 0);
    EXPECT_EQ(std::memcmp(&records[1], &r, sizeof r), 0);
    EXPECT_EQ(times[1].t, 0.25f);
    EXPECT_EQ(times[1].h, 0.5f);
    EXPECT_EQ(stored[1], 1);
    EXPECT_EQ(stored[0], 0);
    EXPECT_EQ(nodes[0].host_bits, 3);

    slots.store(0, {}, r);
    EXPECT_EQ(times[0].t, 0.0f);
    EXPECT_EQ(times[0].h, 1.0f);
    EXPECT_EQ(stored[0], 1);
}

// ---- photon walk

TEST(Walk, AdjointShadingFactorMatchesPbrtV3) {
    Rng rng{10};
    using pbrt3::TransportMode;
    for (int i = 0; i < 100000; ++i) {
        Vec3f const ng = rng.unit(), wo = rng.unit(), wi = rng.unit();
        Vec3f const ns = i % 2 ? rng.unit() : ng + 0.3f * rng.unit();
        pbrt3::SurfaceInteraction const isect{P(ng), {P(ns)}};
        float const expect =
            pbrt3::CorrectShadingNormal(isect, P(wo), P(wi), TransportMode::Importance);
        ASSERT_TRUE(same(adjoint_shading_factor(wo, wi, ng, ns), expect));
    }
    // Where wi is perpendicular to the shading normal.
    EXPECT_EQ(adjoint_shading_factor({0, 0, 1}, {1, 0, 0}, {0, 0.6f, 0.8f}, {0, 0, 1}), 0.0f);
}

TEST(Walk, RouletteAndRefractionMatchMrs) {
    Rng rng{11};
    for (int i = 0; i < 100000; ++i) {
        Vec3f const before = rng.box(0.0f, 2.0f), f = rng.box(0.0f, 1.5f);
        Vec3f const after = before * f;
        ASSERT_TRUE(same(roulette_survival(max_component(before), max_component(after)),
                         mrs::roulette_q(M(before), M(after))));
        // A photon multiplies a radiance-form BSDF by eta^2 (pbrt-v4 bxdfs.cpp divides it
        // by Sqr(etap) in Radiance mode).
        float const eta = rng.in(0.3f, 3.0f);
        ASSERT_TRUE(same(adjoint_refraction_scale(eta), eta * eta));
        ASSERT_TRUE(same(f * adjoint_refraction_scale(eta), mrs::adjoint_f_over_pdf(M(f), eta)));
    }
}

// ---- beams

namespace {
// Two lines' closest approach by the cross product, a form independent of beam::hit's.
struct Approach {
    long double s, tc, dist, sin_theta;
};
Approach closest(beam::Header const& seg, beam::Query const& q) {
    using V = std::array<long double, 3>;
    auto const v3 = [](Vec3f a) { return V{ld(a.x), ld(a.y), ld(a.z)}; };
    auto const sub = [](V a, V b) { return V{a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
    auto const dotl = [](V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto const crossl = [](V a, V b) {
        return V{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    V const e = sub(v3(seg.p1), v3(seg.p0));
    long double const len = std::sqrt(dotl(e, e));
    V const v{e[0] / len, e[1] / len, e[2] / len}, u = v3(q.dir), w = sub(v3(seg.p0), v3(q.origin));
    V const n = crossl(u, v);
    long double const nn = dotl(n, n);
    return {dotl(crossl(w, u), n) / nn, dotl(crossl(w, v), n) / nn,
            std::abs(dotl(w, n)) / std::sqrt(nn), std::sqrt(nn)};
}

} // namespace

TEST(Beam, HitMatchesTheClosestApproach) {
    Rng rng{12};
    int hits = 0;
    for (int i = 0; i < 100000; ++i) {
        beam::Header b;
        beam::Query q;
        beam_case(rng, i % 2, b, q);
        Approach const a = closest(b, q);
        long double const blen = std::sqrt(ld(length_squared(b.p1 - b.p0)));
        // The randomised width [CK20 6.2.1, App. A]; 0.05 w for an unknown pixel's.
        long double const w = ld(b.radius);
        long double const wp = std::min(q.w_pixel > 0.0f ? ld(q.w_pixel) : 0.05L * w, w);
        long double const wr = wp + (w - wp) * std::sqrt(ld(q.u_width));
        // Skip the ties float rounding may decide either way.
        long double const sin2 = a.sin_theta * a.sin_theta, eps = 1e-5L / sin2;
        long double const t0 = ld(q.t_near), t1 = ld(q.t_far);
        if (std::abs(sin2 - 1e-5L) < 1e-6L || std::abs(a.s) < eps || std::abs(a.s - blen) < eps ||
            std::abs(a.tc - t0) < eps || std::abs(a.tc - t1) < eps || std::abs(a.dist - wr) < eps)
            continue;
        bool const expect =
            sin2 >= 1e-5L && a.s >= 0 && a.s <= blen && a.tc >= t0 && a.tc <= t1 && a.dist < wr;
        beam::Hit h{};
        ASSERT_EQ(beam::hit(b, q, h), expect) << i;
        if (!expect)
            continue;
        ++hits;
        EXPECT_NEAR(static_cast<double>(h.s), static_cast<double>(a.s), static_cast<double>(eps));
        EXPECT_NEAR(static_cast<double>(h.tc), static_cast<double>(a.tc), static_cast<double>(eps));
        EXPECT_NEAR(static_cast<double>(h.d_cam), static_cast<double>(a.tc - t0),
                    static_cast<double>(eps));
        // sin^2 = 1 - (u.v)^2 is good to a few float ulps of 1, sin to that over 2 sin.
        EXPECT_NEAR(static_cast<double>(ld(h.sin_theta) * ld(h.sin_theta)),
                    static_cast<double>(sin2), 4e-7);
        // The box kernel integrates to 1 across the width [-wr, wr].
        EXPECT_NEAR(static_cast<double>(ld(h.k) * 2 * wr), 1.0, 1e-6);
        Vec3f const d = h.dir * static_cast<float>(blen) - (b.p1 - b.p0);
        EXPECT_LT(length(d), 1e-5f);
    }
    EXPECT_GT(hits, 5000);

    // Perpendicular at distance 0.3: s = 1, tc = 5, and the beam's own width at u = 1.
    beam::Header const b{{0, 0, 0}, {2, 0, 0}, 0.5f};
    beam::Query q;
    q.origin = {1, -5, 0.3f};
    q.dir = {0, 1, 0};
    q.t_near = 1;
    q.t_far = 10;
    q.u_width = 1;
    q.w_pixel = 0.1f;
    beam::Hit h;
    ASSERT_TRUE(beam::hit(b, q, h));
    EXPECT_EQ(h.s, 1.0f);
    EXPECT_EQ(h.tc, 5.0f);
    EXPECT_EQ(h.d_cam, 4.0f);
    EXPECT_EQ(h.sin_theta, 1.0f);
    EXPECT_EQ(h.k, 1.0f);
    q.origin.z = 0.5f;
    EXPECT_FALSE(beam::hit(b, q, h));
    q.dir = {1, 0, 0}; // parallel
    EXPECT_FALSE(beam::hit(b, q, h));
}

TEST(Beam, HgMediumAndCullMatchMrs) {
    Rng rng{13};
    for (int i = 0; i < 100000; ++i) {
        beam::Header b;
        beam::Query q;
        beam_case(rng, true, b, q);
        RgbBeam const rec{rng.box(0.0f, 2.0f), rng.box(0.0f, 3.0f)};
        HgMedium const med{rng.box(0.0f, 1.0f), rng.box(0.0f, 2.0f), rng.in(-1.0f, 1.0f),
                           rng.in(0.0f, 1.0f)};
        mrs::PhotonBeam mb{M(b.p0),  M(b.p1),        {rec.flux.x, rec.flux.y, rec.flux.z},
                           b.radius, M(rec.sigma_t), 1.0f};
        mrs::BeamQuery mq;
        mq.origin = M(q.origin);
        mq.dir = M(q.dir);
        mq.t_near = q.t_near;
        mq.t_far = q.t_far;
        mq.sigma_s = M(med.sigma_s);
        mq.sigma_t = M(med.sigma_t);
        mq.sigma_cull = med.sigma_cull;
        mq.g = med.g;
        mq.u_width = q.u_width;
        mq.w_pixel = q.w_pixel;
        mrs::BeamTerm const t = mrs::beam_estimate(mb, mq, nullptr);
        beam::Hit h{};
        bool const hit = beam::hit(b, q, h);
        ASSERT_EQ(hit, t.mis > 0.0f); // a hit's MIS weight is positive with light_pdf 1
        if (hit) {
            ASSERT_TRUE(same(med(rec, h, q), mrs::beam_seen(mb, t))) << i;
        }
        float const sigma = rng.log_in(-10.0f, 5.0f), u = rng.in(-0.1f, 1.1f);
        ASSERT_TRUE(
            same(q.t_near + beam::cull_distance(sigma, u), mrs::beam_cull_end(q.t_near, sigma, u)));
    }
}

// ---- records and lookups

namespace {

// csk_reach as a build sets it: each range's middle holds the range's widest radius, which
// bounds its subranges' [Jar08 Alg. 1], as the walk's cuts require.
float set_reach(std::vector<PhotonNode>& nodes, uint32_t lo, uint32_t hi) {
    if (lo >= hi)
        return 0.0f;
    uint32_t const mid = lo + (hi - lo) / 2;
    float r = nodes[mid].radius;
    if (hi - lo <= detail::kLeaf)
        for (uint32_t i = lo; i < hi; ++i)
            r = std::max(r, nodes[i].radius);
    else
        r = std::max({r, set_reach(nodes, lo, mid), set_reach(nodes, mid + 1, hi)});
    return nodes[mid].csk_reach = r;
}

} // namespace

TEST(Records, PickMatchesMrs) {
    // The same nodes, in an order no build made: both walks visit them alike.
    Rng rng{14};
    constexpr uint32_t n = 300;
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> recs(n);
    std::vector<PhotonTime> times(n);
    std::vector<mrs::SurfacePhoton> mp(n);
    std::vector<mrs::PhotonTime> mt(n);
    for (uint32_t i = 0; i < n; ++i) {
        nodes[i].pos = rng.box(0.0f, 1.0f);
        nodes[i].radius = rng.in(0.02f, 0.3f);
        nodes[i].csk_axis = static_cast<uint16_t>(rng.next() % 3);
        recs[i].dir = rng.unit();
        recs[i].flux = rng.next() % 8 ? rng.box(0.0f, 1.0f) : Vec3f{0.0f, 0.0f, rng.u()};
        times[i] = {rng.u(), i % 3 ? rng.in(0.01f, 0.5f) : 1.0f};
        mrs::SurfacePhoton& m = mp[i];
        m.pos = M(nodes[i].pos);
        m.dir_in = M(recs[i].dir);
        m.flux = {recs[i].flux.x, recs[i].flux.y, recs[i].flux.z};
        m.radius = nodes[i].radius;
        m.axis = static_cast<uint16_t>(nodes[i].csk_axis & 3u);
        mt[i] = {times[i].t, times[i].h};
    }
    set_reach(nodes, 0, n);
    for (uint32_t i = 0; i < n; ++i)
        mp[i].reach = nodes[i].csk_reach;
    mrs::Vec3f const y = mrs::render_space().y;
    Luminance const lum{{y.x, y.y, y.z}};
    int found = 0;
    for (int k = 0; k < 20000; ++k) {
        bool const timed = k % 4 < 2;
        PhotonMapView<RgbPhoton> const v{nodes.data(), recs.data(), timed ? times.data() : nullptr,
                                         n};
        mrs::PhotonMapView const mv{mp.data(), n, timed ? mt.data() : nullptr};
        Query q;
        q.x = rng.box(-0.1f, 1.1f);
        q.u = rng.u();
        q.r = k % 2 ? 0.0f : rng.in(0.01f, 0.2f);
        q.time = k % 3 ? rng.u() : -1.0f;
        Picked const p = pick(v, q, Kernel::Cone, FluxLuminance<RgbPhoton>{v, lum});
        mrs::PhotonQuery const e = mrs::photon_query(mv, M(q.x), q.u, q.r, q.time, -1);
        ASSERT_EQ(static_cast<bool>(p), e.found) << k;
        if (!p)
            continue;
        ++found;
        ASSERT_TRUE(same(recs[p.index].dir, e.dir_in));
        ASSERT_TRUE(same(recs[p.index].flux * p.scale, e.flux)) << k;
    }
    EXPECT_GT(found, 2500);
}

TEST(Records, GatherKnnMatchesBruteForce) {
    // Nodes sorted on x, every split on x, are a valid kd order. Copies give equal distances.
    Rng rng{20};
    for (int t = 0; t < 4000; ++t) {
        uint32_t const n = 1 + rng.next() % (t % 2 ? detail::kLeaf : 200u);
        std::vector<PhotonNode> nodes(n);
        for (uint32_t i = 0; i < n; ++i)
            nodes[i].pos =
                i && rng.next() % 4 == 0 ? nodes[rng.next() % i].pos : rng.box(0.0f, 1.0f);
        std::sort(nodes.begin(), nodes.end(),
                  [](PhotonNode const& a, PhotonNode const& b) { return a.pos.x < b.pos.x; });
        PhotonMapView<RgbPhoton> const v{nodes.data(), nullptr, nullptr, n};
        Query q;
        q.x = rng.next() % 4 ? rng.box(-0.1f, 1.1f) : nodes[rng.next() % n].pos;
        uint32_t const ks[] = {0, 1, 4, n, n + 3};
        uint32_t const k = ks[t % 5];
        float const r_max = t % 3 ? rng.in(0.05f, 1.0f) : kInf;
        uint32_t const rejected = rng.next() % (2 * n); // >= n: none
        auto const accept = [&](uint32_t i) { return i != rejected; };

        std::vector<float> expect;
        for (uint32_t i = 0; i < n; ++i) {
            float const d2 = length_squared(nodes[i].pos - q.x);
            if (d2 < r_max * r_max && accept(i))
                expect.push_back(d2);
        }
        std::sort(expect.begin(), expect.end());
        bool const full = k > 0 && expect.size() >= k;
        expect.resize(std::min<size_t>(expect.size(), k));

        std::vector<HeapEntry> heap(k); // k = 0: no storage at all
        std::vector<float> got;
        std::vector<bool> seen(n);
        float const r2 = gather_knn(
            v, q, k, r_max, heap.data(),
            [&](uint32_t i, float d2) {
                ASSERT_TRUE(i < n && !seen[i] && accept(i)) << t;
                ASSERT_EQ(d2, length_squared(nodes[i].pos - q.x));
                seen[i] = true;
                got.push_back(d2);
            },
            accept);
        std::sort(got.begin(), got.end());
        ASSERT_EQ(got, expect) << t;
        ASSERT_EQ(r2, full ? expect.back() : r_max * r_max) << t;
    }
}

TEST(Records, HgPhaseMatchesMrs) {
    Rng rng{15};
    float const special[] = {0.0f, 1e-4f, -1e-4f, 1e-3f, 0.999f, 1.0f, -1.0f, 2.0f};
    for (int i = 0; i < 100000; ++i) {
        float const g = i % 4 ? rng.in(-1.0f, 1.0f) : special[rng.next() % 8];
        Vec3f const wi = rng.unit(), wo = i % 16 ? rng.unit() : -wi;
        ASSERT_TRUE(same(hg_phase(g, wi, wo), mrs::HGPhase(g).eval(M(wi), M(wo)))) << g;
    }
}

// A volume point's term [Jar08 eq. 21]: flux x sigma_s x the transmittance from q.t0 x HG
// at its forward peak, (1 + g) / (4 pi (1 - g)^2), for a photon travelling on to the camera;
// sigma_cull is the beams'.
TEST(Records, HgMediumVolumePoint) {
    HgMedium const med{{0.5f, 0.25f, 0.125f}, {1.0f, 2.0f, 4.0f}, 0.6f, 9.0f};
    RayQuery q;
    q.d = {0.0f, 0.6f, 0.8f};
    q.t0 = 0.25f;
    RgbPhoton p;
    p.dir = q.d;
    p.flux = {1.0f, 2.0f, 3.0f};
    Vec3f const c = med(p, 1.25f, q);
    double const peak = 1.6 / (4.0 * pi<double> * 0.4 * 0.4);
    EXPECT_NEAR(static_cast<double>(c.x), 1.0 * 0.5 * std::exp(-1.0) * peak,
                1e-6 * static_cast<double>(c.x));
    EXPECT_NEAR(static_cast<double>(c.y), 2.0 * 0.25 * std::exp(-2.0) * peak,
                1e-6 * static_cast<double>(c.y));
    EXPECT_NEAR(static_cast<double>(c.z), 3.0 * 0.125 * std::exp(-4.0) * peak,
                1e-6 * static_cast<double>(c.z));
}

// The slab test keeps a -0's sign [Williams et al. 2005], drops the NaN of an origin on the
// plane of a slab its ray parallels [Ize 2013 Listing 1], and, padded [Ize 2013 4.2], meets
// rays that cross a box near an edge for a few ulps, as exact arithmetic (double) says.
TEST(Slab, ZerosNansAndGrazes) {
    Vec3f const lo{0.0f, 0.0f, 0.0f}, hi{1.0f, 1.0f, 1.0f};
    auto const meets = [&](Vec3f o, Vec3f d, float t1) {
        return detail::slab(o, {1.0f / d.x, 1.0f / d.y, 1.0f / d.z}, lo, hi, 0.0f, t1);
    };
    for (float const z : {0.0f, -0.0f}) {
        EXPECT_TRUE(meets({0.5f, -1.0f, 0.5f}, {z, 1.0f, z}, kInf)) << z;
        EXPECT_TRUE(meets({0.0f, -1.0f, 1.0f}, {z, 1.0f, z}, kInf)) << z;
        EXPECT_FALSE(meets({0.5f, -1.0f, 1.5f}, {z, 1.0f, z}, kInf)) << z;
        EXPECT_FALSE(meets({0.5f, -1.0f, 0.5f}, {z, 1.0f, z}, 0.5f)) << z;
        EXPECT_TRUE(meets({1.0f, 0.5f, 0.5f}, {1.0f, z, z}, kInf)) << z; // t0 = t1 = 0: Ize's <=
    }
    // Through a point within 2^-22 of the edge x = 1, y = 0: in through y = 0, out through
    // x = 1 at once.
    Rng rng{29};
    for (int i = 0; i < 20000; ++i) {
        Vec3f const p{1.0f - 0x1p-22f * rng.u(), 0x1p-22f * rng.u(), 0.5f};
        Vec3f const v{1.0f, rng.in(0.2f, 1.2f), rng.in(-0.5f, 0.5f)};
        Vec3f const d = v / length(v);
        Vec3f const o = p - d * rng.in(1.0f, 2.0f);
        double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
        auto const clip = [&](float oa, float da) {
            double const ta = -static_cast<double>(oa) / static_cast<double>(da),
                         tb = (1.0 - static_cast<double>(oa)) / static_cast<double>(da);
            t0 = std::max(t0, std::min(ta, tb));
            t1 = std::min(t1, std::max(ta, tb));
        };
        clip(o.x, d.x);
        clip(o.y, d.y);
        clip(o.z, d.z);
        if (t1 - t0 > 1e-12) {
            ASSERT_TRUE(meets(o, d, kInf)) << i;
        }
    }
}

namespace {

// gather_ray's hits on a map of one photon.
int hits_on(PhotonNode const& p, RayQuery const& q) {
    PhotonMapView<int> v;
    v.nodes = &p;
    v.n = 1;
    v.lo = v.hi = p.pos;
    int hits = 0;
    gather_ray(v, q, Kernel::Uniform, [&](uint32_t, float, float) { ++hits; });
    return hits;
}

} // namespace

// A deposit at 8192, where floats are 2^-10 apart, with a radius of 4.45 spacings: its box
// grown by that rounds to 4. A ray 4 spacings off at t = 0, drifting out 0.3 a unit, passes it
// at 4.3, outside the rounded box, so walk_ray steps the box out.
TEST(RayGather, KeepsWhatTheGrownBoxRoundsOff) {
    float const ulp = 0x1p-10f;
    PhotonNode p;
    p.pos = {8192.5f, 8192.25f, 8192.75f};
    p.radius = p.csk_reach = 4.45f * ulp;
    RayQuery q;
    float const dx = 0.3f * ulp;
    q.d = {dx, std::sqrt(1.0f - dx * dx), 0.0f};
    q.o = {p.pos.x + 4.0f * ulp, p.pos.y - 1.0f, p.pos.z};
    EXPECT_EQ(hits_on(p, q), 1);
}

// A photon at t = 1 is [1, 2)'s, not [0, 1)'s, so segments tiling a ray count it once
// [Jar08 eq. 18].
TEST(RayGather, TilingSegmentsCountAPhotonOnce) {
    PhotonNode p;
    p.pos = {0.5f, 0.5f, 1.0f};
    p.radius = p.csk_reach = 0.1f;
    RayQuery q;
    q.o = {0.5f, 0.5f, 0.0f};
    q.d = {0.0f, 0.0f, 1.0f};
    q.t1 = 1.0f;
    EXPECT_EQ(hits_on(p, q), 0);
    q.t0 = 1.0f;
    q.t1 = 2.0f;
    EXPECT_EQ(hits_on(p, q), 1);
}

// ---- guide

TEST(Guide, PowerMatchesPbrtV4SampleDiscrete) {
    Rng rng{16};
    EXPECT_FALSE(guide::sample(guide::GuideView{}, 0, {0.5f, 0.5f}, {0.5f, 0.5f}));
    for (uint32_t set = 0; set < 200; ++set) {
        uint32_t const n = 1 + set % 9;
        std::vector<float> power(n), cdf(n + 1);
        std::vector<uint32_t> ids(n);
        std::vector<uint8_t> infinite(n);
        for (uint32_t j = 0; j < n; ++j) {
            power[j] = rng.next() % 4 ? rng.in(0.1f, 10.0f) : 0.0f;
            ids[j] = 100 + j;
            infinite[j] = static_cast<uint8_t>(j & 1);
        }
        if (std::all_of(power.begin(), power.end(), [](float p) { return p == 0.0f; }))
            power[n - 1] = 1.0f;
        guide::GuideView g;
        g.kind = guide::Kind::Power;
        detail::build_cdf_1d(power.data(), static_cast<int>(n), cdf.data(), g.power_int);
        g.power = power.data();
        g.power_cdf = cdf.data();
        g.lights = ids.data();
        g.infinite = infinite.data();
        g.n_lights = n;
        for (int k = 0; k < 1000; ++k) {
            float const u = k == 0 ? 0.0f : k == 1 ? detail::one_minus_epsilon : rng.u();
            guide::Sample const s = guide::sample(g, 0, {u, 0.25f}, {0.5f, 0.75f});
            ASSERT_TRUE(s);
            uint32_t const j = s.light - 100;
            ASSERT_LT(j, n);
            ASSERT_GT(power[j], 0.0f); // never a light with no power
            EXPECT_EQ(s.infinite, infinite[j] != 0);
            EXPECT_EQ(s.id, kNone);
            EXPECT_EQ(s.u_point.y, 0.25f);
            EXPECT_TRUE(same(s.u_dir, {0.5f, 0.75f}));
            // The same light, pmf and remapped u, but for the rounding of the two sums: the
            // core's cdf is normalised, pbrt's sum is not.
            float pmf, remapped;
            int const off =
                pbrt4::SampleDiscrete(power.data(), static_cast<int>(n), u, &pmf, &remapped);
            if (std::any_of(cdf.begin(), cdf.end(),
                            [&](float c) { return std::abs(c - u) < 1e-5f; }))
                continue;
            ASSERT_EQ(static_cast<int>(j), off) << u;
            EXPECT_NEAR(static_cast<double>(s.density / pmf), 1.0, 1e-5);
            EXPECT_NEAR(static_cast<double>(s.u_point.x), static_cast<double>(remapped), 1e-3);
            EXPECT_LT(s.u_point.x, 1.0f);
        }
    }
}

TEST(Guide, PairsMatchMrs) {
    Rng rng{17};
    constexpr uint32_t n_pairs = 5, res = 16, cells = res * res;
    std::vector<guide::Pair> pairs(n_pairs);
    std::vector<mrs::CausticPair> mp(n_pairs);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        // Pair 1's sphere holds some light points, where a photon's cone is the sphere.
        float const radius = p == 1 ? 2.5f : rng.in(0.1f, 1.0f);
        pairs[p] = {7 + p, 30 + p, rng.box(-2.0f, 2.0f), radius, 0.2f, p % 3 == 2};
        mp[p] = {pairs[p].light, pairs[p].target, M(pairs[p].center), radius, 0.2f, p % 3 == 2};
    }
    std::vector<float> func(n_pairs * cells);
    for (float& f : func)
        f = rng.next() % 5 ? rng.log_in(-8.0f, 4.0f) : 0.0f;
    std::fill(func.begin() + 3 * res, func.begin() + 4 * res, 0.0f); // a row of nothing
    mrs::Distribution2D const md(func, res, n_pairs * res);

    // The table as the runtime builds it, with the core's build_cdf_1d.
    uint32_t const nv = n_pairs * res;
    std::vector<float> cdf(nv * (res + 1)), row_int(nv), marg(nv + 1);
    float marg_int;
    for (uint32_t v = 0; v < nv; ++v)
        detail::build_cdf_1d(&func[v * res], res, &cdf[v * (res + 1)], row_int[v]);
    detail::build_cdf_1d(row_int.data(), static_cast<int>(nv), marg.data(), marg_int);
    ASSERT_EQ(std::memcmp(cdf.data(), md.cdf.data(), cdf.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(marg.data(), md.marg_cdf.data(), marg.size() * sizeof(float)), 0);
    ASSERT_TRUE(same(marg_int, md.marg_int));

    guide::GuideView g;
    g.kind = guide::Kind::Pairs;
    g.pairs = pairs.data();
    g.n_pairs = n_pairs;
    g.cells = cells;
    g.table = {func.data(), cdf.data(), row_int.data(),      marg.data(),
               marg_int,    res,        static_cast<int>(nv)};
    mrs::CausticGuidingView const mg{mp.data(), n_pairs, md.view()};
    mrs::SceneSphere const sphere{{0.5f, -0.25f, 1.0f}, 9.0f};
    for (uint32_t i = 0; i < 100000; ++i) {
        Vec2f const ut{rng.u(), rng.u()}, up{rng.u(), rng.u()};
        Vec3f const point = rng.box(-3.0f, 3.0f), dir = rng.unit();
        guide::Sample const s = guide::sample(g, i, up, ut);
        auto const e = mrs::sample_guided_emission(mg, sphere, M(ut), M(dir), M(point));
        ASSERT_TRUE(s && e);
        ASSERT_EQ(s.light, e->light_id);
        ASSERT_EQ(s.id, e->pair_index * cells + e->cell);
        ASSERT_EQ(s.target, e->target_object);
        ASSERT_EQ(s.infinite, mp[e->pair_index].infinite_light);
        ASSERT_TRUE(same(s.u_point, M(up)));
        Vec3f const center{sphere.center.x, sphere.center.y, sphere.center.z};
        guide::Aim const a = s.infinite ? guide::aim_infinite(g, s, dir, center, sphere.radius)
                                        : guide::aim(g, s, point);
        ASSERT_TRUE(same(a.origin, e->origin) && same(a.dir, e->dir)) << i;
        ASSERT_TRUE(same(a.power_scale, e->power_scale)) << i;
        ASSERT_TRUE(same(a.cone_radius, e->cone_radius) && same(a.cone_spread, e->cone_spread));
    }
}

// A table's sample may round up to 1 in a heavy last cell; the guide's u_dir stays below it.
TEST(Guide, UDirStaysBelowOne) {
    int const res = 16;
    std::vector<float> func(res * res, 0.0f), cdf(res * (res + 1)), row_int(res), marg(res + 1);
    func.back() = 1.0f;
    for (size_t v = 0; v < res; ++v)
        detail::build_cdf_1d(&func[v * res], res, &cdf[v * (res + 1)], row_int[v]);
    float marg_int;
    detail::build_cdf_1d(row_int.data(), res, marg.data(), marg_int);
    guide::Pair p{};
    p.light = 1;
    p.target = kNone;
    p.radius = 1.0f;
    guide::GuideView g;
    g.kind = guide::Kind::Pairs;
    g.pairs = &p;
    g.n_pairs = 1;
    g.cells = res * res;
    g.table = {func.data(), cdf.data(), row_int.data(), marg.data(), marg_int, res, res};
    Vec2f const top{detail::one_minus_epsilon, detail::one_minus_epsilon};
    float pdf;
    int cell;
    Vec2f const raw = g.table.sample(top, pdf, cell);
    ASSERT_EQ(raw.x, 1.0f); // rounded up
    ASSERT_EQ(raw.y, 1.0f);
    guide::Sample const s = guide::sample(g, 0, {0.5f, 0.5f}, top);
    EXPECT_EQ(s.u_dir.x, detail::one_minus_epsilon);
    EXPECT_EQ(s.u_dir.y, detail::one_minus_epsilon);
}

TEST(Guide, Ck20PriorMatchesMrs) {
    Rng rng{18};
    for (int i = 0; i < 100000; ++i) {
        Vec3f const center = rng.box(-3.0f, 3.0f), eye = rng.box(-3.0f, 3.0f);
        float const radius = rng.in(0.05f, 2.0f), power = rng.log_in(-5.0f, 10.0f);
        float const p_avg = rng.log_in(-12.0f, 12.0f);
        if (radius * radius < 0.00068523f * length_squared(center - eye))
            continue; // below sin^2(1.5 deg), mr-sanders' 1 - cos cancels
        float const omega = guide::sphere_solid_angle(eye, center, radius);
        ASSERT_TRUE(same(guide::ck20_prior(omega, p_avg, power / p_avg),
                         mrs::pair_importance(M(center), radius, M(eye), power, p_avg)));
    }
    // From inside the sphere or on it, a hemisphere: CK20 4.2's clamp to the camera plane.
    for (float const z : {0.0f, 0.5f, 1.0f})
        EXPECT_EQ(guide::sphere_solid_angle({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, z}, 1.0f),
                  two_pi<float>);
}

// Far away, 2 pi sin^2 / (1 + cos) in double, the exact form, to the series' 1.7e-4 and float's
// rounding, where float's 1 - cos would lose all of it past about 5800 radii.
TEST(Guide, AFarSpheresSolidAngleKeepsItsPrecision) {
    for (float const d : {40.0f, 1000.0f, 4000.0f, 1e4f, 1e6f}) {
        double const sin2 = 1.0 / (static_cast<double>(d) * static_cast<double>(d));
        double const exact = 2.0 * 3.141592653589793 * sin2 / (1.0 + std::sqrt(1.0 - sin2));
        EXPECT_NEAR(guide::sphere_solid_angle({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, d}, 1.0f), exact,
                    2e-4 * exact)
            << d;
    }
}

// ---- math substrate

// Jarzynski & Olano 2020's listing (supplement p. 49), evaluated outside the library.
TEST(KList, PcgIsJarzynskiAndOlanos) {
    EXPECT_EQ(detail::pcg(0u), 129708002u);
    EXPECT_EQ(detail::pcg(1u), 2831084092u);
}

// operator[] past x is a constant expression, which (&x)[i] is not.
constexpr Vec3f kXyz{1.0f, 2.0f, 3.0f};
static_assert(kXyz[2] == 3.0f && Vec3f{1.0f, 2.0f, 3.0f}[2] == 3.0f &&
              Vec2f{1.0f, 2.0f}[1] == 2.0f);

TEST(Math, FrameAndDisksMatchMrs) {
    Rng rng{19};
    Vec3f const axes[] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {0, -1, 0}};
    Vec2f const corners[] = {
        {0.5f, 0.5f}, {0.0f, 0.0f}, {0.5f, 0.0f}, {0.0f, detail::one_minus_epsilon}};
    for (int i = 0; i < 100000; ++i) {
        Vec3f const n = i < 4 ? axes[i] : rng.unit(), v = rng.box(-2.0f, 2.0f);
        Frame const f(n);
        mrs::Frame const m(M(n));
        ASSERT_TRUE(same(f.t, m.t) && same(f.b, m.b) && same(f.n, m.n));
        ASSERT_TRUE(same(f.to_local(v), m.to_local(M(v))) && same(f.to_world(v), m.to_world(M(v))));
        Vec2f const u = i < 4 ? corners[i] : Vec2f{rng.u(), rng.u()};
        ASSERT_TRUE(same(detail::concentric_disk_sample(u), mrs::concentric_disk_sample(M(u))));
        ASSERT_TRUE(same(detail::uniform_disk_sample(u), mrs::uniform_disk_sample(M(u))));
    }
}

// Up to kCdfBlock values, the most build_cdf_1d sums serially.
TEST(Math, Cdf1dMatchesMrs) {
    Rng rng{20};
    for (int set = 0; set < 2000; ++set) {
        int const n = set % 100 == 99 ? detail::kCdfBlock : 1 + set % 40;
        auto const size = static_cast<size_t>(n);
        std::vector<float> f(size), c1(size + 1), c2(size + 1);
        for (float& x : f)
            x = set % 10 == 0 ? 0.0f : rng.next() % 4 ? rng.log_in(-10.0f, 10.0f) : 0.0f;
        float i1, i2;
        detail::build_cdf_1d(f.data(), n, c1.data(), i1);
        mrs::build_cdf_1d(f.data(), n, c2.data(), i2);
        ASSERT_TRUE(same(i1, i2));
        ASSERT_EQ(std::memcmp(c1.data(), c2.data(), c1.size() * sizeof(float)), 0);
        for (int k = 0; k < 50; ++k) {
            float const edges[] = {0.0f, detail::one_minus_epsilon, c1[size / 2]};
            float const u = k < 3 ? edges[k] : rng.u();
            float p1, p2;
            int o1, o2;
            float const x1 = detail::sample_cdf_1d(f.data(), c1.data(), n, i1, u, p1, o1);
            float const x2 = mrs::sample_cdf_1d(f.data(), c2.data(), n, i2, u, p2, o2);
            // GH6-F3: at u = 0 mr-sanders returns bucket 0 with or without mass; the first
            // with mass is taken instead, where the table has any.
            int const first = static_cast<int>(
                std::find_if(f.begin(), f.end(), [](float x) { return x > 0.0f; }) - f.begin());
            if (u == 0.0f && first > 0 && first < n) {
                ASSERT_EQ(o1, first);
                ASSERT_TRUE(same(x1, static_cast<float>(first) / static_cast<float>(n)) &&
                            same(p1, f[size_t(first)] / i1));
                continue;
            }
            ASSERT_TRUE(same(x1, x2) && same(p1, p2) && o1 == o2);
            ASSERT_EQ(detail::lower_bound_index(c1.data(), n + 1, u),
                      mrs::lower_bound_index(c2.data(), n + 1, u));
            ASSERT_EQ(detail::upper_bound_index(c1.data(), n + 1, u),
                      mrs::upper_bound_index(c2.data(), n + 1, u));
        }
    }
}

// Past kCdfBlock values, FABsum's order [Blanchard, Higham and Mary 2020]: the integral within
// (kCdfBlock + 1) u of the exact sum, and each value about twice that, where a serial float
// sum's error grows with n.
TEST(Math, Cdf1dSumsInBlocks) {
    Rng rng{21};
    int const n = 1 << 18;
    auto const size = static_cast<size_t>(n);
    double const u = std::ldexp(1.0, -24), bound = (detail::kCdfBlock + 1) * u;
    // Equal values: a serial float sum's error is largest there, 50 to 170 times the bound.
    for (bool const equal : {false, true}) {
        std::vector<float> f(size), cdf(size + 1);
        for (float& x : f)
            x = equal ? 0.1f : rng.log_in(-3.0f, 3.0f);
        float integral;
        detail::build_cdf_1d(f.data(), n, cdf.data(), integral);
        std::vector<double> exact(size + 1, 0.0);
        for (size_t i = 0; i < size; ++i)
            exact[i + 1] = exact[i] + static_cast<double>(f[i] / static_cast<float>(n));
        EXPECT_LE(std::abs(static_cast<double>(integral) - exact[size]) / exact[size], bound);
        for (size_t i = 0; i <= size; ++i)
            ASSERT_LE(std::abs(static_cast<double>(cdf[i]) - exact[i] / exact[size]),
                      2.0 * bound + 2.0 * u)
                << i << " equal " << equal;
    }
}

TEST(Math, StreamPickMatchesMrs) {
    Rng rng{21};
    float const special[] = {0.0f, -1.0f, kNaN, kInf, 1e-30f};
    for (int stream = 0; stream < 2000; ++stream) {
        detail::StreamPick a{0.0f, rng.u()};
        mrs::StreamPick b{0.0f, a.u};
        for (int i = 0; i < 64; ++i) {
            float const w = rng.next() % 8 ? rng.log_in(-20.0f, 20.0f) : special[rng.next() % 5];
            ASSERT_EQ(a.add(w), b.add(w));
            ASSERT_TRUE(same(a.sum, b.sum) && same(a.u, b.u));
        }
    }
    EXPECT_TRUE(same(detail::one_minus_epsilon, mrs::one_minus_epsilon));
    EXPECT_EQ(detail::one_minus_epsilon, std::nextafter(1.0f, 0.0f));
}

TEST(Math, BoundsAndScalarsMatchMrs) {
    Rng rng{22};
    detail::Bounds3f a;
    mrs::Bounds3f b;
    ASSERT_TRUE(same(a.lo, b.lo) && same(a.hi, b.hi));
    for (int i = 0; i < 1000; ++i) {
        Vec3f const p = rng.box(-5.0f, 5.0f) * Vec3f{1.0f, 0.5f, rng.u()};
        a = detail::expand(a, p);
        b = mrs::expand(b, M(p));
        ASSERT_TRUE(same(a.lo, b.lo) && same(a.hi, b.hi));
        ASSERT_EQ(a.max_extent(), b.max_extent());
    }
    float const values[] = {0.0f,
                            -0.0f,
                            1.0f,
                            -2.5f,
                            1e-40f,
                            std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max(),
                            kInf,
                            -kInf,
                            kNaN};
    for (float const x : values) {
        EXPECT_EQ(detail::is_finite(x), mrs::is_finite(x)) << x;
        EXPECT_EQ(detail::is_finite(x), std::isfinite(x)) << x;
        for (float const y : values) {
            EXPECT_TRUE(same(detail::min(x, y), std::min(x, y)));
            EXPECT_TRUE(same(detail::max(x, y), std::max(x, y)));
            if (y >= -1.0f) { // std::clamp's precondition
                EXPECT_TRUE(same(detail::clamp(x, -1.0f, y), std::clamp(x, -1.0f, y)));
            }
        }
    }
}

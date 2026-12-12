// csk::Guide's emission in an OptiX raygen (optix_guide.cu): guide::sample and aim without fast
// math as the CPU's, and with and without fast math at OptiX's level 0 as at its default
// (Distribution2DView's binary searches, data-dependent loops the levels compile differently);
// and guide::credit as the CPU's.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "optix_harness.h"
#include "optix_params.h"

using csktest::DeviceArray;
using csktest::OptixTest;

namespace {

bool same(float a, float b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
}
bool same(csk::Vec3f a, csk::Vec3f b) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}
bool same(csk::guide::Sample const& a, csk::guide::Sample const& b) {
    return a.light == b.light && a.id == b.id && a.target == b.target && a.infinite == b.infinite &&
           same(a.u_point.x, b.u_point.x) && same(a.u_point.y, b.u_point.y) &&
           same(a.u_dir.x, b.u_dir.x) && same(a.u_dir.y, b.u_dir.y) && same(a.density, b.density);
}
// What aim computes with IEEE operations only.
bool same_ieee(csk::guide::Aim const& a, csk::guide::Aim const& b) {
    return same(a.power_scale, b.power_scale) && same(a.cone_radius, b.cone_radius) &&
           same(a.cone_spread, b.cone_spread);
}
bool same(csk::guide::Aim const& a, csk::guide::Aim const& b) {
    return same_ieee(a, b) && same(a.origin, b.origin) && same(a.dir, b.dir);
}
bool same(GuideOutput const& a, GuideOutput const& b) {
    return same(a.s, b.s) && same(a.a, b.a);
}
// The same light, pair cell and target chosen.
bool same_choice(GuideOutput const& a, GuideOutput const& b) {
    return a.s.light == b.s.light && a.s.id == b.s.id && a.s.target == b.s.target &&
           a.s.infinite == b.s.infinite;
}

} // namespace

TEST_F(OptixTest, GuideEmissionMatchesTheCpu) {
    if (csktest::optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0)
        GTEST_SKIP() << "the test builds both levels itself";
    // Three casters, one of them holding light points, and three lights, one infinite: 9 pairs
    // of 16 x 16 cells (the default), their table shaped by credits; and a Power guide over five
    // lights.
    csk::Device cpu(csk::DeviceDesc::defaults());
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    std::vector<CSKEmitter> const em{{7, 0}, {8, 0}, {9, 1}, {11, 0}, {12, 1}};
    std::vector<CSKCaster> const ca{{3, {0.5f, -0.25f, 1.0f}, 2.5f},
                                    {4, {-1.0f, 2.0f, 0.5f}, 0.3f},
                                    {5, {2.0f, 0.0f, -1.0f}, 0.8f}};
    std::vector<float> w(9);
    for (float& x : w)
        x = 0.1f + u();
    csk::Guide pairs(cpu), power(cpu);
    ASSERT_TRUE(pairs.build(csk::GuideDesc::pairs(em.data(), 3, ca.data(), 3, w.data(), 16)));
    ASSERT_TRUE(power.build(csk::GuideDesc::power(em.data(), 5, w.data())));
    csk::guide::FeedbackView const fb = pairs.feedback();
    for (uint32_t i = 0; i < fb.n; ++i)
        if (rng() % 4 == 0)
            csk::guide::credit(fb, csk::guide::Channel::Surface, i, 100.0f * u());
    ASSERT_TRUE(pairs.update(1));

    // A Pairs guide whose first rows have no mass, their integrals flushed at build (test_guide
    // PairsWithoutMassAreLeftOut).
    std::vector<CSKEmitter> const em2{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca2{{5, {0.0f, 0.0f, 1.0f}, 1.0f}};
    std::vector<float> const w2{3e-37f, 1.0f};
    csk::Guide flushed(cpu);
    ASSERT_TRUE(flushed.build(csk::GuideDesc::pairs(em2.data(), 2, ca2.data(), 1, w2.data(), 4)));
    float const* const row_int = flushed.view().table.row_int;
    ASSERT_TRUE(row_int && row_int[0] == 0.0f);

    csk::Device gdev{csk::GpuDeviceDesc{}};
    ASSERT_TRUE(gdev);
    csk::Guide gpairs(gdev), gpower(gdev), gflushed(gdev);
    ASSERT_TRUE(gpairs.upload(pairs, CSK_GPU_GUIDE_EMISSION));
    ASSERT_TRUE(gpower.upload(power, CSK_GPU_GUIDE_EMISSION));
    ASSERT_TRUE(gflushed.upload(flushed, CSK_GPU_GUIDE_EMISSION));

    // Fixed uniforms: their ends, then random ones; light points about the casters.
    float const top = csk::detail::one_minus_epsilon;
    std::vector<GuideInput> in{{{0.0f, 0.0f}, {0.0f, 0.0f}, {}, {0.0f, 0.0f, 1.0f}},
                               {{top, top}, {top, top}, {}, {0.0f, 0.0f, -1.0f}},
                               {{0.5f, top}, {top, 0.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}}};
    while (in.size() < 4096) {
        GuideInput i;
        i.u_point = {u(), u()};
        i.u_dir = {u(), u()};
        i.light_point = {6.0f * u() - 3.0f, 6.0f * u() - 3.0f, 6.0f * u() - 3.0f};
        float const z = 2.0f * u() - 1.0f, phi = 6.2831853f * u(), r = std::sqrt(1.0f - z * z);
        i.light_dir = {r * std::cos(phi), r * std::sin(phi), z};
        in.push_back(i);
    }
    auto const n = static_cast<unsigned>(in.size());

    // The CPU's, on the CPU guides' own arrays.
    csk::Vec3f const center{0.5f, -0.25f, 1.0f};
    float const radius = 9.0f;
    csk::guide::GuideView const hp = pairs.view(), hw = power.view();
    std::vector<GuideOutput> cpu_pairs(n), cpu_power(n);
    for (uint32_t i = 0; i < n; ++i) {
        GuideOutput& o = cpu_pairs[i];
        o.s = csk::guide::sample(hp, i, in[i].u_point, in[i].u_dir);
        if (o.s)
            o.a = o.s.infinite ? csk::guide::aim_infinite(hp, o.s, in[i].light_dir, center, radius)
                               : csk::guide::aim(hp, o.s, in[i].light_point);
        cpu_power[i].s = csk::guide::sample(hw, i, in[i].u_point, in[i].u_dir);
    }

    DeviceArray<GuideInput> const inputs(in);
    DeviceArray<GuideOutput> out(n);
    GuideParams gp{};
    gp.center = center;
    gp.radius = radius;
    gp.in = inputs.get();
    gp.out = out.get();

    // Each module's outputs at each level: [module][level], the Pairs guide's then Power's.
    std::vector<GuideOutput> got[2][2][2];
    char const* const modules[2] = {CSK_IR_guide_ieee, CSK_IR_guide_fast};
    OptixCompileOptimizationLevel const levels[2] = {OPTIX_COMPILE_OPTIMIZATION_DEFAULT,
                                                     OPTIX_COMPILE_OPTIMIZATION_LEVEL_0};
    for (int m = 0; m < 2; ++m)
        for (int l = 0; l < 2; ++l) {
            csktest::Programs p;
            p.modules = {modules[m]};
            p.raygen = {0, "__raygen__guide"};
            csktest::Pipeline const pipe(context, p, levels[l]);
            ASSERT_TRUE(pipe);
            for (int g = 0; g < 2; ++g) {
                gp.view = g == 0 ? gpairs.view() : gpower.view();
                pipe.launch(gp, n);
                got[m][l][g] = out.download();
            }
            // The flushed guide at u_dir (0, 0) and (top, 0): the CPU's sample, its choice under
            // fast math, with density > 0.
            gp.view = gflushed.view();
            pipe.launch(gp, 3);
            std::vector<GuideOutput> const f = out.download();
            for (uint32_t i : {0u, 2u}) {
                csk::guide::Sample const c =
                    csk::guide::sample(flushed.view(), i, in[i].u_point, in[i].u_dir);
                EXPECT_GT(f[i].s.density, 0.0f) << "module " << m << " level " << l << " in " << i;
                EXPECT_TRUE(m ? f[i].s.light == c.light && f[i].s.id == c.id : same(f[i].s, c))
                    << "module " << m << " level " << l << " in " << i;
            }
        }

    // Level 0 as the default and the IEEE module as the CPU. Fast math implies -fmad=true, and
    // OptiX contracts the fast module's arithmetic differently at each level (with -fmad=false its
    // levels agree), so there only the choices are compared.
    int levels_differ = 0, sampled = 0, not_cpu = 0;
    float trig = 0.0f; // the largest difference over its bound, below
    // Component j's difference over its bound, bound(j) u.
    auto const within = [&](csk::Vec3f a, csk::Vec3f b, auto const& bound) {
        for (int j = 0; j < 3; ++j)
            trig = (std::max)(trig, std::abs(a[j] - b[j]) / (bound(j) * 0x1p-24f));
    };
    for (uint32_t i = 0; i < n; ++i) {
        for (int g = 0; g < 2; ++g)
            levels_differ += !same(got[0][0][g][i], got[0][1][g][i]) +
                             !same_choice(got[1][0][g][i], got[1][1][g][i]);
        GuideOutput const& o = got[0][0][0][i];
        GuideOutput const& c = cpu_pairs[i];
        sampled += bool(c.s);
        not_cpu += !same(o.s, c.s) + !same(got[0][0][1][i].s, cpu_power[i].s);
        if (!c.s)
            continue;
        // Host and device make the same IEEE operations on the same values but cos(phi) and
        // sin(phi), within 2 ulps on the device (CUDA C++ Programming Guide, Mathematical
        // Functions) and 1 in glibc (its manual, Errors in Math Functions): below 1, at most 3u
        // apart, u = 2^-24. To first order in u, component j of aim's direction (R = 1) or
        // aim_infinite's origin (R the caster's radius) differs by the exact change,
        // 3u R (|t_j| + |b_j|) <= 3 sqrt(2) u R over a row of the orthonormal frame, plus each
        // side's rounding, at most k u T_j: T_j is the sum of the magnitudes of the expression's
        // terms and k the most roundings on one (Higham, Accuracy and Stability of Numerical
        // Algorithms, 2nd ed., Lemma 3.1). The direction's k is 4 and T_j <= 1 (a unit vector
        // dotted with a unit row); the origin's k is 12 and T_j <= |c_j| + R + |d_j| (sum_i
        // |d_i| (|c_i| + R + |s_i|) + r), c the caster's center, d the direction, s and r the
        // scene sphere's center and radius.
        float const exact = 3.0f * std::sqrt(2.0f);
        not_cpu += !same_ieee(o.a, c.a);
        if (c.s.infinite) {
            not_cpu += !same(o.a.dir, c.a.dir);
            csk::guide::Pair const& pr = hp.pairs[c.s.id / hp.cells];
            csk::Vec3f const dir = in[i].light_dir;
            float sum = radius;
            for (int j = 0; j < 3; ++j)
                sum +=
                    std::abs(dir[j]) * (std::abs(pr.center[j]) + pr.radius + std::abs(center[j]));
            within(o.a.origin, c.a.origin, [&](int j) {
                return exact * pr.radius +
                       2.0f * 12.0f * (std::abs(pr.center[j]) + pr.radius + std::abs(dir[j]) * sum);
            });
        } else {
            not_cpu += !same(o.a.origin, c.a.origin);
            within(o.a.dir, c.a.dir, [&](int) { return exact + 2.0f * 4.0f; });
        }
    }
    std::printf("%d of %u photons sampled; the trigonometry's largest difference %g of its bound\n",
                sampled, n, static_cast<double>(trig));
    RecordProperty("trig_of_bound", std::to_string(trig));
    EXPECT_EQ(sampled, static_cast<int>(n));
    EXPECT_EQ(levels_differ, 0);
    EXPECT_EQ(not_cpu, 0);
    EXPECT_LE(trig, 1.0f);
}

// Credits of 1 or more reach 2^32 in fixed point, where FixedSum's sums came out wrong from
// OptiX 9.1 in other forms of its add (docs/conventions.md, Bits); the largest are clamped and
// saturate their cells. Each cell's credits are of one tier: x 2^32 (and +Inf), x 2^8, x 2^-8, or
// the edge cases.
TEST_F(OptixTest, GuideCreditsAreTheCpus) {
    uint32_t const cells = 64, n = 64 * cells;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    float const odd[] = {std::nanf(""), -1.0f,      0.0f, 0x1p-33f,
                         0x1.8p-32f,    0x1.4p-31f, 1.0f, 0x1.000002p0f};
    std::vector<float> w(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t const tier = i % cells % 4;
        w[i] = tier == 0 ? (rng() % 8 ? u01(rng) * 0x1p32f : std::numeric_limits<float>::infinity())
               : tier == 1 ? u01(rng) * 0x1p8f
               : tier == 2 ? u01(rng) * 0x1p-8f
                           : odd[rng() % 8];
    }
    auto const channel = [&](uint32_t i) {
        return i / cells % 2 ? csk::guide::Channel::Beam : csk::guide::Channel::Surface;
    };
    std::vector<uint64_t> surface(cells), beam(cells);
    csk::guide::FeedbackView const cpu{surface.data(), beam.data(), cells};
    for (uint32_t i = 0; i < n; ++i)
        csk::guide::credit(cpu, channel(i), i % cells, w[i]);
    int past = 0, full = 0;
    for (uint32_t c = 0; c < cells; ++c)
        for (uint64_t const s : {surface[c], beam[c]}) {
            past += s > 0xffffffffull && s != ~0ull;
            full += s == ~0ull;
        }
    EXPECT_GE(past, 32);
    EXPECT_GE(full, 32);

    DeviceArray<float> const credits(w);
    for (char const* const m : {CSK_IR_guide_ieee, CSK_IR_guide_fast}) {
        csktest::Programs p;
        p.modules = {m};
        p.raygen = {0, "__raygen__credit"};
        csktest::Pipeline const pipe(context, p);
        ASSERT_TRUE(pipe);
        DeviceArray<uint64_t> const s(cells), b(cells);
        GuideParams gp{};
        gp.feedback = {s.get(), b.get(), cells};
        gp.credit = credits.get();
        pipe.launch(gp, n);
        EXPECT_EQ(s.download(), surface) << m;
        EXPECT_EQ(b.download(), beam) << m;
    }
}

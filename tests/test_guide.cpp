// Tests of the emission guide (src/guiding.cpp): sampling against the table, learning, failures.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "support.h"

CSK_NAMESPACE_USE

namespace {

using csk::guide::Channel;
using csktest::chi2_test;
using csktest::mean_test;

// Uniform in (0, 1) on 2^23 midpoints, which are exact in float.
struct Rng {
    std::mt19937 g;
    explicit Rng(uint32_t seed) : g(seed) {}
    float u() { return (static_cast<float>(g() >> 9) + 0.5f) * 0x1p-23f; }
    csk::Vec2f u2() {
        float const x = u();
        return {x, u()};
    }
    uint32_t below(size_t n) { return static_cast<uint32_t>(g() % n); }
};

struct Scene {
    std::vector<CSKEmitter> emitters;
    std::vector<CSKCaster> casters;
    std::vector<float> weights;
    csk::GuideDesc desc(uint32_t res = 16) const {
        return csk::GuideDesc::pairs(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                     casters.data(), static_cast<uint32_t>(casters.size()),
                                     weights.data(), res);
    }
};

// The first emitter is infinite; every weight is positive.
Scene scene(Rng& rng, uint32_t n_emitters, uint32_t n_casters) {
    Scene s;
    for (uint32_t e = 0; e < n_emitters; ++e)
        s.emitters.push_back({10 + e, e == 0});
    for (uint32_t c = 0; c < n_casters; ++c)
        s.casters.push_back({100 + c, {rng.u() * 4 - 2, rng.u() * 4 - 2, rng.u()}, 0.5f + rng.u()});
    for (uint32_t i = 0; i < n_emitters * n_casters; ++i)
        s.weights.push_back(0.1f + 10 * rng.u());
    return s;
}

CSKGuideData get(csk::Guide const& g) {
    CSKGuideData d{};
    EXPECT_TRUE(cskGuideGetData(g.get(), &d));
    return d;
}

template <class T> bool same(T const* a, T const* b, size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(T)) == 0;
}

// Expects the same pairs, tables and learned state, bit for bit.
void expect_same_state(CSKGuideData const& a, CSKGuideData const& b) {
    ASSERT_EQ(a.n_pairs, b.n_pairs);
    EXPECT_TRUE(same(a.pairs, b.pairs, a.n_pairs));
    ASSERT_EQ(a.table_nu, b.table_nu);
    ASSERT_EQ(a.table_nv, b.table_nv);
    auto const nu = static_cast<size_t>(a.table_nu), nv = static_cast<size_t>(a.table_nv);
    EXPECT_TRUE(same(a.table_func, b.table_func, nu * nv));
    EXPECT_TRUE(same(a.table_cdf, b.table_cdf, (nu + 1) * nv));
    EXPECT_TRUE(same(a.table_row_int, b.table_row_int, nv));
    EXPECT_TRUE(same(a.table_marg_cdf, b.table_marg_cdf, nv + 1));
    EXPECT_TRUE(same(&a.table_marg_int, &b.table_marg_int, 1));
    EXPECT_TRUE(same(a.feedback_surface, b.feedback_surface, a.n_feedback));
    EXPECT_TRUE(same(a.feedback_beam, b.feedback_beam, a.n_feedback));
}

void expect_empty(csk::Guide const& g) {
    CSKGuideData const d = get(g);
    EXPECT_EQ(d.n_pairs, 0u);
    EXPECT_EQ(d.n_lights, 0u);
    EXPECT_EQ(d.n_feedback, 0u);
    EXPECT_FALSE(csk::guide::sample(g.view(), {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// Credits peaked on a few cells, some over the clamp or not positive, on both channels.
void credit_some(Rng& rng, csk::guide::FeedbackView const& f, int n = 3000) {
    for (int i = 0; i < n; ++i) {
        auto const id = static_cast<uint32_t>(std::pow(rng.u(), 3.0f) * static_cast<float>(f.n));
        float const r = rng.u();
        float const w = r < 0.01f ? 2e6f : r < 0.02f ? -1.0f : r < 0.03f ? 0.0f : 3.0f * rng.u();
        bool const beam = rng.u() < 0.3f;
        csk::guide::credit(f, beam ? Channel::Beam : Channel::Surface, id, w);
    }
}

// The share of the table that each cell holds.
std::vector<double> cell_probabilities(CSKGuideData const& d) {
    size_t const n = static_cast<size_t>(d.table_nu) * static_cast<size_t>(d.table_nv);
    std::vector<double> p(d.table_func, d.table_func + n);
    double const sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (double& x : p)
        x /= sum;
    return p;
}

} // namespace

// Samples follow the table's shares and carry the pair, target, point and density of their cell.
TEST(Guide, SampledCellsFollowTheTable) {
    Rng rng(2);
    Scene const sc = scene(rng, 2, 3);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(8)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));

    CSKGuideData const d = get(g);
    csk::guide::GuideView const v = g.view();
    std::vector<double> obs(d.n_feedback), expected = cell_probabilities(d);
    ASSERT_EQ(expected.size(), d.n_feedback);
    int const n = 400000;
    for (int i = 0; i < n; ++i) {
        csk::Vec2f const up = rng.u2(), ud = rng.u2();
        csk::guide::Sample const s = csk::guide::sample(v, up, ud);
        ASSERT_LT(s.id, d.n_feedback);
        // The joint density over pairs and tiles [CK20 eqs. 3-4]: the cell's share x cells.
        EXPECT_NEAR(static_cast<double>(s.density), expected[s.id] * d.cells,
                    1e-5 * expected[s.id] * d.cells);
        CSKGuidePair const& p = d.pairs[s.id / d.cells];
        EXPECT_EQ(s.light, p.light);
        EXPECT_EQ(s.target, p.target);
        EXPECT_EQ(s.infinite, p.infinite != 0);
        EXPECT_EQ(s.u_point.x, up.x);
        // The point lies in its cell of the pair's tile.
        uint32_t const cell = s.id % d.cells;
        EXPECT_NEAR(static_cast<double>(s.u_dir.x) * 8.0, cell % 8 + 0.5, 0.5 + 1e-4);
        EXPECT_NEAR(static_cast<double>(s.u_dir.y) * 8.0, cell / 8 + 0.5, 0.5 + 1e-4);
        obs[s.id] += 1.0;
    }
    for (double& e : expected)
        e *= n;
    EXPECT_TRUE(chi2_test(obs, expected));
}

// The directions aimed from a local light follow the table within the cone (chi-square over
// bins of equal solid angle), and the power is kept: E[power_scale] is the solid angle of the
// cone (local) or the area of the disk (infinite) [CK20 4.3].
TEST(Guide, AimFollowsTheConeAndKeepsThePower) {
    Rng rng(3);
    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{5, {0.5f, -0.25f, 1.0f}, 1.0f}};
    std::vector<float> const w{1.0f, 0.7f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    constexpr uint32_t res = 8, bins = 2 * res;
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), res)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));
    CSKGuideData const d = get(g);
    csk::guide::GuideView const v = g.view();
    std::vector<double> const p = cell_probabilities(d);
    double const p_local = std::accumulate(p.begin(), p.begin() + res * res, 0.0);
    csk::Vec3f const center{0.5f, -0.25f, 1.0f};

    // A light outside the caster, inside it, and so far away that the cone holds only a few
    // dozen float cosines.
    for (csk::Vec3f const light : {csk::Vec3f{2.0f, 1.5f, 3.0f}, csk::Vec3f{0.7f, 0.0f, 1.2f},
                                   csk::Vec3f{300.0f, 200.0f, 100.0f}}) {
        csk::Vec3f const to_c = center - light;
        float const dist = csk::length(to_c);
        csk::Frame const frame(to_c / dist);
        double const sin_max = 1.0 / static_cast<double>(dist);
        double const cone = dist > 1.0f ? 1.0 - std::sqrt(1.0 - sin_max * sin_max) : 2.0;

        std::vector<double> obs(bins * bins + 1); // the last: outside the cone
        double n_local = 0.0, sum_local = 0.0, sum2_local = 0.0, sum_inf = 0.0, sum2_inf = 0.0;
        constexpr int n = 400000;
        for (int i = 0; i < n; ++i) {
            csk::guide::Sample const s = csk::guide::sample(v, rng.u2(), rng.u2());
            ASSERT_TRUE(s);
            if (s.infinite) {
                csk::guide::Aim const a =
                    csk::guide::aim_infinite(v, s, {0.0f, 0.6f, -0.8f}, {0.0f, 0.0f, 0.0f}, 10.0f);
                double const ps = static_cast<double>(a.power_scale);
                sum_inf += ps;
                sum2_inf += ps * ps;
                continue;
            }
            csk::guide::Aim const a = csk::guide::aim(v, s, light);
            double const ps = static_cast<double>(a.power_scale);
            sum_local += ps;
            sum2_local += ps * ps;
            n_local += 1.0;
            csk::Vec3f const l = frame.to_local(a.dir);
            auto const x = static_cast<double>(l.x), y = static_cast<double>(l.y),
                       z = static_cast<double>(l.z);
            double const ux = (z > 0.0 ? (x * x + y * y) / (1.0 + z) : 1.0 - z) / cone;
            double phi = std::atan2(y, x);
            phi = phi < 0.0 ? phi + 2.0 * csk::pi<double> : phi;
            auto const bx = static_cast<size_t>(std::clamp(ux * bins, 0.0, bins - 1e-9));
            auto const by = static_cast<size_t>(
                std::clamp(bins * phi / (2.0 * csk::pi<double>), 0.0, bins - 1e-9));
            obs[ux > 1.0 + 1e-3 ? bins * bins : by * bins + bx] += 1.0;
        }
        std::vector<double> expected(bins * bins + 1);
        for (size_t b = 0; b < bins * bins; ++b)
            expected[b] = n_local * p[(b / bins / 2) * res + b % bins / 2] / p_local / 4.0;
        EXPECT_TRUE(chi2_test(obs, expected));

        EXPECT_TRUE(mean_test(sum_local, sum2_local, n, 2.0 * csk::pi<double> * cone, 3.0));
        EXPECT_TRUE(mean_test(sum_inf, sum2_inf, n, csk::pi<double>, 3.0));
    }
}

// One caster of infinite radius and no id makes one pair per light, with the light's power as
// its weight. Lights are then picked by power, u_dir is uniform, and the density is the power
// share of the light.
TEST(Guide, AnInfiniteCasterSamplesAsPower) {
    Rng rng(5);
    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}, {3, 0}};
    CSKCaster const sphere{csk::kNone, {0.0f, 0.0f, 0.0f}, std::numeric_limits<float>::infinity()};
    std::vector<float> const power{1.0f, 2.0f, 5.0f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 3, &sphere, 1, power.data(), 8)));
    CSKGuideData const d = get(g);
    ASSERT_EQ(d.n_pairs, 3u);
    for (uint32_t p = 0; p < 3; ++p) {
        EXPECT_EQ(d.pairs[p].light, em[p].light);
        EXPECT_EQ(d.pairs[p].target, csk::kNone);
        EXPECT_EQ(d.pairs[p].radius, std::numeric_limits<float>::infinity());
        EXPECT_EQ(d.pairs[p].prior, power[p] / 8.0f);
    }
    csk::guide::GuideView const v = g.view();
    std::vector<double> lights(3);
    std::vector<std::vector<double>> quads(3, std::vector<double>(16));
    constexpr int n = 200000;
    for (int i = 0; i < n; ++i) {
        csk::guide::Sample const s = csk::guide::sample(v, rng.u2(), rng.u2());
        ASSERT_TRUE(s);
        uint32_t const l = s.light - 1;
        lights[l] += 1.0;
        ASSERT_EQ(s.infinite, em[l].infinite != 0);
        float const share = power[l] / 8.0f;
        ASSERT_NEAR(s.density, share, 1e-5f * share);
        quads[l][static_cast<size_t>(s.u_dir.x * 4.0f) * 4 +
                 static_cast<size_t>(s.u_dir.y * 4.0f)] += 1.0;
    }
    EXPECT_TRUE(chi2_test(lights, {n * 1.0 / 8.0, n * 2.0 / 8.0, n * 5.0 / 8.0}));
    for (uint32_t l = 0; l < 3; ++l)
        EXPECT_TRUE(chi2_test(quads[l], std::vector<double>(16, lights[l] / 16.0))) << l;
}

// GuideDesc::caster_free builds, bit for bit, the guide of the hand-written desc: lights 0 to
// n - 1, not infinite, and one caster of infinite radius and id kNone. The same holds after
// equal credits and an update. A Power desc without emitters also numbers the lights 0 to n - 1.
TEST(Guide, CasterFreeIsTheHandBuiltDesc) {
    std::vector<float> const w{1.0f, 0.0f, 2.5f, 5.0f};
    std::vector<CSKEmitter> const em{{0, 0}, {1, 0}, {2, 0}, {3, 0}};
    CSKCaster const sphere{csk::kNone, {0.0f, 0.0f, 0.0f}, std::numeric_limits<float>::infinity()};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide named(dev), by_hand(dev);
    for (uint32_t res : {16u, 8u}) {
        SCOPED_TRACE(testing::Message() << "tile " << res);
        csk::GuideDesc const d = res == 16 ? csk::GuideDesc::caster_free(w.data(), 4)
                                           : csk::GuideDesc::caster_free(w.data(), 4, res);
        EXPECT_EQ(d.emitters, nullptr);
        EXPECT_EQ(d.casters, nullptr);
        ASSERT_TRUE(named.build(d));
        ASSERT_TRUE(by_hand.build(csk::GuideDesc::pairs(em.data(), 4, &sphere, 1, w.data(), res)));
        EXPECT_EQ(get(named).n_pairs, 3u);
        expect_same_state(get(named), get(by_hand));
        Rng a(res), b(res);
        credit_some(a, named.feedback());
        credit_some(b, by_hand.feedback());
        ASSERT_TRUE(named.update(1));
        ASSERT_TRUE(by_hand.update(1));
        expect_same_state(get(named), get(by_hand));
    }
    ASSERT_TRUE(named.build(csk::GuideDesc::power(nullptr, 4, w.data())));
    ASSERT_TRUE(by_hand.build(csk::GuideDesc::power(em.data(), 4, w.data())));
    CSKGuideData const p = get(named), q = get(by_hand);
    ASSERT_EQ(p.n_lights, 4u);
    ASSERT_EQ(q.n_lights, 4u);
    EXPECT_TRUE(same(p.lights, q.lights, 4));
    EXPECT_TRUE(same(p.infinite, q.infinite, 4));
    EXPECT_TRUE(same(p.power, q.power, 4));
    EXPECT_TRUE(same(p.power_cdf, q.power_cdf, 5));
    EXPECT_TRUE(same(&p.power_int, &q.power_int, 1));
}

// Power [Jen96] picks lights in proportion to their powers and remaps u_point.x within the
// chosen light.
TEST(Guide, PowerPicksLightsByPower) {
    std::vector<CSKEmitter> const em{{7, 0}, {8, 0}, {9, 1}, {11, 0}, {12, 0}};
    std::vector<float> const power{1.0f, 0.0f, 3.0f, 6.0f, 0.5f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(csk::GuideDesc::power(em.data(), 5, power.data())));
    CSKGuideData const d = get(g);
    EXPECT_EQ(d.kind, CSK_GUIDE_POWER);
    EXPECT_EQ(d.n_lights, 5u);
    EXPECT_EQ(d.n_feedback, 0u);
    std::vector<float> cdf(6);
    float integral = 0.0f;
    csk::detail::build_cdf_1d(power.data(), 5, cdf.data(), integral);
    EXPECT_TRUE(same(d.power_cdf, cdf.data(), 6));
    EXPECT_TRUE(same(&d.power_int, &integral, 1));
    ASSERT_TRUE(g.update(1)); // learns nothing, so its views stay current
    EXPECT_EQ(g.generation(), d.generation);

    Rng rng(4);
    csk::guide::GuideView const v = g.view();
    double const total = 10.5;
    std::vector<double> obs(5), expected(5), obs_u(16), expected_u(16);
    int const n = 200000;
    for (int i = 0; i < n; ++i) {
        csk::Vec2f const up = rng.u2(), ud = rng.u2();
        csk::guide::Sample const s = csk::guide::sample(v, up, ud);
        auto const e = static_cast<size_t>(
            std::find_if(em.begin(), em.end(),
                         [&](CSKEmitter const& x) { return x.light == s.light; }) -
            em.begin());
        ASSERT_LT(e, 5u);
        EXPECT_NEAR(static_cast<double>(s.density), static_cast<double>(power[e]) / total, 1e-6);
        EXPECT_EQ(s.infinite, em[e].infinite != 0);
        EXPECT_EQ(s.id, csk::kNone);
        EXPECT_EQ(s.target, csk::kNone);
        EXPECT_EQ(s.u_point.y, up.y);
        EXPECT_EQ(s.u_dir.x, ud.x);
        EXPECT_EQ(s.u_dir.y, ud.y);
        ASSERT_TRUE(s.u_point.x >= 0.0f && s.u_point.x < 1.0f);
        obs[e] += 1.0;
        obs_u[static_cast<size_t>(s.u_point.x * 16.0f)] += 1.0;
    }
    for (size_t e = 0; e < 5; ++e)
        expected[e] = n * static_cast<double>(power[e]) / total;
    std::fill(expected_u.begin(), expected_u.end(), n / 16.0);
    EXPECT_TRUE(chi2_test(obs, expected));
    EXPECT_TRUE(chi2_test(obs_u, expected_u));
}

// Credits are fixed point, so their order and their threads do not matter.
TEST(Guide, CreditOrderDoesNotMatter) {
    Rng rng(5);
    Scene const sc = scene(rng, 2, 3);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(sc.desc()));
    ASSERT_TRUE(b.build(sc.desc()));
    uint32_t const n = a.feedback().n;

    struct Credit {
        uint32_t id;
        float w;
        Channel c;
    };
    std::vector<Credit> credits;
    for (int i = 0; i < 40000; ++i)
        credits.push_back({rng.below(n), 100.0f * rng.u() * rng.u() * rng.u(),
                           rng.u() < 0.5f ? Channel::Surface : Channel::Beam});
    for (Credit const& c : credits)
        csk::guide::credit(a.feedback(), c.c, c.id, c.w);

    std::shuffle(credits.begin(), credits.end(), rng.g);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (size_t i = t; i < credits.size(); i += 4)
                csk::guide::credit(b.feedback(), credits[i].c, credits[i].id, credits[i].w);
        });
    for (auto& t : threads)
        t.join();

    expect_same_state(get(a), get(b));
    ASSERT_TRUE(a.update(1));
    ASSERT_TRUE(b.update(1));
    expect_same_state(get(a), get(b));
}

// A credit is clamped below 2^32 (in fixed point at 2^32). The sum of a cell saturates at
// 2^64 - 1 and stays the brightest cell of its pair through an update.
TEST(Guide, CreditsAndSumsSaturate) {
    uint64_t constexpr top = std::numeric_limits<uint64_t>::max();
    uint64_t constexpr one = 4294967296, max_credit = 0xffffff0000000000ull, mega = 1000000 * one;
    float constexpr inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(csk::guide::quantize(1.0f), one);
    EXPECT_EQ(csk::guide::quantize(1e6f), mega);
    EXPECT_EQ(csk::guide::quantize(0x1.fffffep31f), max_credit);
    EXPECT_EQ(csk::guide::quantize(0x1p32f), max_credit);
    EXPECT_EQ(csk::guide::quantize(3e38f), max_credit);
    EXPECT_EQ(csk::guide::quantize(inf), max_credit);
    EXPECT_EQ(csk::guide::quantize(std::numeric_limits<float>::quiet_NaN()), 0u);
    EXPECT_EQ(csk::guide::quantize(-1.0f), 0u);
    EXPECT_EQ(csk::guide::quantize(0.0f), 0u);
    EXPECT_EQ(csk::guide::quantize(std::numeric_limits<float>::denorm_min()), 0u);

    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 1.0f}};
    std::vector<float> const w{1.0f, 2.0f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide a(dev);
    ASSERT_TRUE(a.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 0)));
    uint32_t const cells = 16 * 16, n = 2 * cells;
    csk::guide::FeedbackView const f = a.feedback();
    ASSERT_EQ(f.n, n);
    struct Credit {
        uint32_t id;
        float w;
    };
    std::vector<Credit> const credits{{0, 1.0f}, {1, 1e6f}, {300, 2e6f}, {300, 0.5f}, {7, 3.0f}};

    // Cells start near or at 2^64 - 1, as a collect may leave them, then receive credits.
    for (Channel c : {Channel::Surface, Channel::Beam}) {
        uint64_t* const fb = c == Channel::Surface ? f.surface : f.beam;
        fb[0] = top - 5;
        fb[1] = uint64_t{1} << 40;
        fb[300] = top;
        for (Credit const& k : credits)
            csk::guide::credit(f, c, k.id, k.w);
    }
    for (uint64_t const* fb : {f.surface, f.beam}) {
        EXPECT_EQ(fb[0], top);
        EXPECT_EQ(fb[1], (uint64_t{1} << 40) + mega);
        EXPECT_EQ(fb[300], top);
        EXPECT_EQ(fb[7], 3 * one);
    }
    ASSERT_TRUE(a.update(1));
    CSKGuideData const u = get(a);
    for (uint32_t i = 0; i < n; ++i) {
        if (i != 0 && i != 300) {
            EXPECT_LT(u.table_func[i], u.table_func[i < cells ? 0 : 300]) << i;
        }
    }
}

// The table after a build holds the priors, and a reset returns to them. Update and reset clear
// the credits and bump the generation.
TEST(Guide, ResetReturnsToThePriors) {
    Rng rng(6);
    Scene const sc = scene(rng, 2, 2);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev), h(dev);
    ASSERT_TRUE(g.build(sc.desc(4)));
    ASSERT_TRUE(h.build(sc.desc(4)));
    CSKGuideData d = get(g);
    EXPECT_EQ(d.cells, 16u);
    EXPECT_EQ(d.n_feedback, 64u);
    for (uint32_t i = 0; i < d.n_feedback; ++i)
        EXPECT_EQ(d.table_func[i], d.pairs[i / 16].prior / 16.0f);
    uint32_t const gen = d.generation;

    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));
    d = get(g);
    EXPECT_GT(d.generation, gen);
    EXPECT_FALSE(same(d.table_func, get(h).table_func, 64));
    for (uint32_t i = 0; i < d.n_feedback; ++i)
        EXPECT_EQ(d.feedback_surface[i] | d.feedback_beam[i], 0u);
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.reset());
    EXPECT_GT(get(g).generation, d.generation);
    expect_same_state(get(g), get(h));

    EXPECT_FALSE(g.update(0));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
}

// A refusal at any reservation of the build (and at every later one when persistent), or by the
// budget, leaves the guide empty with its bytes returned, for Pairs and for Power. The host can
// then fall back to Power.
TEST(Guide, RefusedMemoryLeavesItEmpty) {
    Rng rng(8);
    Scene const sc = scene(rng, 3, 3);
    std::vector<float> const powers{1.0f, 2.0f, 3.0f};
    double bytes = 0.0;
    for (bool const persistent : {false, true})
        for (bool const pairs : {true, false}) {
            SCOPED_TRACE(testing::Message()
                         << (pairs ? "Pairs" : "Power") << (persistent ? " persistent" : ""));
            csktest::Reservations res(persistent);
            csk::DeviceDesc dd;
            csk::Device dev(res.on(dd));
            csk::Guide g(dev);
            csk::GuideDesc const desc =
                pairs ? sc.desc() : csk::GuideDesc::power(sc.emitters.data(), 3, powers.data());
            ASSERT_TRUE(g.build(desc)); // every build first empties the guide
            int const sites = csktest::each_reservation_refusal(
                dev.get(), res, [&] { return g.build(desc); },
                [&](bool ok) {
                    EXPECT_FALSE(ok);
                    expect_empty(g);
                });
            EXPECT_GE(sites, pairs ? 9 : 4);
            EXPECT_TRUE(res.reached(pairs ? "guide feedback" : "guide powers"));
            if (pairs)
                bytes = dev.stat("memory.bytes");
        }
    EXPECT_GE(bytes, 9 * 256 * 40.0);

    csk::DeviceDesc small;
    small.memory_budget = static_cast<int64_t>(bytes) - 1;
    csk::Device tight(small);
    csk::Guide t(tight);
    EXPECT_FALSE(t.build(sc.desc()));
    EXPECT_EQ(tight.error(), CSK_ERROR_OUT_OF_MEMORY);
    expect_empty(t);
    EXPECT_EQ(tight.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(t.build(csk::GuideDesc::power(sc.emitters.data(), 3, powers.data())));
    EXPECT_TRUE(csk::guide::sample(t.view(), {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// Every refused desc leaves the guide empty.
TEST(Guide, RefusesInvalidDescs) {
    Rng rng(10);
    Scene const sc = scene(rng, 2, 2);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    float const nan = std::numeric_limits<float>::quiet_NaN();
    float const inf = std::numeric_limits<float>::infinity();
    auto const refused = [&](auto edit, CSKError code = CSK_ERROR_INVALID_ARGUMENT) {
        Scene s = sc;
        csk::GuideDesc d = s.desc();
        edit(s, d);
        ASSERT_TRUE(g.build(sc.desc()));
        EXPECT_FALSE(g.build(d));
        EXPECT_EQ(dev.error(), code);
        expect_empty(g);
    };
    using D = csk::GuideDesc;
    D uninitialized = sc.desc();
    uninitialized.size = 0;
    ASSERT_TRUE(g.build(sc.desc()));
    uint32_t const gen = get(g).generation;
    EXPECT_FALSE(g.build(uninitialized));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
    expect_empty(g);
    EXPECT_GT(get(g).generation, gen);
    ASSERT_TRUE(g.build(sc.desc()));
    EXPECT_FALSE(cskGuideBuild(g.get(), nullptr));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
    expect_empty(g);
    refused([](Scene&, D& d) { d.n_emitters = 0; });
    refused([](Scene&, D& d) { d.casters = nullptr; });
    refused([](Scene&, D& d) { d.n_casters = 0; });
    refused([](Scene&, D& d) { d.weights = nullptr; });
    refused([](Scene& s, D&) { s.weights[3] = -1.0f; });
    refused([nan](Scene& s, D&) { s.weights[1] = nan; });
    refused([inf](Scene& s, D&) { s.weights[0] = inf; });
    refused([](Scene& s, D&) { std::fill(s.weights.begin(), s.weights.end(), 0.0f); });
    refused([](Scene& s, D&) { std::fill(s.weights.begin(), s.weights.end(), 3e38f); });
    refused([](Scene& s, D&) { s.emitters[1].light = csk::kNone; });
    refused([](Scene& s, D&) { s.casters[1].radius = -1.0f; });
    refused([nan](Scene& s, D&) { s.casters[1].radius = nan; });
    refused([nan](Scene& s, D&) { s.casters[1].center[2] = nan; });
    refused([](Scene& s, D&) { s.casters[1].id = csk::kNone; }); // not the only caster
    refused([inf](Scene& s, D&) { s.casters[1].radius = inf; });
    refused([](Scene&, D& d) { d.tile_res = 1u << 16; }, CSK_ERROR_OUT_OF_MEMORY);
    refused([](Scene&, D& d) { d.tile_res = 32768; }, CSK_ERROR_OUT_OF_MEMORY);
    refused([](Scene&, D& d) {
        d.kind = CSK_GUIDE_POWER;
        d.n_emitters = 0;
    });
    refused([](Scene& s, D& d) {
        d.kind = CSK_GUIDE_POWER;
        s.weights[0] = s.weights[1] = 0.0f;
    });
    // The density of Power divides by the sum of the weights, which must be finite.
    refused([](Scene& s, D& d) {
        d.kind = CSK_GUIDE_POWER;
        s.weights[0] = s.weights[1] = 3e38f;
    });
}

// With n_photons given, the tiles share N / 4 cells [CK20 4.3] over the pairs of nonzero weight,
// at a resolution within [1, tile_res] (0 means 16, 0xFFFFFFFF means no bound). The guide equals
// one built with that resolution and no n_photons. Power ignores n_photons.
TEST(Guide, PhotonsAPassSizeTheTiles) {
    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{5, {0.0f, 0.0f, 1.0f}, 1.0f},
                                    {6, {2.0f, 0.0f, 1.0f}, 0.5f},
                                    {7, {-2.0f, 0.0f, 1.0f}, 0.7f}};
    // 5 pairs of nonzero weight, so N / 20 cells per pair. 4 are kept: the share of 1e-30 is 0.
    std::vector<float> const w{1e16f, 0.0f, 2e16f, 3e16f, 1e-30f, 4e16f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev), want(dev);
    uint32_t constexpr unbounded = 0xFFFFFFFFu;
    auto const desc = [&](uint32_t tile_res) {
        return csk::GuideDesc::pairs(em.data(), 2, ca.data(), 3, w.data(), tile_res);
    };
    struct Case {
        uint32_t tile_res;
        uint64_t n_photons;
        int32_t res;
    };
    for (Case const c : {Case{16, 0, 16}, Case{0, 0, 16}, Case{7, 0, 7}, Case{16, 20 * 25, 5},
                         Case{0, 20 * 25 - 1, 4}, Case{4, 20 * 25, 4}, Case{16, 1, 1},
                         Case{16, 20 * 17 * 17, 16}, Case{0, uint64_t{1} << 40, 16},
                         Case{unbounded, 20 * 17 * 17, 17}, Case{unbounded, 20 * 300 * 300, 300},
                         Case{unbounded, 3, 1}}) {
        SCOPED_TRACE(testing::Message() << c.tile_res << " " << c.n_photons);
        csk::GuideDesc d = desc(c.tile_res);
        d.n_photons = c.n_photons;
        ASSERT_TRUE(g.build(d));
        CSKGuideData const k = get(g);
        EXPECT_EQ(k.n_pairs, 4u);
        EXPECT_EQ(k.table_nu, c.res);
        EXPECT_EQ(k.cells, static_cast<uint32_t>(c.res * c.res));
        ASSERT_TRUE(want.build(desc(static_cast<uint32_t>(c.res))));
        expect_same_state(k, get(want));
    }
    // More than 2^31 - 2 cells is refused: 2^64 - 1 photons with no bound, and no bound without
    // photons.
    for (uint64_t const n : {~uint64_t{0}, uint64_t{0}}) {
        csk::GuideDesc d = desc(unbounded);
        d.n_photons = n;
        ASSERT_TRUE(g.build(desc(16)));
        EXPECT_FALSE(g.build(d));
        EXPECT_EQ(dev.error(), CSK_ERROR_OUT_OF_MEMORY);
        expect_empty(g);
    }
    csk::GuideDesc p = csk::GuideDesc::power(em.data(), 2, w.data());
    p.tile_res = unbounded;
    p.n_photons = 1;
    ASSERT_TRUE(g.build(p));
    EXPECT_EQ(get(g).n_lights, 2u);
}

// A pair without mass is left out, as is a light whose weights are all 0, so no sample has
// density 0, even at the ends of [0, 1).
TEST(Guide, PairsWithoutMassAreLeftOut) {
    float constexpr top = csk::detail::one_minus_epsilon;
    csk::Device dev(csk::DeviceDesc::defaults());
    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{5, {0.0f, 0.0f, 1.0f}, 1.0f}};
    auto const expect_mass = [&](csk::Guide const& g) {
        for (float uy : {0.0f, top})
            for (float ux : {0.0f, top}) {
                csk::guide::Sample const s = csk::guide::sample(g.view(), {0.5f, 0.5f}, {ux, uy});
                ASSERT_TRUE(s);
                EXPECT_GT(s.density, 0.0f);
                csk::guide::Aim const a =
                    s.infinite ? csk::guide::aim_infinite(g.view(), s, {0.0f, 0.0f, -1.0f},
                                                          {0.0f, 0.0f, 0.0f}, 10.0f)
                               : csk::guide::aim(g.view(), s, {3.0f, 3.0f, 3.0f});
                EXPECT_TRUE(std::isfinite(a.power_scale));
            }
    };
    // A weight of 0, or one whose share of a cell underflows: only light 2 is left.
    for (float const w0 : {0.0f, 1e-30f}) {
        std::vector<float> const w{w0, w0 > 0.0f ? 1e16f : 1.0f};
        csk::Guide g(dev);
        ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 4)));
        CSKGuideData const d = get(g);
        ASSERT_EQ(d.n_pairs, 1u);
        EXPECT_EQ(d.pairs[0].light, 2u);
        EXPECT_EQ(d.pairs[0].prior, 1.0f);
        EXPECT_EQ(d.n_feedback, 16u);
        expect_mass(g);
        csk::guide::credit(g.feedback(), Channel::Surface, 5, 1.0f);
        ASSERT_TRUE(g.update(1));
        expect_mass(g);
    }
    // A tiny weight is kept, and its cells have mass before and after learning.
    std::vector<float> const tiny{1e-30f, 1.0f};
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, tiny.data(), 4)));
    EXPECT_EQ(get(g).n_pairs, 2u);
    expect_mass(g);
    csk::guide::credit(g.feedback(), Channel::Surface, 21, 1.0f);
    ASSERT_TRUE(g.update(1));
    expect_mass(g);
    // In a late update t * u flushes to 0 under FTZ (u is the prior per cell of the tiny pair), so
    // its unseen cells lose their mass and its first row has none. At u = 0, sample() takes the
    // first row with mass.
    ASSERT_TRUE(g.update(1u << 24));
    CSKGuideData const late = get(g);
    EXPECT_EQ(late.table_func[0], 0.0f);
    expect_mass(g);
    // After the build alone: every cell of the 3e-37 pair is > 0, but the integrals of its rows
    // (u / 4) flush to 0, so the first rows of the marginal have no mass.
    std::vector<float> const flushed{3e-37f, 1.0f};
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, flushed.data(), 4)));
    CSKGuideData const built = get(g);
    EXPECT_EQ(built.n_pairs, 2u);
    EXPECT_GT(built.table_func[0], 0.0f);
    EXPECT_EQ(built.table_row_int[0], 0.0f);
    expect_mass(g);

    // A light whose weights are all 0 is left out: the same pairs and table as a desc without it.
    Rng rng(11);
    Scene sc = scene(rng, 3, 4);
    std::fill(sc.weights.begin() + 4, sc.weights.begin() + 8, 0.0f);
    ASSERT_TRUE(g.build(sc.desc(0)));
    std::vector<CSKEmitter> const drawn{sc.emitters[0], sc.emitters[2]};
    std::vector<float> w(sc.weights.begin(), sc.weights.begin() + 4);
    w.insert(w.end(), sc.weights.begin() + 8, sc.weights.end());
    csk::Guide without(dev);
    ASSERT_TRUE(
        without.build(csk::GuideDesc::pairs(drawn.data(), 2, sc.casters.data(), 4, w.data(), 0)));
    expect_same_state(get(g), get(without));

    // Power also never picks a light without power.
    std::vector<float> const power{0.0f, 1.0f};
    ASSERT_TRUE(g.build(csk::GuideDesc::power(em.data(), 2, power.data())));
    for (float u : {0.0f, top}) {
        csk::guide::Sample const s = csk::guide::sample(g.view(), {u, 0.5f}, {0.5f, 0.5f});
        EXPECT_EQ(s.light, 2u);
        EXPECT_EQ(s.density, 1.0f);
    }
}

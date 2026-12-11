// The emission guide (src/guiding.cpp): parity with mr-sanders, the core's sampling
// against the table, learning, store and load, and the failure contract.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mrs/guide_ref.h"
#include "support.h"

CSK_NAMESPACE_USE

namespace {

using csk::guide::Channel;
using csktest::chi2_test;
using csktest::mean_test;

// Uniform in (0, 1), on 2^23 midpoints (exact in float); PairsWithoutMassAreLeftOut tries
// the ends.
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

// Tables and learned state, bit for bit.
void expect_same_state(CSKGuideData const& a, CSKGuideData const& b) {
    ASSERT_EQ(a.n_pairs, b.n_pairs);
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
    EXPECT_FALSE(csk::guide::sample(g.view(), 0, {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// Credits peaked on a few cells, some over the clamp or not positive, on both channels.
void credit_some(Rng& rng, csk::guide::FeedbackView const& f, mrs::CausticGuiding* ref = nullptr,
                 int n = 3000) {
    for (int i = 0; i < n; ++i) {
        auto const id = static_cast<uint32_t>(std::pow(rng.u(), 3.0f) * static_cast<float>(f.n));
        float const r = rng.u();
        float const w = r < 0.01f ? 2e6f : r < 0.02f ? -1.0f : r < 0.03f ? 0.0f : 3.0f * rng.u();
        bool const beam = rng.u() < 0.3f;
        csk::guide::credit(f, beam ? Channel::Beam : Channel::Surface, id, w);
        if (ref)
            ref->record_visibility(id / mrs::kGuideCells, id % mrs::kGuideCells, w, beam);
    }
}

std::vector<mrs::Emitter> mrs_emitters(std::vector<CSKEmitter> const& em) {
    std::vector<mrs::Emitter> r;
    for (auto const& e : em)
        r.push_back({e.light, e.infinite != 0});
    return r;
}

std::vector<mrs::Caster> mrs_casters(std::vector<CSKCaster> const& ca) {
    std::vector<mrs::Caster> r;
    for (auto const& c : ca)
        r.push_back({c.id, {c.center[0], c.center[1], c.center[2]}, c.radius});
    return r;
}

// The pairs, the table and the pending credits are mr-sanders', bit for bit.
void expect_mrs(CSKGuideData const& d, mrs::CausticGuiding const& ref) {
    ASSERT_EQ(d.n_pairs, ref.pairs_.size());
    EXPECT_EQ(d.cells, uint32_t(mrs::kGuideCells));
    for (uint32_t i = 0; i < d.n_pairs; ++i) {
        mrs::CausticPair const& p = ref.pairs_[i];
        EXPECT_TRUE(same(&d.pairs[i].prior, &p.prior, 1));
        EXPECT_EQ(d.pairs[i].light, p.light_id);
        EXPECT_EQ(d.pairs[i].target, p.target_object);
        EXPECT_EQ(d.pairs[i].infinite != 0, p.infinite_light);
        EXPECT_EQ(d.pairs[i].radius, p.target_radius);
    }
    mrs::Distribution2D const& t = ref.table_;
    ASSERT_EQ(d.table_nu, t.nu);
    ASSERT_EQ(d.table_nv, t.nv);
    EXPECT_TRUE(same(d.table_func, t.func.data(), t.func.size()));
    EXPECT_TRUE(same(d.table_cdf, t.cdf.data(), t.cdf.size()));
    EXPECT_TRUE(same(d.table_row_int, t.row_int.data(), t.row_int.size()));
    EXPECT_TRUE(same(d.table_marg_cdf, t.marg_cdf.data(), t.marg_cdf.size()));
    EXPECT_TRUE(same(&d.table_marg_int, &t.marg_int, 1));
    ASSERT_EQ(d.n_feedback, ref.vis_.size());
    for (uint32_t i = 0; i < d.n_feedback; ++i) {
        EXPECT_EQ(d.feedback_surface[i], ref.vis_[i].load());
        EXPECT_EQ(d.feedback_beam[i], ref.vis_beam_[i].load());
    }
}

// A cell's share of the table.
std::vector<double> cell_probabilities(CSKGuideData const& d) {
    size_t const n = static_cast<size_t>(d.table_nu) * static_cast<size_t>(d.table_nv);
    std::vector<double> p(d.table_func, d.table_func + n);
    double const sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (double& x : p)
        x /= sum;
    return p;
}

} // namespace

// The pairs and the table after the build, after updates with the same credits (a
// thread's and a device's) and after a reset are mr-sanders' bit for bit.
TEST(Guide, MatchesMrsBitForBit) {
    Rng rng(1);
    Scene const sc = scene(rng, 3, 4);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(0))); // 0: mr-sanders' 16

    mrs::CausticGuiding ref;
    ref.build(mrs_emitters(sc.emitters), mrs_casters(sc.casters), sc.weights);
    expect_mrs(get(g), ref);

    for (uint32_t k = 1; k <= 6; ++k) {
        csk::guide::FeedbackView const f = g.feedback();
        credit_some(rng, f, &ref);
        std::vector<uint64_t> fixed(f.n);
        for (int i = 0; i < 200; ++i)
            fixed[rng.below(f.n)] += csk::guide::quantize(5.0f * rng.u());
        std::vector<unsigned long long> const ull(fixed.begin(), fixed.end());
        bool const beam = k % 2 == 0;
        ASSERT_TRUE(g.add_feedback(beam ? Channel::Beam : Channel::Surface, fixed.data(), f.n));
        ref.add_visibility(std::span<unsigned long long const>(ull), beam);
        expect_mrs(get(g), ref);

        ASSERT_TRUE(g.update(k));
        ref.update_from_feedback(static_cast<int>(k) - 1);
        expect_mrs(get(g), ref);
    }
    ASSERT_TRUE(g.reset());
    ref.reset();
    expect_mrs(get(g), ref);
}

// Sampled cells against the table's shares; each sample's pair, target and point.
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
        csk::guide::Sample const s = csk::guide::sample(v, static_cast<uint32_t>(i), up, ud);
        ASSERT_LT(s.id, d.n_feedback);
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

// A local light's directions against the cone, binned at equal solid angle (twice the
// tile's resolution), and the photons' power: E[power_scale] is the cone's solid angle
// (local) or the disk's area (infinite) [CK20 4.3].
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

    for (csk::Vec3f const light : {csk::Vec3f{2.0f, 1.5f, 3.0f}, csk::Vec3f{0.7f, 0.0f, 1.2f}}) {
        csk::Vec3f const to_c = center - light;
        float const dist = csk::length(to_c);
        csk::Frame const frame(to_c / dist);
        double const sin_max = 1.0 / static_cast<double>(dist);
        double const cone = dist > 1.0f ? 1.0 - std::sqrt(1.0 - sin_max * sin_max) : 2.0;

        std::vector<double> obs(bins * bins + 1); // the last: outside the cone
        double n_local = 0.0, sum_local = 0.0, sum2_local = 0.0, sum_inf = 0.0, sum2_inf = 0.0;
        constexpr int n = 400000;
        for (int i = 0; i < n; ++i) {
            csk::guide::Sample const s = csk::guide::sample(v, 0, rng.u2(), rng.u2());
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
            double const ux = (1.0 - static_cast<double>(l.z)) / cone;
            double phi = std::atan2(static_cast<double>(l.y), static_cast<double>(l.x));
            phi = phi < 0.0 ? phi + 2.0 * csk::pi<double> : phi;
            auto const bx = static_cast<size_t>(std::clamp(ux * bins, 0.0, bins - 1e-9));
            auto const by = static_cast<size_t>(
                std::clamp(bins * phi / (2.0 * csk::pi<double>), 0.0, bins - 1e-9));
            obs[ux < -1e-6 || ux > 1.0 + 1e-5 ? bins * bins : by * bins + bx] += 1.0;
        }
        std::vector<double> expected(bins * bins + 1);
        for (size_t b = 0; b < bins * bins; ++b)
            expected[b] = n_local * p[(b / bins / 2) * res + b % bins / 2] / p_local / 4.0;
        EXPECT_TRUE(chi2_test(obs, expected));

        EXPECT_TRUE(mean_test(sum_local, sum2_local, n, 2.0 * csk::pi<double> * cone, 3.0));
        EXPECT_TRUE(mean_test(sum_inf, sum2_inf, n, csk::pi<double>, 3.0));
    }
}

// A caster of infinite radius and no id, each light's power its weight: a pair a light, whose
// share of the table picks it as Power would. A local light's directions are the whole sphere in
// one world frame, the same from every point of the light; an infinite light's disk is the
// scene's sphere, behind which the photon starts. Over all photons, E[power_scale] is each local
// light's 4 pi and the disk's area.
TEST(Guide, AnInfiniteCasterIsEachLightsSphere) {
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
        EXPECT_LT(d.pairs[p].radius, 0.0f); // the whole sphere
        EXPECT_EQ(d.pairs[p].prior, power[p] / 8.0f);
    }
    csk::guide::GuideView const v = g.view();
    csk::Vec3f const scene{1.0f, 2.0f, 3.0f};
    float const scene_radius = 4.0f;
    std::vector<double> obs(3);
    double sum_local = 0.0, sum2_local = 0.0, sum_inf = 0.0, sum2_inf = 0.0;
    constexpr int n = 200000;
    for (int i = 0; i < n; ++i) {
        csk::guide::Sample const s = csk::guide::sample(v, 0, rng.u2(), rng.u2());
        ASSERT_TRUE(s);
        obs[s.light - 1] += 1.0;
        if (s.infinite) {
            csk::guide::Aim const a =
                csk::guide::aim_infinite(v, s, {0.0f, 0.6f, -0.8f}, scene, scene_radius);
            ASSERT_GE(csk::length(a.origin - scene), scene_radius * (1.0f - 1e-5f));
            double const ps = static_cast<double>(a.power_scale);
            sum_inf += ps;
            sum2_inf += ps * ps;
            continue;
        }
        csk::guide::Aim const a = csk::guide::aim(v, s, {0.5f, 0.0f, 0.0f});
        csk::guide::Aim const b = csk::guide::aim(v, s, {-3.0f, 7.0f, 2.0f});
        ASSERT_EQ(std::memcmp(&a.dir, &b.dir, sizeof a.dir), 0);
        double const ps = static_cast<double>(a.power_scale);
        sum_local += ps;
        sum2_local += ps * ps;
    }
    EXPECT_TRUE(chi2_test(obs, {n * 1.0 / 8.0, n * 2.0 / 8.0, n * 5.0 / 8.0}));
    EXPECT_TRUE(mean_test(sum_local, sum2_local, n, 2.0 * 4.0 * csk::pi<double>, 3.0));
    EXPECT_TRUE(mean_test(sum_inf, sum2_inf, n, csk::pi<double> * 16.0, 3.0));
}

// Power [Jen96]: lights in proportion to their powers, u_point.x remapped within the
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

    Rng rng(4);
    csk::guide::GuideView const v = g.view();
    double const total = 10.5;
    std::vector<double> obs(5), expected(5), obs_u(16), expected_u(16);
    int const n = 200000;
    for (int i = 0; i < n; ++i) {
        csk::Vec2f const up = rng.u2(), ud = rng.u2();
        csk::guide::Sample const s = csk::guide::sample(v, 0, up, ud);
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

// Credits are fixed point, so the order they land in, and their threads, do not matter.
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
    std::vector<uint64_t> fixed(n), first(n), second(n);
    for (auto& f : fixed)
        f = csk::guide::quantize(rng.u());

    for (Credit const& c : credits)
        csk::guide::credit(a.feedback(), c.c, c.id, c.w);
    ASSERT_TRUE(a.add_feedback(Channel::Surface, fixed.data(), n));

    std::shuffle(credits.begin(), credits.end(), rng.g);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (size_t i = t; i < credits.size(); i += 4)
                csk::guide::credit(b.feedback(), credits[i].c, credits[i].id, credits[i].w);
        });
    for (auto& t : threads)
        t.join();
    // The device's credits in two parts, the second first.
    for (uint32_t i = 0; i < n; ++i)
        (i % 3 ? first : second)[i] = fixed[i];
    ASSERT_TRUE(b.add_feedback(Channel::Surface, second.data(), n));
    ASSERT_TRUE(b.add_feedback(Channel::Surface, first.data(), n));

    expect_same_state(get(a), get(b));
    ASSERT_TRUE(a.update(1));
    ASSERT_TRUE(b.update(1));
    expect_same_state(get(a), get(b));
}

// A device's credits may be added from any thread (causticskit.h:471-476): eight threads adding to
// one guide at once leave the serial adds' table, bit for bit.
TEST(Guide, FeedbackFromAnyThread) {
    Rng rng(13);
    Scene const sc = scene(rng, 2, 3);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(sc.desc()));
    ASSERT_TRUE(b.build(sc.desc()));
    uint32_t const n = a.feedback().n;
    int const rounds = 50;
    std::vector<std::vector<uint64_t>> fixed(8, std::vector<uint64_t>(n));
    for (auto& f : fixed)
        for (auto& x : f)
            x = csk::guide::quantize(100.0f * rng.u() * rng.u());

    for (int k = 0; k < rounds; ++k)
        for (auto const& f : fixed)
            for (Channel c : {Channel::Surface, Channel::Beam})
                ASSERT_TRUE(a.add_feedback(c, f.data(), n));
    std::vector<std::thread> threads;
    for (size_t t = 0; t < fixed.size(); ++t)
        threads.emplace_back([&, t] {
            for (int k = 0; k < rounds; ++k)
                for (Channel c : {Channel::Beam, Channel::Surface})
                    EXPECT_TRUE(b.add_feedback(c, fixed[t].data(), n));
        });
    for (auto& t : threads)
        t.join();

    expect_same_state(get(a), get(b));
    ASSERT_TRUE(a.update(1));
    ASSERT_TRUE(b.update(1));
    expect_same_state(get(a), get(b));
}

// One credit saturates at 1e6 in 2^24 fixed point. A cell's sum stops at 2^64 - 1, about
// 1.1e6 maximal credits, where mr-sanders' wraps (PLAN.md 6), so this test has no mr-sanders
// reference; MatchesMrsBitForBit holds the parity below it. A thread's credits and a device's
// commute even there. A device's table adds the same as uint64_t or as CUDA's unsigned long
// long, another type on LP64, through a const guide.
TEST(Guide, CreditsAndSumsSaturate) {
    uint64_t constexpr top = std::numeric_limits<uint64_t>::max();
    uint64_t constexpr one = 16777216, max_credit = 1000000 * one;
    float constexpr inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(csk::guide::quantize(1.0f), one);
    EXPECT_EQ(csk::guide::quantize(1e6f), max_credit);
    EXPECT_EQ(csk::guide::quantize(std::nextafter(1e6f, inf)), max_credit);
    EXPECT_EQ(csk::guide::quantize(3e38f), max_credit);
    EXPECT_EQ(csk::guide::quantize(inf), max_credit);
    EXPECT_EQ(csk::guide::quantize(std::numeric_limits<float>::quiet_NaN()), 0u);
    EXPECT_EQ(csk::guide::quantize(-1.0f), 0u);
    EXPECT_EQ(csk::guide::quantize(0.0f), 0u);
    EXPECT_EQ(csk::guide::quantize(std::numeric_limits<float>::denorm_min()), 0u);
    EXPECT_EQ(top / max_credit, 1099511u);

    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 1.0f}};
    std::vector<float> const w{1.0f, 2.0f};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 0)));
    ASSERT_TRUE(b.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 0)));
    uint32_t const n = 2 * mrs::kGuideCells;
    ASSERT_EQ(a.feedback().n, n);
    std::vector<uint64_t> f(n);
    f[0] = top - 5;
    f[1] = uint64_t{1} << 40;
    f[300] = top;
    std::vector<unsigned long long> const ull(f.begin(), f.end());
    struct Credit {
        uint32_t id;
        float w;
    };
    std::vector<Credit> const credits{{0, 1.0f}, {1, 1e6f}, {300, 2e6f}, {300, 0.5f}, {7, 3.0f}};

    // a: the device's credits first, as uint64_t; b: the threads', then unsigned long long.
    for (Channel c : {Channel::Surface, Channel::Beam}) {
        ASSERT_TRUE(a.add_feedback(c, f.data(), n));
        for (Credit const& k : credits) {
            csk::guide::credit(a.feedback(), c, k.id, k.w);
            csk::guide::credit(b.feedback(), c, k.id, k.w);
        }
        ASSERT_TRUE(std::as_const(b).add_feedback(c, ull.data(), n));
    }
    CSKGuideData const d = get(a);
    for (uint64_t const* fb : {d.feedback_surface, d.feedback_beam}) {
        EXPECT_EQ(fb[0], top);
        EXPECT_EQ(fb[1], (uint64_t{1} << 40) + max_credit);
        EXPECT_EQ(fb[300], top);
        EXPECT_EQ(fb[7], 3 * one);
    }
    expect_same_state(get(a), get(b));
    ASSERT_TRUE(a.update(1));
    ASSERT_TRUE(b.update(1));
    expect_same_state(get(a), get(b));
    // The stopped cells stay the brightest of their pairs.
    CSKGuideData const u = get(a);
    for (uint32_t i = 0; i < n; ++i) {
        if (i != 0 && i != 300) {
            EXPECT_LT(u.table_func[i], u.table_func[i < mrs::kGuideCells ? 0 : 300]) << i;
        }
    }
}

// The table after a build is the priors, which a reset returns to; update and reset
// forget the credits they fold and invalidate views.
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

// A device's credits come one per cell of a Pairs guide: any other count, or another kind
// of guide, is refused and adds nothing.
TEST(Guide, FeedbackIsOneCreditPerCell) {
    Rng rng(12);
    Scene const sc = scene(rng, 2, 2);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev), h(dev);
    ASSERT_TRUE(g.build(sc.desc(4)));
    ASSERT_TRUE(h.build(sc.desc(4)));
    uint32_t const n = get(g).n_feedback;
    std::vector<uint64_t> const fixed(n + 1, csk::guide::quantize(1.0f));
    for (uint32_t m : {0u, 3u, n - 1, n + 1}) {
        EXPECT_FALSE(g.add_feedback(Channel::Surface, fixed.data(), m));
        EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    expect_same_state(get(g), get(h));
    EXPECT_TRUE(g.add_feedback(Channel::Beam, fixed.data(), n));
    EXPECT_EQ(get(g).feedback_beam[n - 1], fixed[0]);

    csk::Guide power(dev), empty(dev);
    ASSERT_TRUE(power.build(csk::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    for (csk::Guide const* x : {&power, &empty}) {
        EXPECT_FALSE(cskGuideAddFeedback(x->get(), CSK_CHANNEL_SURFACE, fixed.data(), 0));
        EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_OPERATION);
    }
    EXPECT_GE(dev.stat("guide.build_seconds"), 0.0);
    double v = -1.0;
    csk::Device fresh(csk::DeviceDesc::defaults());
    EXPECT_TRUE(cskDeviceGetStat(fresh.get(), "guide.build_seconds", &v));
    EXPECT_EQ(v, 0.0);
}

// What store writes, load restores bit for bit, so learning continues as it would have;
// anything else is refused and changes nothing.
TEST(Guide, StoreAndLoad) {
    Rng rng(7);
    Scene const sc = scene(rng, 2, 3);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(sc.desc(8)));
    ASSERT_TRUE(b.build(sc.desc(8)));
    credit_some(rng, a.feedback());
    ASSERT_TRUE(a.update(1));
    credit_some(rng, a.feedback()); // not folded yet

    std::vector<uint8_t> const blob = a.store();
    constexpr int at_cells = 24 + 6 * 12; // after the header and the pairs' ids
    ASSERT_EQ(blob.size(), size_t{at_cells} + 6 * 64 * 36);
    uint8_t small[16] = {};
    EXPECT_EQ(cskGuideStore(a.get(), small, sizeof small), blob.size());
    EXPECT_EQ(std::count(small, small + 16, 0), 16);

    uint32_t const gen = get(b).generation;
    ASSERT_TRUE(b.load(blob));
    EXPECT_GT(get(b).generation, gen);
    expect_same_state(get(a), get(b));
    ASSERT_TRUE(a.update(2));
    ASSERT_TRUE(b.update(2));
    expect_same_state(get(a), get(b));

    // The whole learned state, and the generation, stay as they were.
    credit_some(rng, b.feedback());
    std::vector<uint8_t> const before = b.store();
    uint32_t const gen_before = get(b).generation;
    auto const refused = [&](std::vector<uint8_t> const& bytes, CSKError code) {
        EXPECT_FALSE(b.load(bytes));
        EXPECT_EQ(dev.error(), code);
        EXPECT_EQ(b.store(), before);
        EXPECT_EQ(get(b).generation, gen_before);
    };
    auto const changed = [&](size_t at, auto value) {
        std::vector<uint8_t> c = blob;
        std::memcpy(c.data() + at, &value, sizeof value);
        return c;
    };
    refused(changed(0, uint32_t{0}), CSK_ERROR_INVALID_ARGUMENT);  // magic
    refused(changed(4, uint32_t{2}), CSK_ERROR_INVALID_ARGUMENT);  // version 2, without ids
    refused(changed(8, uint32_t{0}), CSK_ERROR_INVALID_ARGUMENT);  // kind
    refused(changed(12, uint32_t{5}), CSK_ERROR_INVALID_ARGUMENT); // pairs
    refused(changed(16, uint32_t{4}), CSK_ERROR_INVALID_ARGUMENT); // cells
    refused(changed(20, uint32_t{3}), CSK_ERROR_INVALID_ARGUMENT); // emitters
    refused(changed(24 + 12 * 3, uint32_t{12}), CSK_ERROR_INVALID_ARGUMENT);      // a light
    refused(changed(24 + 12 * 3 + 4, uint32_t{103}), CSK_ERROR_INVALID_ARGUMENT); // a caster
    refused(changed(24 + 8, uint32_t{0}), CSK_ERROR_INVALID_ARGUMENT);            // a flag
    refused({blob.begin(), blob.end() - 1}, CSK_ERROR_INVALID_ARGUMENT);
    refused({blob.begin(), blob.begin() + 10}, CSK_ERROR_INVALID_ARGUMENT);
    std::vector<uint8_t> longer = blob;
    longer.push_back(0);
    refused(longer, CSK_ERROR_INVALID_ARGUMENT);
    refused(changed(at_cells + 4 * 7, std::numeric_limits<float>::quiet_NaN()),
            CSK_ERROR_INVALID_ARGUMENT);
    refused(changed(at_cells + 4 * 384 + 8 * 3, -1.0), CSK_ERROR_INVALID_ARGUMENT);
    // A cell without mass loads, as a late update can leave one (PairsWithoutMassAreLeftOut);
    // a table without any does not.
    csk::Guide c(dev);
    ASSERT_TRUE(c.build(sc.desc(8)));
    EXPECT_TRUE(c.load(changed(at_cells, 0.0f)));
    std::vector<uint8_t> zero = blob;
    std::fill(zero.begin() + at_cells, zero.begin() + at_cells + 4 * 384, uint8_t{0});
    refused(zero, CSK_ERROR_INVALID_ARGUMENT);

    // Another desc's: other casters, as many pairs and cells from other lights, or as many
    // lights with other ids.
    csk::Guide other(dev), power(dev);
    Scene const more = scene(rng, 2, 4);
    ASSERT_TRUE(other.build(more.desc(8)));
    refused(other.store(), CSK_ERROR_INVALID_ARGUMENT);
    Scene const transposed = scene(rng, 3, 2);
    ASSERT_TRUE(other.build(transposed.desc(8)));
    ASSERT_EQ(get(other).n_pairs, get(b).n_pairs);
    refused(other.store(), CSK_ERROR_INVALID_ARGUMENT);
    Scene relit = sc;
    relit.emitters[1].light = 12;
    ASSERT_TRUE(other.build(relit.desc(8)));
    refused(other.store(), CSK_ERROR_INVALID_ARGUMENT);
    ASSERT_TRUE(power.build(csk::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    std::vector<uint8_t> const pb = power.store();
    EXPECT_EQ(pb.size(), 24u + 2 * 12);
    refused(pb, CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(power.load(blob));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_TRUE(power.load(pb));
    ASSERT_TRUE(other.build(csk::GuideDesc::power(relit.emitters.data(), 2, sc.weights.data())));
    EXPECT_FALSE(other.load(pb)); // a Power guide for other lights
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);

    csk::Guide empty(dev);
    EXPECT_EQ(cskGuideStore(empty.get(), nullptr, 0), 0u);
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_FALSE(empty.load(blob));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_OPERATION);
}

// A refusal at any of the build's reservations, and at every later one when persistent, or by
// the budget, leaves the guide empty and its bytes returned, Pairs' and Power's; the host then
// falls back to Power (causticskit.h:462-465).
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
    EXPECT_TRUE(csk::guide::sample(t.view(), 0, {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// The image is each cell's density, the one sample() reports for it; over the pairs'
// tiles it integrates to 1.
TEST(Guide, DebugImageIsTheDensity) {
    Rng rng(9);
    Scene const sc = scene(rng, 2, 3);
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(8)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));

    uint32_t w = 0, h = 0;
    ASSERT_TRUE(cskGuideDebugImage(g.get(), nullptr, &w, &h));
    EXPECT_EQ(w, 8u);
    EXPECT_EQ(h, 6u * 8u);
    std::vector<float> const img = g.debug_image(w, h);
    ASSERT_EQ(img.size(), 6u * 64u);
    EXPECT_NEAR(std::accumulate(img.begin(), img.end(), 0.0) / 64.0, 1.0, 1e-5);
    csk::guide::GuideView const v = g.view();
    for (int i = 0; i < 10000; ++i) {
        csk::guide::Sample const s = csk::guide::sample(v, 0, rng.u2(), rng.u2());
        EXPECT_EQ(s.density, img[s.id]);
    }

    csk::Guide power(dev);
    ASSERT_TRUE(power.build(csk::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    EXPECT_TRUE(power.debug_image(w, h).empty());
    EXPECT_EQ(w, 0u);
    EXPECT_EQ(h, 0u);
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
    refused([](Scene&, D& d) { d.emitters = nullptr; });
    refused([](Scene&, D& d) { d.n_casters = 0; });
    refused([](Scene&, D& d) { d.casters = nullptr; });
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
    // Power's density divides by their sum, which must be finite as Pairs' is.
    refused([](Scene& s, D& d) {
        d.kind = CSK_GUIDE_POWER;
        s.weights[0] = s.weights[1] = 3e38f;
    });
}

// A pair without mass is left out, as mr-sanders leaves out the lights NEE never draws,
// so no sample, even at the ends of [0, 1), has density 0.
TEST(Guide, PairsWithoutMassAreLeftOut) {
    float constexpr top = csk::detail::one_minus_epsilon;
    csk::Device dev(csk::DeviceDesc::defaults());
    std::vector<CSKEmitter> const em{{1, 0}, {2, 1}};
    std::vector<CSKCaster> const ca{{5, {0.0f, 0.0f, 1.0f}, 1.0f}};
    auto const expect_mass = [&](csk::Guide const& g) {
        for (float uy : {0.0f, top})
            for (float ux : {0.0f, top}) {
                csk::guide::Sample const s =
                    csk::guide::sample(g.view(), 0, {0.5f, 0.5f}, {ux, uy});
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
    // A tiny weight is kept, its cells with mass before and after learning.
    std::vector<float> const tiny{1e-30f, 1.0f};
    csk::Guide g(dev);
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, tiny.data(), 4)));
    EXPECT_EQ(get(g).n_pairs, 2u);
    expect_mass(g);
    csk::guide::credit(g.feedback(), Channel::Surface, 21, 1.0f);
    ASSERT_TRUE(g.update(1));
    expect_mass(g);
    // GH6-F3, found by fuzz_guide: a late update flushes t u, the tiny pair's prior per cell
    // under FTZ, so its unseen cells lose their mass, and its first row is one without mass;
    // sample() takes the first with mass at u = 0, and the state loads.
    ASSERT_TRUE(g.update(1u << 24));
    CSKGuideData const late = get(g);
    EXPECT_EQ(late.table_func[0], 0.0f);
    expect_mass(g);
    EXPECT_TRUE(g.load(g.store()));
    // The build alone: every cell of the 3e-37 pair is > 0, but its rows' integrals (u / 4)
    // flush, so the marginal's first rows have no mass.
    std::vector<float> const flushed{3e-37f, 1.0f};
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 1, flushed.data(), 4)));
    CSKGuideData const built = get(g);
    EXPECT_EQ(built.n_pairs, 2u);
    EXPECT_GT(built.table_func[0], 0.0f);
    EXPECT_EQ(built.table_row_int[0], 0.0f);
    expect_mass(g);
    EXPECT_TRUE(g.load(g.store()));

    // A light whose weights are all 0 gives mr-sanders' pairs and table without it.
    Rng rng(11);
    Scene sc = scene(rng, 3, 4);
    std::fill(sc.weights.begin() + 4, sc.weights.begin() + 8, 0.0f);
    ASSERT_TRUE(g.build(sc.desc(0)));
    std::vector<CSKEmitter> const drawn{sc.emitters[0], sc.emitters[2]};
    std::vector<float> w(sc.weights.begin(), sc.weights.begin() + 4);
    w.insert(w.end(), sc.weights.begin() + 8, sc.weights.end());
    mrs::CausticGuiding ref;
    ref.build(mrs_emitters(drawn), mrs_casters(sc.casters), w);
    expect_mrs(get(g), ref);

    // Power picks no light without power either.
    std::vector<float> const power{0.0f, 1.0f};
    ASSERT_TRUE(g.build(csk::GuideDesc::power(em.data(), 2, power.data())));
    for (float u : {0.0f, top}) {
        csk::guide::Sample const s = csk::guide::sample(g.view(), 0, {u, 0.5f}, {0.5f, 0.5f});
        EXPECT_EQ(s.light, 2u);
        EXPECT_EQ(s.density, 1.0f);
    }
}

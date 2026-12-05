// The emission guide (src/guiding.cpp): parity with mr-sanders, the core's sampling
// against the table, learning, store and load, and the failure contract.
#include <opencaustics/opencaustics.hpp>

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

OC_NAMESPACE_USE

namespace {

using oc::guide::Channel;
using octest::chi2_test;
using octest::mean_test;

// Uniform in (0, 1), on 2^23 midpoints (exact in float); PairsWithoutMassAreLeftOut tries
// the ends.
struct Rng {
    std::mt19937 g;
    explicit Rng(uint32_t seed) : g(seed) {}
    float u() { return (static_cast<float>(g() >> 9) + 0.5f) * 0x1p-23f; }
    oc::Vec2f u2() {
        float const x = u();
        return {x, u()};
    }
    uint32_t below(size_t n) { return static_cast<uint32_t>(g() % n); }
};

struct Scene {
    std::vector<OCEmitter> emitters;
    std::vector<OCCaster> casters;
    std::vector<float> weights;
    oc::GuideDesc desc(uint32_t res = 16) const {
        return oc::GuideDesc::pairs(emitters.data(), static_cast<uint32_t>(emitters.size()),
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

OCGuideData get(oc::Guide const& g) {
    OCGuideData d{};
    EXPECT_TRUE(ocGuideGetData(g.get(), &d));
    return d;
}

template <class T> bool same(T const* a, T const* b, size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(T)) == 0;
}

// Tables and learned state, bit for bit.
void expect_same_state(OCGuideData const& a, OCGuideData const& b) {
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

void expect_empty(oc::Guide const& g) {
    OCGuideData const d = get(g);
    EXPECT_EQ(d.n_pairs, 0u);
    EXPECT_EQ(d.n_lights, 0u);
    EXPECT_EQ(d.n_feedback, 0u);
    EXPECT_FALSE(oc::guide::sample(g.view(), 0, {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// Credits peaked on a few cells, some over the clamp or not positive, on both channels.
void credit_some(Rng& rng, oc::guide::FeedbackView const& f, mrs::CausticGuiding* ref = nullptr,
                 int n = 3000) {
    for (int i = 0; i < n; ++i) {
        auto const id = static_cast<uint32_t>(std::pow(rng.u(), 3.0f) * static_cast<float>(f.n));
        float const r = rng.u();
        float const w = r < 0.01f ? 2e6f : r < 0.02f ? -1.0f : r < 0.03f ? 0.0f : 3.0f * rng.u();
        bool const beam = rng.u() < 0.3f;
        oc::guide::credit(f, beam ? Channel::Beam : Channel::Surface, id, w);
        if (ref)
            ref->record_visibility(id / mrs::kGuideCells, id % mrs::kGuideCells, w, beam);
    }
}

std::vector<mrs::Emitter> mrs_emitters(std::vector<OCEmitter> const& em) {
    std::vector<mrs::Emitter> r;
    for (auto const& e : em)
        r.push_back({e.light, e.infinite != 0});
    return r;
}

std::vector<mrs::Caster> mrs_casters(std::vector<OCCaster> const& ca) {
    std::vector<mrs::Caster> r;
    for (auto const& c : ca)
        r.push_back({c.id, {c.center[0], c.center[1], c.center[2]}, c.radius});
    return r;
}

// The pairs, the table and the pending credits are mr-sanders', bit for bit.
void expect_mrs(OCGuideData const& d, mrs::CausticGuiding const& ref) {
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
std::vector<double> cell_probabilities(OCGuideData const& d) {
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
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(0))); // 0: mr-sanders' 16

    mrs::CausticGuiding ref;
    ref.build(mrs_emitters(sc.emitters), mrs_casters(sc.casters), sc.weights);
    expect_mrs(get(g), ref);

    for (uint32_t k = 1; k <= 6; ++k) {
        oc::guide::FeedbackView const f = g.feedback();
        credit_some(rng, f, &ref);
        std::vector<uint64_t> fixed(f.n);
        for (int i = 0; i < 200; ++i)
            fixed[rng.below(f.n)] += oc::guide::quantize(5.0f * rng.u());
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
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(8)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));

    OCGuideData const d = get(g);
    oc::guide::GuideView const v = g.view();
    std::vector<double> obs(d.n_feedback), expected = cell_probabilities(d);
    ASSERT_EQ(expected.size(), d.n_feedback);
    int const n = 400000;
    for (int i = 0; i < n; ++i) {
        oc::Vec2f const up = rng.u2(), ud = rng.u2();
        oc::guide::Sample const s = oc::guide::sample(v, static_cast<uint32_t>(i), up, ud);
        ASSERT_LT(s.id, d.n_feedback);
        OCGuidePair const& p = d.pairs[s.id / d.cells];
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
    std::vector<OCEmitter> const em{{1, 0}, {2, 1}};
    std::vector<OCCaster> const ca{{5, {0.5f, -0.25f, 1.0f}, 1.0f}};
    std::vector<float> const w{1.0f, 0.7f};
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    constexpr uint32_t res = 8, bins = 2 * res;
    ASSERT_TRUE(g.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), res)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));
    OCGuideData const d = get(g);
    oc::guide::GuideView const v = g.view();
    std::vector<double> const p = cell_probabilities(d);
    double const p_local = std::accumulate(p.begin(), p.begin() + res * res, 0.0);
    oc::Vec3f const center{0.5f, -0.25f, 1.0f};

    for (oc::Vec3f const light : {oc::Vec3f{2.0f, 1.5f, 3.0f}, oc::Vec3f{0.7f, 0.0f, 1.2f}}) {
        oc::Vec3f const to_c = center - light;
        float const dist = oc::length(to_c);
        oc::Frame const frame(to_c / dist);
        double const sin_max = 1.0 / static_cast<double>(dist);
        double const cone = dist > 1.0f ? 1.0 - std::sqrt(1.0 - sin_max * sin_max) : 2.0;

        std::vector<double> obs(bins * bins + 1); // the last: outside the cone
        double n_local = 0.0, sum_local = 0.0, sum2_local = 0.0, sum_inf = 0.0, sum2_inf = 0.0;
        constexpr int n = 400000;
        for (int i = 0; i < n; ++i) {
            oc::guide::Sample const s = oc::guide::sample(v, 0, rng.u2(), rng.u2());
            ASSERT_TRUE(s);
            if (s.infinite) {
                oc::guide::Aim const a =
                    oc::guide::aim_infinite(v, s, {0.0f, 0.6f, -0.8f}, {0.0f, 0.0f, 0.0f}, 10.0f);
                double const ps = static_cast<double>(a.power_scale);
                sum_inf += ps;
                sum2_inf += ps * ps;
                continue;
            }
            oc::guide::Aim const a = oc::guide::aim(v, s, light);
            double const ps = static_cast<double>(a.power_scale);
            sum_local += ps;
            sum2_local += ps * ps;
            n_local += 1.0;
            oc::Vec3f const l = frame.to_local(a.dir);
            double const ux = (1.0 - static_cast<double>(l.z)) / cone;
            double phi = std::atan2(static_cast<double>(l.y), static_cast<double>(l.x));
            phi = phi < 0.0 ? phi + 2.0 * oc::pi<double> : phi;
            auto const bx = static_cast<size_t>(std::clamp(ux * bins, 0.0, bins - 1e-9));
            auto const by = static_cast<size_t>(
                std::clamp(bins * phi / (2.0 * oc::pi<double>), 0.0, bins - 1e-9));
            obs[ux < -1e-6 || ux > 1.0 + 1e-5 ? bins * bins : by * bins + bx] += 1.0;
        }
        std::vector<double> expected(bins * bins + 1);
        for (size_t b = 0; b < bins * bins; ++b)
            expected[b] = n_local * p[(b / bins / 2) * res + b % bins / 2] / p_local / 4.0;
        EXPECT_TRUE(chi2_test(obs, expected));

        EXPECT_TRUE(mean_test(sum_local, sum2_local, n, 2.0 * oc::pi<double> * cone, 3.0));
        EXPECT_TRUE(mean_test(sum_inf, sum2_inf, n, oc::pi<double>, 3.0));
    }
}

// Power [Jen96]: lights in proportion to their powers, u_point.x remapped within the
// chosen light.
TEST(Guide, PowerPicksLightsByPower) {
    std::vector<OCEmitter> const em{{7, 0}, {8, 0}, {9, 1}, {11, 0}, {12, 0}};
    std::vector<float> const power{1.0f, 0.0f, 3.0f, 6.0f, 0.5f};
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(oc::GuideDesc::power(em.data(), 5, power.data())));
    OCGuideData const d = get(g);
    EXPECT_EQ(d.kind, OC_GUIDE_POWER);
    EXPECT_EQ(d.n_lights, 5u);
    EXPECT_EQ(d.n_feedback, 0u);
    std::vector<float> cdf(6);
    float integral = 0.0f;
    oc::detail::build_cdf_1d(power.data(), 5, cdf.data(), integral);
    EXPECT_TRUE(same(d.power_cdf, cdf.data(), 6));
    EXPECT_TRUE(same(&d.power_int, &integral, 1));

    Rng rng(4);
    oc::guide::GuideView const v = g.view();
    double const total = 10.5;
    std::vector<double> obs(5), expected(5), obs_u(16), expected_u(16);
    int const n = 200000;
    for (int i = 0; i < n; ++i) {
        oc::Vec2f const up = rng.u2(), ud = rng.u2();
        oc::guide::Sample const s = oc::guide::sample(v, 0, up, ud);
        auto const e = static_cast<size_t>(
            std::find_if(em.begin(), em.end(),
                         [&](OCEmitter const& x) { return x.light == s.light; }) -
            em.begin());
        ASSERT_LT(e, 5u);
        EXPECT_NEAR(static_cast<double>(s.density), static_cast<double>(power[e]) / total, 1e-6);
        EXPECT_EQ(s.infinite, em[e].infinite != 0);
        EXPECT_EQ(s.id, oc::kNone);
        EXPECT_EQ(s.target, oc::kNone);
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
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide a(dev), b(dev);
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
        f = oc::guide::quantize(rng.u());

    for (Credit const& c : credits)
        oc::guide::credit(a.feedback(), c.c, c.id, c.w);
    ASSERT_TRUE(a.add_feedback(Channel::Surface, fixed.data(), n));

    std::shuffle(credits.begin(), credits.end(), rng.g);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (size_t i = t; i < credits.size(); i += 4)
                oc::guide::credit(b.feedback(), credits[i].c, credits[i].id, credits[i].w);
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

// A device's credits may be added from any thread (opencaustics.h:452-456): eight threads adding to
// one guide at once leave the serial adds' table, bit for bit.
TEST(Guide, FeedbackFromAnyThread) {
    Rng rng(13);
    Scene const sc = scene(rng, 2, 3);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(sc.desc()));
    ASSERT_TRUE(b.build(sc.desc()));
    uint32_t const n = a.feedback().n;
    int const rounds = 50;
    std::vector<std::vector<uint64_t>> fixed(8, std::vector<uint64_t>(n));
    for (auto& f : fixed)
        for (auto& x : f)
            x = oc::guide::quantize(100.0f * rng.u() * rng.u());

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

// One credit saturates at 1e6 in 2^24 fixed point. A cell's sum wraps at 2^64, about
// 1.1e6 maximal credits, as mr-sanders' does (PLAN.md 6), so a thread's credits and a
// device's commute even there and the table stays mr-sanders'. A device's table adds the
// same as uint64_t or as CUDA's unsigned long long, another type on LP64, through a const
// guide.
TEST(Guide, CreditsSaturateAndSumsWrap) {
    uint64_t constexpr top = std::numeric_limits<uint64_t>::max();
    uint64_t constexpr one = 16777216, max_credit = 1000000 * one;
    float constexpr inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(oc::guide::quantize(1.0f), one);
    EXPECT_EQ(oc::guide::quantize(1e6f), max_credit);
    EXPECT_EQ(oc::guide::quantize(std::nextafter(1e6f, inf)), max_credit);
    EXPECT_EQ(oc::guide::quantize(3e38f), max_credit);
    EXPECT_EQ(oc::guide::quantize(inf), max_credit);
    EXPECT_EQ(oc::guide::quantize(std::numeric_limits<float>::quiet_NaN()), 0u);
    EXPECT_EQ(oc::guide::quantize(-1.0f), 0u);
    EXPECT_EQ(oc::guide::quantize(0.0f), 0u);
    EXPECT_EQ(oc::guide::quantize(std::numeric_limits<float>::denorm_min()), 0u);
    EXPECT_EQ(top / max_credit, 1099511u);

    std::vector<OCEmitter> const em{{1, 0}, {2, 1}};
    std::vector<OCCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 1.0f}};
    std::vector<float> const w{1.0f, 2.0f};
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide a(dev), b(dev);
    mrs::CausticGuiding ref;
    ASSERT_TRUE(a.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 0)));
    ASSERT_TRUE(b.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 0)));
    ref.build(mrs_emitters(em), mrs_casters(ca), w);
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
        bool const beam = c == Channel::Beam;
        ASSERT_TRUE(a.add_feedback(c, f.data(), n));
        for (Credit const& k : credits) {
            oc::guide::credit(a.feedback(), c, k.id, k.w);
            oc::guide::credit(b.feedback(), c, k.id, k.w);
            ref.record_visibility(k.id / mrs::kGuideCells, k.id % mrs::kGuideCells, k.w, beam);
        }
        ASSERT_TRUE(std::as_const(b).add_feedback(c, ull.data(), n));
        ref.add_visibility(std::span<unsigned long long const>(ull), beam);
    }
    OCGuideData const d = get(a);
    for (uint64_t const* fb : {d.feedback_surface, d.feedback_beam}) {
        EXPECT_EQ(fb[0], one - 6);
        EXPECT_EQ(fb[1], (uint64_t{1} << 40) + max_credit);
        EXPECT_EQ(fb[300], max_credit + one / 2 - 1);
        EXPECT_EQ(fb[7], 3 * one);
    }
    expect_same_state(get(a), get(b));
    expect_mrs(get(a), ref);
    ASSERT_TRUE(a.update(1));
    ASSERT_TRUE(b.update(1));
    ref.update_from_feedback(0);
    expect_same_state(get(a), get(b));
    expect_mrs(get(a), ref);
}

// The table after a build is the priors, which a reset returns to; update and reset
// forget the credits they fold and invalidate views.
TEST(Guide, ResetReturnsToThePriors) {
    Rng rng(6);
    Scene const sc = scene(rng, 2, 2);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev), h(dev);
    ASSERT_TRUE(g.build(sc.desc(4)));
    ASSERT_TRUE(h.build(sc.desc(4)));
    OCGuideData d = get(g);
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
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
}

// A device's credits come one per cell of a Pairs guide: any other count, or another kind
// of guide, is refused and adds nothing.
TEST(Guide, FeedbackIsOneCreditPerCell) {
    Rng rng(12);
    Scene const sc = scene(rng, 2, 2);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev), h(dev);
    ASSERT_TRUE(g.build(sc.desc(4)));
    ASSERT_TRUE(h.build(sc.desc(4)));
    uint32_t const n = get(g).n_feedback;
    std::vector<uint64_t> const fixed(n + 1, oc::guide::quantize(1.0f));
    for (uint32_t m : {0u, 3u, n - 1, n + 1}) {
        EXPECT_FALSE(g.add_feedback(Channel::Surface, fixed.data(), m));
        EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
    }
    expect_same_state(get(g), get(h));
    EXPECT_TRUE(g.add_feedback(Channel::Beam, fixed.data(), n));
    EXPECT_EQ(get(g).feedback_beam[n - 1], fixed[0]);

    oc::Guide power(dev), empty(dev);
    ASSERT_TRUE(power.build(oc::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    for (oc::Guide const* x : {&power, &empty}) {
        EXPECT_FALSE(ocGuideAddFeedback(x->get(), OC_CHANNEL_SURFACE, fixed.data(), 0));
        EXPECT_EQ(dev.error(), OC_ERROR_INVALID_OPERATION);
    }
    EXPECT_GE(dev.stat("guide.build_seconds"), 0.0);
    double v = -1.0;
    oc::Device fresh(oc::DeviceDesc::defaults());
    EXPECT_TRUE(ocDeviceGetStat(fresh.get(), "guide.build_seconds", &v));
    EXPECT_EQ(v, 0.0);
}

// What store writes, load restores bit for bit, so learning continues as it would have;
// anything else is refused and changes nothing.
TEST(Guide, StoreAndLoad) {
    Rng rng(7);
    Scene const sc = scene(rng, 2, 3);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide a(dev), b(dev);
    ASSERT_TRUE(a.build(sc.desc(8)));
    ASSERT_TRUE(b.build(sc.desc(8)));
    credit_some(rng, a.feedback());
    ASSERT_TRUE(a.update(1));
    credit_some(rng, a.feedback()); // not folded yet

    std::vector<uint8_t> const blob = a.store();
    constexpr int at_cells = 24 + 6 * 12; // after the header and the pairs' ids
    ASSERT_EQ(blob.size(), size_t{at_cells} + 6 * 64 * 36);
    uint8_t small[16] = {};
    EXPECT_EQ(ocGuideStore(a.get(), small, sizeof small), blob.size());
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
    auto const refused = [&](std::vector<uint8_t> const& bytes, OCError code) {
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
    refused(changed(0, uint32_t{0}), OC_ERROR_INVALID_ARGUMENT);  // magic
    refused(changed(4, uint32_t{2}), OC_ERROR_INVALID_ARGUMENT);  // version 2, without ids
    refused(changed(8, uint32_t{0}), OC_ERROR_INVALID_ARGUMENT);  // kind
    refused(changed(12, uint32_t{5}), OC_ERROR_INVALID_ARGUMENT); // pairs
    refused(changed(16, uint32_t{4}), OC_ERROR_INVALID_ARGUMENT); // cells
    refused(changed(20, uint32_t{3}), OC_ERROR_INVALID_ARGUMENT); // emitters
    refused(changed(24 + 12 * 3, uint32_t{12}), OC_ERROR_INVALID_ARGUMENT);      // a light
    refused(changed(24 + 12 * 3 + 4, uint32_t{103}), OC_ERROR_INVALID_ARGUMENT); // a caster
    refused(changed(24 + 8, uint32_t{0}), OC_ERROR_INVALID_ARGUMENT);            // a flag
    refused({blob.begin(), blob.end() - 1}, OC_ERROR_INVALID_ARGUMENT);
    refused({blob.begin(), blob.begin() + 10}, OC_ERROR_INVALID_ARGUMENT);
    std::vector<uint8_t> longer = blob;
    longer.push_back(0);
    refused(longer, OC_ERROR_INVALID_ARGUMENT);
    refused(changed(at_cells + 4 * 7, std::numeric_limits<float>::quiet_NaN()),
            OC_ERROR_INVALID_ARGUMENT);
    refused(changed(at_cells + 4 * 384 + 8 * 3, -1.0), OC_ERROR_INVALID_ARGUMENT);
    refused(changed(at_cells, 0.0f), OC_ERROR_INVALID_ARGUMENT); // a cell without mass
    std::vector<uint8_t> zero = blob;
    std::fill(zero.begin() + at_cells, zero.begin() + at_cells + 4 * 384, uint8_t{0});
    refused(zero, OC_ERROR_INVALID_ARGUMENT);

    // Another desc's: other casters, as many pairs and cells from other lights, or as many
    // lights with other ids.
    oc::Guide other(dev), power(dev);
    Scene const more = scene(rng, 2, 4);
    ASSERT_TRUE(other.build(more.desc(8)));
    refused(other.store(), OC_ERROR_INVALID_ARGUMENT);
    Scene const transposed = scene(rng, 3, 2);
    ASSERT_TRUE(other.build(transposed.desc(8)));
    ASSERT_EQ(get(other).n_pairs, get(b).n_pairs);
    refused(other.store(), OC_ERROR_INVALID_ARGUMENT);
    Scene relit = sc;
    relit.emitters[1].light = 12;
    ASSERT_TRUE(other.build(relit.desc(8)));
    refused(other.store(), OC_ERROR_INVALID_ARGUMENT);
    ASSERT_TRUE(power.build(oc::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    std::vector<uint8_t> const pb = power.store();
    EXPECT_EQ(pb.size(), 24u + 2 * 12);
    refused(pb, OC_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(power.load(blob));
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_TRUE(power.load(pb));
    ASSERT_TRUE(other.build(oc::GuideDesc::power(relit.emitters.data(), 2, sc.weights.data())));
    EXPECT_FALSE(other.load(pb)); // a Power guide for other lights
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);

    oc::Guide empty(dev);
    EXPECT_EQ(ocGuideStore(empty.get(), nullptr, 0), 0u);
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_OPERATION);
    EXPECT_FALSE(empty.load(blob));
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_OPERATION);
}

// A refusal at any of the build's reservations, and at every later one when persistent, or by
// the budget, leaves the guide empty and its bytes returned, Pairs' and Power's; the host then
// falls back to Power (opencaustics.h:443-446).
TEST(Guide, RefusedMemoryLeavesItEmpty) {
    Rng rng(8);
    Scene const sc = scene(rng, 3, 3);
    std::vector<float> const powers{1.0f, 2.0f, 3.0f};
    double bytes = 0.0;
    for (bool const persistent : {false, true})
        for (bool const pairs : {true, false}) {
            SCOPED_TRACE(testing::Message()
                         << (pairs ? "Pairs" : "Power") << (persistent ? " persistent" : ""));
            octest::Reservations res(persistent);
            oc::DeviceDesc dd;
            oc::Device dev(res.on(dd));
            oc::Guide g(dev);
            oc::GuideDesc const desc =
                pairs ? sc.desc() : oc::GuideDesc::power(sc.emitters.data(), 3, powers.data());
            ASSERT_TRUE(g.build(desc)); // every build first empties the guide
            int const sites = octest::each_reservation_refusal(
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

    oc::DeviceDesc small;
    small.memory_budget = static_cast<int64_t>(bytes) - 1;
    oc::Device tight(small);
    oc::Guide t(tight);
    EXPECT_FALSE(t.build(sc.desc()));
    EXPECT_EQ(tight.error(), OC_ERROR_OUT_OF_MEMORY);
    expect_empty(t);
    EXPECT_EQ(tight.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(t.build(oc::GuideDesc::power(sc.emitters.data(), 3, powers.data())));
    EXPECT_TRUE(oc::guide::sample(t.view(), 0, {0.5f, 0.5f}, {0.5f, 0.5f}));
}

// The image is each cell's density, the one sample() reports for it; over the pairs'
// tiles it integrates to 1.
TEST(Guide, DebugImageIsTheDensity) {
    Rng rng(9);
    Scene const sc = scene(rng, 2, 3);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(sc.desc(8)));
    credit_some(rng, g.feedback());
    ASSERT_TRUE(g.update(1));

    uint32_t w = 0, h = 0;
    ASSERT_TRUE(ocGuideDebugImage(g.get(), nullptr, &w, &h));
    EXPECT_EQ(w, 8u);
    EXPECT_EQ(h, 6u * 8u);
    std::vector<float> const img = g.debug_image(w, h);
    ASSERT_EQ(img.size(), 6u * 64u);
    EXPECT_NEAR(std::accumulate(img.begin(), img.end(), 0.0) / 64.0, 1.0, 1e-5);
    oc::guide::GuideView const v = g.view();
    for (int i = 0; i < 10000; ++i) {
        oc::guide::Sample const s = oc::guide::sample(v, 0, rng.u2(), rng.u2());
        EXPECT_EQ(s.density, img[s.id]);
    }

    oc::Guide power(dev);
    ASSERT_TRUE(power.build(oc::GuideDesc::power(sc.emitters.data(), 2, sc.weights.data())));
    EXPECT_TRUE(power.debug_image(w, h).empty());
    EXPECT_EQ(w, 0u);
    EXPECT_EQ(h, 0u);
}

// Every refused desc leaves the guide empty.
TEST(Guide, RefusesInvalidDescs) {
    Rng rng(10);
    Scene const sc = scene(rng, 2, 2);
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::Guide g(dev);
    float const nan = std::numeric_limits<float>::quiet_NaN();
    float const inf = std::numeric_limits<float>::infinity();
    auto const refused = [&](auto edit, OCError code = OC_ERROR_INVALID_ARGUMENT) {
        Scene s = sc;
        oc::GuideDesc d = s.desc();
        edit(s, d);
        ASSERT_TRUE(g.build(sc.desc()));
        EXPECT_FALSE(g.build(d));
        EXPECT_EQ(dev.error(), code);
        expect_empty(g);
    };
    using D = oc::GuideDesc;
    D uninitialized = sc.desc();
    uninitialized.size = 0;
    ASSERT_TRUE(g.build(sc.desc()));
    uint32_t const gen = get(g).generation;
    EXPECT_FALSE(g.build(uninitialized));
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
    expect_empty(g);
    EXPECT_GT(get(g).generation, gen);
    ASSERT_TRUE(g.build(sc.desc()));
    EXPECT_FALSE(ocGuideBuild(g.get(), nullptr));
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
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
    refused([](Scene& s, D&) { s.emitters[1].light = oc::kNone; });
    refused([](Scene& s, D&) { s.casters[0].id = oc::kNone; });
    refused([](Scene& s, D&) { s.casters[1].radius = -1.0f; });
    refused([nan](Scene& s, D&) { s.casters[1].center[2] = nan; });
    refused([](Scene&, D& d) { d.tile_res = 1u << 16; }, OC_ERROR_OUT_OF_MEMORY);
    refused([](Scene&, D& d) { d.tile_res = 32768; }, OC_ERROR_OUT_OF_MEMORY);
    refused([](Scene&, D& d) {
        d.kind = OC_GUIDE_POWER;
        d.n_emitters = 0;
    });
    refused([](Scene& s, D& d) {
        d.kind = OC_GUIDE_POWER;
        s.weights[0] = s.weights[1] = 0.0f;
    });
    // Power's density divides by their sum, which must be finite as Pairs' is.
    refused([](Scene& s, D& d) {
        d.kind = OC_GUIDE_POWER;
        s.weights[0] = s.weights[1] = 3e38f;
    });
}

// A pair without mass is left out, as mr-sanders leaves out the lights NEE never draws,
// so no sample, even at the ends of [0, 1), has density 0.
TEST(Guide, PairsWithoutMassAreLeftOut) {
    float constexpr top = oc::detail::one_minus_epsilon;
    oc::Device dev(oc::DeviceDesc::defaults());
    std::vector<OCEmitter> const em{{1, 0}, {2, 1}};
    std::vector<OCCaster> const ca{{5, {0.0f, 0.0f, 1.0f}, 1.0f}};
    auto const expect_mass = [&](oc::Guide const& g) {
        for (float uy : {0.0f, top})
            for (float ux : {0.0f, top}) {
                oc::guide::Sample const s = oc::guide::sample(g.view(), 0, {0.5f, 0.5f}, {ux, uy});
                ASSERT_TRUE(s);
                EXPECT_GT(s.density, 0.0f);
                oc::guide::Aim const a =
                    s.infinite ? oc::guide::aim_infinite(g.view(), s, {0.0f, 0.0f, -1.0f},
                                                         {0.0f, 0.0f, 0.0f}, 10.0f)
                               : oc::guide::aim(g.view(), s, {3.0f, 3.0f, 3.0f});
                EXPECT_TRUE(std::isfinite(a.power_scale));
            }
    };
    // A weight of 0, or one whose share of a cell underflows: only light 2 is left.
    for (float const w0 : {0.0f, 1e-30f}) {
        std::vector<float> const w{w0, w0 > 0.0f ? 1e16f : 1.0f};
        oc::Guide g(dev);
        ASSERT_TRUE(g.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, w.data(), 4)));
        OCGuideData const d = get(g);
        ASSERT_EQ(d.n_pairs, 1u);
        EXPECT_EQ(d.pairs[0].light, 2u);
        EXPECT_EQ(d.pairs[0].prior, 1.0f);
        EXPECT_EQ(d.n_feedback, 16u);
        expect_mass(g);
        oc::guide::credit(g.feedback(), Channel::Surface, 5, 1.0f);
        ASSERT_TRUE(g.update(1));
        expect_mass(g);
    }
    // A tiny weight is kept, its cells with mass before and after learning.
    std::vector<float> const tiny{1e-30f, 1.0f};
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, tiny.data(), 4)));
    EXPECT_EQ(get(g).n_pairs, 2u);
    expect_mass(g);
    oc::guide::credit(g.feedback(), Channel::Surface, 21, 1.0f);
    ASSERT_TRUE(g.update(1));
    expect_mass(g);

    // A light whose weights are all 0 gives mr-sanders' pairs and table without it.
    Rng rng(11);
    Scene sc = scene(rng, 3, 4);
    std::fill(sc.weights.begin() + 4, sc.weights.begin() + 8, 0.0f);
    ASSERT_TRUE(g.build(sc.desc(0)));
    std::vector<OCEmitter> const drawn{sc.emitters[0], sc.emitters[2]};
    std::vector<float> w(sc.weights.begin(), sc.weights.begin() + 4);
    w.insert(w.end(), sc.weights.begin() + 8, sc.weights.end());
    mrs::CausticGuiding ref;
    ref.build(mrs_emitters(drawn), mrs_casters(sc.casters), w);
    expect_mrs(get(g), ref);

    // Power picks no light without power either.
    std::vector<float> const power{0.0f, 1.0f};
    ASSERT_TRUE(g.build(oc::GuideDesc::power(em.data(), 2, power.data())));
    for (float u : {0.0f, top}) {
        oc::guide::Sample const s = oc::guide::sample(g.view(), 0, {u, 0.5f}, {0.5f, 0.5f});
        EXPECT_EQ(s.light, 2u);
        EXPECT_EQ(s.density, 1.0f);
    }
}

// GH6-F3, found by fuzz_guide: t = 1 / (pass + 1) times a tiny pair's prior per cell flushes
// to 0 under FTZ, so a late update leaves that pair's unseen cells without mass, which
// sample() picks at u = 0 (PairsWithoutMassAreLeftOut) and ocGuideLoad refuses in the
// guide's own state (opencaustics.h:460-466).
TEST(Guide, DISABLED_GH6F3_LateUpdatesKeepTheMass) {
    oc::Device dev(oc::DeviceDesc::defaults());
    std::vector<OCEmitter> const em{{1, 0}, {2, 1}};
    std::vector<OCCaster> const ca{{5, {0.0f, 0.0f, 1.0f}, 1.0f}};
    std::vector<float> const tiny{1e-30f, 1.0f};
    oc::Guide g(dev);
    ASSERT_TRUE(g.build(oc::GuideDesc::pairs(em.data(), 2, ca.data(), 1, tiny.data(), 4)));
    oc::guide::credit(g.feedback(), Channel::Surface, 21, 1.0f);
    ASSERT_TRUE(g.update(1u << 24));
    OCGuideData const d = get(g);
    for (uint32_t i = 0; i < d.n_feedback; ++i)
        EXPECT_GT(d.table_func[i], 0.0f) << i;
    EXPECT_GT(oc::guide::sample(g.view(), 0, {0.5f, 0.5f}, {0.0f, 0.0f}).density, 0.0f);
    EXPECT_TRUE(g.load(g.store()));
}

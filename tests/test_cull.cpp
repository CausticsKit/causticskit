// Tests of photon culling (cull.h): conservative against brute force, the same pairs through a
// photon map, order-free marks from any threads, and the C API.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "support.h"

CSK_NAMESPACE_USE

namespace {

float const kInf = std::numeric_limits<float>::infinity();
float const kNan = std::numeric_limits<float>::quiet_NaN();
float const kR0 = 0.02f; // the mask's radius, like the initial radius of SPPM

struct Ball {
    csk::Vec3f x;
    float r;
};

// Visible points as in SPPM: on a floor, on a wall and in space. Most have the initial radius, a
// third are smaller, a few are wider than the mask's radius, and a few are 0.
std::vector<Ball> visible_points(uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<Ball> b(n);
    for (uint32_t i = 0; i < n; ++i) {
        float const s = u(rng), t = u(rng);
        b[i].x = i % 3 == 0   ? csk::Vec3f{s, t, 0.0f}
                 : i % 3 == 1 ? csk::Vec3f{0.0f, s, t}
                              : csk::Vec3f{s, t, u(rng)};
        float const k = u(rng);
        b[i].r = k < 0.6f    ? kR0
                 : k < 0.9f  ? kR0 * std::exp2(-7.0f * u(rng))
                 : k < 0.98f ? kR0 * (1.0f + 2.0f * u(rng))
                             : 0.0f;
    }
    return b;
}

// True if a lookup at b.x with radius b.r finds a photon at q: the test of csk::gather.
bool inside(Ball const& b, csk::Vec3f q) {
    return csk::length_squared(q - b.x) < b.r * b.r;
}

// Photons over a box wider than that of the points: on the planes, in space, just inside the
// balls, and one ulp inside each face of a ball's box, where the rounding of cells is tightest.
std::vector<csk::Vec3f> photons(std::vector<Ball> const& balls, uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-0.5f, 1.5f), s(0.98f, 1.0f);
    std::vector<csk::Vec3f> p;
    while (p.size() < n) {
        uint32_t const i = static_cast<uint32_t>(p.size());
        if (i % 3 == 0) {
            p.push_back(i % 2 ? csk::Vec3f{u(rng), u(rng), 0.0f}
                              : csk::Vec3f{0.0f, u(rng), u(rng)});
        } else if (i % 3 == 1) {
            p.push_back({u(rng), u(rng), u(rng)});
        } else {
            Ball const& b = balls[rng() % balls.size()];
            csk::Vec3f d{u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f};
            float const len = csk::length(d);
            if (!(len > 0.0f))
                continue;
            csk::Vec3f const q = b.x + d * (b.r * s(rng) / len);
            if (inside(b, q))
                p.push_back(q);
        }
    }
    for (Ball const& b : balls)
        for (int a = 0; a < 3; ++a)
            for (float const sign : {-1.0f, 1.0f}) {
                csk::Vec3f q = b.x;
                q[a] = std::nextafter(b.x[a] + sign * b.r, b.x[a]);
                if (inside(b, q))
                    p.push_back(q);
            }
    return p;
}

// Marks the balls from `threads` threads, each taking every threads-th ball.
void mark(csk::CullMaskView const& v, std::vector<Ball> const& balls, uint32_t threads) {
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < threads; ++t)
        ts.emplace_back([&, t] {
            for (std::size_t i = t; i < balls.size(); i += threads)
                v.mark(balls[i].x, balls[i].r);
        });
    for (auto& t : ts)
        t.join();
}

std::vector<uint32_t> bits(csk::CullMaskView const& v) {
    return {v.bits, v.bits + csk::detail::kCullCells / 32};
}

} // namespace

// Every photon that a lookup of a marked ball finds is kept, for radii from 0 to three times
// the mask's radius. Fewer than a quarter of the other photons are kept.
TEST(CullMask, KeepsEveryPhotonALookupFinds) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::CullMask const mask(dev, kR0);
    ASSERT_TRUE(mask);
    csk::CullMaskView const v = mask.view();
    std::vector<Ball> const balls = visible_points(1500, 41);
    mark(v, balls, 8);
    std::vector<csk::Vec3f> const ps = photons(balls, 90000, 42);
    uint32_t needed = 0, kept = 0;
    for (csk::Vec3f const& q : ps) {
        bool const in =
            std::any_of(balls.begin(), balls.end(), [&](Ball const& b) { return inside(b, q); });
        bool const k = v.keeps(q);
        needed += in;
        kept += k;
        ASSERT_TRUE(k || !in) << q.x << ' ' << q.y << ' ' << q.z;
    }
    double const fp = double(kept - needed) / double(ps.size() - needed);
    uint64_t set = 0;
    for (uint32_t w : bits(v))
        set += static_cast<uint64_t>(std::popcount(w));
    std::printf("[ cull     ] %u photons, %u within a ball, %u kept: %.1f%% of the rest kept; "
                "%.3f%% of the cells marked\n",
                uint32_t(ps.size()), needed, kept, 100.0 * fp,
                100.0 * double(set) / double(csk::detail::kCullCells));
    EXPECT_GT(needed, ps.size() / 3);
    EXPECT_LT(fp, 0.25);
}

// A photon map built from the kept photons finds the same pairs as a map of all photons, when
// the radius does not depend on the stored set. Not for Knn: the radii of kept photons grow as
// their culled neighbours go.
TEST(CullMask, StoredPhotonsFindTheSamePairs) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::CullMask const mask(dev, kR0);
    csk::CullMaskView const v = mask.view();
    std::vector<Ball> const balls = visible_points(1500, 43);
    mark(v, balls, 4);
    std::vector<csk::Vec3f> const ps = photons(balls, 60000, 44);
    auto const found = [](csk::PhotonMap const& m, Ball const& b) {
        csk::PhotonMapView<uint32_t> const view = m.view<uint32_t>();
        std::vector<uint32_t> f;
        csk::gather(view, csk::Query{b.x, 0.0f, b.r}, csk::Kernel::Uniform,
                    [&](uint32_t i, float) { f.push_back(view[i]); });
        std::sort(f.begin(), f.end());
        return f;
    };
    for (csk::Radius const& radius : {csk::Radius::per_query(), csk::Radius()}) {
        bool const knn = radius.desc.policy == CSK_RADIUS_KNN;
        SCOPED_TRACE(knn ? "knn" : "per_query");
        csk::PhotonMap all(dev), culled(dev);
        for (bool cull : {false, true}) {
            csk::PhotonDeposits<uint32_t> pass(dev);
            {
                auto block = pass.block(0);
                for (uint32_t i = 0; i < ps.size(); ++i)
                    if (!cull || v.keeps(ps[i]))
                        block.push({ps[i]}, i);
            }
            ASSERT_TRUE((cull ? culled : all).build(pass, radius));
        }
        EXPECT_LT(culled.size(), all.size() * 3 / 4);
        uint64_t pairs = 0, differ = 0;
        for (Ball const& b : balls) {
            std::vector<uint32_t> const want = found(all, b);
            if (knn)
                differ += found(culled, b) != want;
            else
                ASSERT_EQ(found(culled, b), want);
            pairs += want.size();
        }
        EXPECT_GT(pairs, 0u);
        EXPECT_EQ(differ > 0, knn);
    }
}

// Marks only set bits, so marking twice, in another order or from many threads gives the same
// mask. clear unmarks.
TEST(CullMask, MarksAreIdempotentAndOrderFree) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::CullMask mask(dev, kR0);
    csk::CullMaskView const v = mask.view();
    std::vector<Ball> balls = visible_points(4000, 45);
    mark(v, balls, 1);
    std::vector<uint32_t> const once = bits(v);
    EXPECT_GT(std::count_if(once.begin(), once.end(), [](uint32_t w) { return w != 0; }), 0);

    std::reverse(balls.begin(), balls.end());
    mark(v, balls, 1);
    EXPECT_EQ(bits(v), once);
    ASSERT_TRUE(mask.clear());
    EXPECT_EQ(bits(v), std::vector<uint32_t>(once.size(), 0u));
    balls.insert(balls.end(), balls.begin(), balls.end()); // each twice, concurrently
    mark(v, balls, 16);
    EXPECT_EQ(bits(v), once);
}

// A ball no wider than the mask's radius marks at most 8 cells, a wider ball every cell its box
// overlaps, an infinite, NaN or negative radius every cell, and radius 0 the cell of its centre.
// A default view keeps everything and marks nothing.
TEST(CullMask, WideAndDegenerateBalls) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::CullMask mask(dev, kR0);
    csk::CullMaskView const v = mask.view();
    auto const marked = [&] {
        uint32_t n = 0;
        for (uint32_t w : bits(v))
            n += static_cast<uint32_t>(std::popcount(w));
        return n;
    };
    csk::Vec3f const x{0.3f, 0.7f, 0.1f};
    v.mark(x, kR0);
    EXPECT_LE(marked(), 8u);
    mask.clear();
    v.mark(x, 3.0f * kR0); // at most 4 cells per axis
    EXPECT_LE(marked(), 64u);
    EXPECT_GT(marked(), 8u);
    for (int i = -1; i <= 1; i += 2)
        for (int j = -1; j <= 1; j += 2)
            for (int k = -1; k <= 1; k += 2) {
                float const e = 3.0f * kR0 * 0.57f; // inside the ball, near a corner of its box
                EXPECT_TRUE(v.keeps(x + csk::Vec3f{float(i) * e, float(j) * e, float(k) * e}));
            }
    for (float r : {kInf, kNan, -kR0}) {
        mask.clear();
        v.mark(x, r);
        EXPECT_EQ(marked(), csk::detail::kCullCells) << r;
    }
    mask.clear();
    v.mark(x, 0.0f);
    EXPECT_EQ(marked(), 1u);
    EXPECT_TRUE(v.keeps(x));

    csk::CullMaskView const none;
    none.mark(x, kR0);
    EXPECT_TRUE(none.keeps({kNan, 1e30f, -kInf}));
    EXPECT_TRUE(csk::CullMask().view().keeps(x));
}

// The C API: the view's data, refused radii, clear, and the bits counted in the memory budget.
TEST(CullMask, CApiAndBudget) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    for (float r : {0.0f, -1.0f, kNan, kInf, 1e-45f}) {
        EXPECT_EQ(cskNewCullMask(dev.get(), r), nullptr) << r;
        EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT) << r;
    }
    {
        csk::CullMask mask(dev, kR0);
        EXPECT_EQ(dev.stat("memory.bytes"), double(csk::detail::kCullCells / 8));
        csk::CullMaskView const v = mask.view();
        CSKCullMaskData d{};
        ASSERT_TRUE(cskCullMaskGetData(mask.get(), &d));
        EXPECT_EQ(d.bits, v.bits);
        EXPECT_EQ(d.inv_cell, 0.5f / kR0);
        csk::Vec3f const a{0.25f, 0.5f, 0.75f};
        EXPECT_FALSE(v.keeps(a));
        v.mark(a, kR0);
        EXPECT_TRUE(v.keeps(a));
        EXPECT_TRUE(cskCullMaskClear(mask.get()));
        EXPECT_FALSE(v.keeps(a));
    }
    EXPECT_EQ(dev.stat("memory.bytes"), 0.0);
    EXPECT_FALSE(cskCullMaskClear(nullptr));

    csk::DeviceDesc dd;
    dd.memory_budget = csk::detail::kCullCells / 8 - 1;
    csk::Device const small(dd);
    EXPECT_FALSE(csk::CullMask(small, kR0));
    EXPECT_EQ(small.error(), CSK_ERROR_OUT_OF_MEMORY);
}

// A refusal of the bits by the host's memory callback fails the creation of the mask.
TEST(CullMask, RefusedReservation) {
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(persistent ? "persistent" : "transient");
        csktest::Reservations res(persistent);
        csk::DeviceDesc dd;
        csk::Device const dev(res.on(dd));
        csk::CullMask mask;
        int const sites = csktest::each_reservation_refusal(
            dev.get(), res,
            [&] {
                mask = csk::CullMask(dev, kR0);
                return bool(mask);
            },
            [](bool ok) { EXPECT_FALSE(ok); });
        EXPECT_EQ(sites, 1);
        EXPECT_TRUE(res.reached("cull mask"));
    }
}

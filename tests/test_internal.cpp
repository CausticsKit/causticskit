// Tests of runtime internals: the device's tasks, errors and memory accounting, the leaves of
// the tree, and ties in the time widths.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "device.h"
#include "fp_env.h"
#include "knn.h"
#include "support.h"
#include "tree.h"

CSK_NAMESPACE_USE

namespace {

CSKDeviceDesc desc(bool dispatcher) {
    CSKDeviceDesc d;
    cskDeviceDescInit(&d);
    if (dispatcher)
        d.dispatch = csktest::threads_dispatch;
    return d;
}

bool flushes_denormals() {
    volatile float tiny = std::numeric_limits<float>::min();
    return tiny * 0.5f == 0.0f;
}

} // namespace

class Tasks : public ::testing::TestWithParam<bool> {};

TEST_P(Tasks, RunEveryIndexWithFtz) {
    CSKDeviceImpl d(desc(GetParam()));
    std::vector<std::atomic<int>> seen(64);
    std::atomic<int> ftz{0};
    d.parallel_for(64, [&](uint32_t i) {
        seen[i]++;
        ftz += flushes_denormals();
    });
    for (auto& s : seen)
        EXPECT_EQ(s.load(), 1);
    EXPECT_EQ(ftz.load(), 64);
    EXPECT_FALSE(flushes_denormals()); // the caller's FP mode is untouched
}

TEST_P(Tasks, RethrowOnTheCaller) {
    CSKDeviceImpl d(desc(GetParam()));
    EXPECT_THROW(d.parallel_for(16,
                                [](uint32_t i) {
                                    if (i == 3)
                                        throw csk::detail::Failure(CSK_ERROR_CAPACITY, "full");
                                }),
                 csk::detail::Failure);
}

INSTANTIATE_TEST_SUITE_P(Device, Tasks, ::testing::Values(false, true));

TEST(Device, ErrorsArePerThread) {
    CSKDeviceImpl d(desc(false));
    d.record(CSK_ERROR_CAPACITY, "first");
    d.record(CSK_ERROR_UNKNOWN, "second"); // the first is kept
    std::thread([&] {
        char const* m = nullptr;
        EXPECT_EQ(d.take_error(&m), CSK_ERROR_NONE);
        EXPECT_STREQ(m, "");
    }).join();
    char const* m = nullptr;
    EXPECT_EQ(d.take_error(&m), CSK_ERROR_CAPACITY);
    EXPECT_STREQ(m, "first");
    EXPECT_EQ(d.take_error(nullptr), CSK_ERROR_NONE);
}

TEST(Device, Budget) {
    CSKDeviceDesc dd = desc(false);
    dd.memory_budget = 100;
    CSKDeviceImpl d(dd);
    d.reserve(60, "a");
    EXPECT_THROW(d.reserve(60, "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 60);
    EXPECT_THROW(d.reserve(std::numeric_limits<int64_t>::max(), "c"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 60);
    d.set_budget(50); // below what is held: nothing more can be reserved
    EXPECT_THROW(d.reserve(1, "d"), csk::detail::Failure);
    d.set_budget(0);
    d.reserve(60, "e");
    EXPECT_EQ(d.bytes(), 120);
    d.release(120);
    EXPECT_EQ(d.bytes(), 0);
}

TEST(Device, MonitorRefuses) {
    CSKDeviceDesc dd = desc(false);
    dd.memory = [](void*, int64_t bytes, bool) { return bytes < 10; };
    CSKDeviceImpl d(dd);
    d.reserve(5, "a");
    EXPECT_THROW(d.reserve(20, "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 5);
}

TEST(Device, OverflowWithoutBudget) {
    CSKDeviceDesc dd = desc(false);
    dd.memory_budget = 0;
    CSKDeviceImpl d(dd);
    d.reserve(10, "a");
    EXPECT_THROW(d.reserve(std::numeric_limits<int64_t>::max(), "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 10);
}

// A thread that exits with an unread error does not pass it on to a later thread, which
// may get the same std::thread::id.
TEST(Device, ErrorsDieWithTheirThread) {
    CSKDeviceImpl d(desc(false));
    std::thread([&] { d.record(CSK_ERROR_CAPACITY, "unread"); }).join();
    std::atomic<int> seen{-1};
    std::thread([&] { seen = d.take_error(nullptr); }).join();
    EXPECT_EQ(seen.load(), CSK_ERROR_NONE);
}

// A thread_local object of the host may read errors as its thread exits, when thread-local
// state of the library could already be destroyed.
TEST(Device, ErrorsReadDuringThreadExit) {
    CSKDeviceImpl d(desc(false));
    std::atomic<int> seen{-1};
    std::thread([&] {
        struct Ctx {
            CSKDeviceImpl* d;
            std::atomic<int>* seen;
            ~Ctx() { *seen = d->take_error(nullptr); }
        };
        thread_local Ctx ctx{&d, &seen};
        (void)ctx;
        d.record(CSK_ERROR_CAPACITY, "at exit");
    }).join();
    EXPECT_EQ(seen.load(), CSK_ERROR_CAPACITY);
}

// The leaves are the largest subtrees of the radix tree that fit, checked against a top-down
// split where the codes first differ [Kar12b 3]. A Morton code interleaves the bits of its cell,
// x highest.
TEST(Tree, LeavesAreTheLargestSubtreesThatFit) {
    using namespace csk;
    using namespace csk::detail;
    std::mt19937_64 rng(7);
    for (uint32_t n : {1u, 2u, 25u, 3000u})
        for (uint64_t mask : {~uint64_t{0} >> 1, uint64_t{0x1FF}, uint64_t{0}}) { // ties
            std::vector<uint64_t> code(n);
            for (uint64_t& c : code)
                c = rng() & rng() & mask;
            std::sort(code.begin(), code.end());
            std::vector<uint64_t> parts(n);
            for (uint32_t j = 0; j + 1 < n; ++j)
                parts[j] = parting(code[j] ^ code[j + 1], 0, j);
            Parts const items{parts.data(), n};
            for (uint32_t most : {1u, 5u, kLeaf}) {
                std::vector<bool> starts(n);
                auto const split = [&](auto const& self, uint32_t lo, uint32_t hi) -> void {
                    if (hi - lo <= most) {
                        starts[lo] = true;
                        return;
                    }
                    // Equal codes split by the bits of their indices.
                    auto const key = [&](uint32_t i) {
                        return code[lo] == code[hi - 1] ? uint64_t{i} : code[i];
                    };
                    uint64_t const bit = std::bit_floor(key(lo) ^ key(hi - 1));
                    uint32_t at = lo;
                    while (!(key(at) & bit))
                        ++at;
                    self(self, lo, at);
                    self(self, at, hi);
                };
                split(split, 0, n);
                for (uint32_t i = 0; i < n; ++i)
                    ASSERT_EQ(items.starts_leaf(i, most), starts[i])
                        << n << " " << most << " " << i;
            }
        }
    Morton const morton(Bounds3f{Vec3f(-1.0f), {1.0f, 0.0f, -1.0f}}); // cells of 2^-20
    csktest::Rng cells{3};
    for (int t = 0; t < 1000; ++t) {
        uint32_t const c[3] = {cells.next() >> 11, cells.next() >> 12, 0};
        uint64_t want = 0;
        for (int b = 20; b >= 0; --b)
            for (uint32_t const x : c)
                want = want << 1 | (x >> b & 1);
        ASSERT_EQ(morton({static_cast<float>(c[0]) * 0x1p-20f - 1.0f,
                          static_cast<float>(c[1]) * 0x1p-20f - 1.0f, -1.0f}),
                  want);
    }
    EXPECT_EQ(morton(Vec3f(1.0f)), ~uint64_t{0} >> 1); // the far corner is in the last cell
    EXPECT_EQ(morton(Vec3f(9.0f)), ~uint64_t{0} >> 1); // a point outside is in the nearest cell
    EXPECT_EQ(morton(Vec3f(-9.0f)), 0u);
    float const most = std::numeric_limits<float>::max();
    Morton const widest(Bounds3f{Vec3f(-most), Vec3f(most)}); // the side overflows float
    EXPECT_EQ(widest(Vec3f(-most)), 0u);
    EXPECT_EQ(widest(Vec3f(0.0f)), uint64_t{7} << 60);
    EXPECT_EQ(widest(Vec3f(most)), ~uint64_t{0} >> 1);

    // Positions with the same first code are ordered by their second code (Morton::within) when
    // they are at least 2^-19 of their range apart: a whole cell, then a crowd's box of 10^-3.
    Morton const wide(Bounds3f{Vec3f(-1e7f), Vec3f(1e7f)});
    for (Bounds3f const& crowd :
         {Bounds3f{Vec3f(-1e7f), Vec3f(1e7f)}, Bounds3f{Vec3f(0.0f), Vec3f(1e-3f)}}) {
        float const side = (std::min)(crowd.hi.x, 1.0f / wide.per_unit);
        int tied = 0;
        for (int t = 0; t < 1000; ++t) {
            float const x = cells.u() * side, y = cells.u() * side;
            Vec3f const lo((std::min)(x, y)), hi((std::max)(x, y));
            if (wide(lo) != wide(hi) || hi.x - lo.x < 0x1p-19f * side)
                continue;
            ++tied;
            ASSERT_LT(wide.within(lo, Morton(crowd)), wide.within(hi, Morton(crowd)));
        }
        EXPECT_GT(tied, 400);
    }

    // Neighbours that differ in the first code part above all that tie in it, and neighbours
    // that differ in the second code part above all that tie in both.
    uint64_t const top = uint64_t{1} << 62;
    EXPECT_GT(parting(1, 0, 0), parting(0, 2 * top - 1, 0));
    EXPECT_GT(parting(0, 1, 0), parting(0, 0, kMaxItems - 1));
    EXPECT_GT(parting(top, 0, 0), parting(top - 1, 0, 0));
    EXPECT_GT(parting(0, top, 0), parting(0, top - 1, 0));
}

// Among neighbours tied at the N-th distance, time_width keeps those met first: its widths are
// those of the first N in the full walk order, stably sorted by distance. On this lattice ties
// split at the N-th neighbour, and under the small cap fewer than N or than `kept` are found.
TEST(TimeWidths, KeepTheFirstTiedMet) {
    using namespace csk;
    using namespace csk::detail;
    uint32_t const n = 2000;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    Device const cpu{DeviceDesc()};
    PhotonDeposits<RgbPhoton> pass(cpu, DepositsDesc());
    std::vector<PhotonTime> deposit_times(n);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            Deposit d;
            for (int a = 0; a < 3; ++a)
                d.pos[a] = std::floor(u(rng) * 4.0f) / 4.0f;
            d.host_bits = static_cast<uint16_t>(i);
            b.push(d, RgbPhoton{});
            float const t = i % 2 ? u(rng) : (static_cast<float>(rng() % 8) + 0.5f) / 8.0f;
            deposit_times[i] = {t, i % 3 ? 0.0f : 1.0f};
        }
    }
    PhotonMap map(cpu);
    ASSERT_TRUE(map.build(pass, Radius::knn(8))); // only for its tree
    PhotonMapView<RgbPhoton> m = map.view<RgbPhoton>();
    std::vector<PhotonBall> balls(m.balls, m.balls + n);
    for (uint32_t i = 0; i < n; ++i)
        balls[i].radius = time_as_radius(deposit_times[m.host_bits(i)]);
    m.balls = balls.data();
    FtzScope const ftz;
    uint32_t split = 0;
    for (float const cap2 : {0.5f, 0.04f})
        for (auto const& [N, kept] : {std::pair{33u, 17u}, {65u, 33u}, {201u, 65u}}) {
            std::vector<TimeNeighbour> nb(N);
            std::vector<TimeImage> images(kept);
            for (uint32_t i = 0; i < n; ++i) {
                if (!timed(balls[i]))
                    continue;
                float rN = cap2, r2 = 0.0f, h = 0.0f;
                bool const set =
                    time_width(m, i, N, kept, rN, nb.data(),
                               MaxHeap<TimeImage, uint32_t>{images.data(), kept}, r2, h);
                std::vector<std::pair<float, float>> met; // d2, t
                walk_nearest(
                    m, m.balls[i].pos, [] { return kInfinity; },
                    [&](uint32_t j, float x) {
                        if (timed(balls[j]) && x < cap2)
                            met.push_back({x, balls[j].radius});
                    });
                std::stable_sort(met.begin(), met.end(),
                                 [](auto a, auto b) { return a.first < b.first; });
                split += met.size() > N && met[N - 1].first == met[N].first;
                met.resize(std::min<std::size_t>(met.size(), N));
                ASSERT_EQ(set, met.size() >= kept) << i;
                EXPECT_EQ(rN, met.size() == N ? met.back().first : cap2) << i;
                if (!set)
                    continue;
                std::vector<TimeImage> want;
                float const ti = balls[i].radius;
                for (auto const& [d2, t] : met)
                    for (float const dt : {std::abs(t - ti), t + ti, 2.0f - t - ti})
                        want.push_back({dt, d2});
                std::sort(want.begin(), want.end());
                want.resize(kept);
                float w2 = 0.0f;
                for (TimeImage const c : want)
                    w2 = std::max(w2, c.d2);
                EXPECT_EQ(std::bit_cast<uint32_t>(r2), std::bit_cast<uint32_t>(w2)) << i;
                EXPECT_EQ(std::bit_cast<uint32_t>(h),
                          std::bit_cast<uint32_t>(std::min(want.back().dt, 1.0f)))
                    << i;
            }
        }
    EXPECT_GT(split, 100u);
}

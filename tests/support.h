// Helpers shared by the CPU and GPU tests: random inputs, host dispatchers, brute-force gathers,
// a tree check, statistical tests and reservation refusal sweeps.
#pragma once

#include <causticskit/beam.h>
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

CSK_NAMESPACE_USE

namespace csktest {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

inline bool same(float a, float b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
}
inline bool same(csk::Vec3f a, csk::Vec3f b) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

// The same stream on every platform: an LCG's top bits.
struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float u() { return static_cast<float>(next() >> 8) * 0x1p-24f; } // [0, 1)
    float in(float a, float b) { return a + (b - a) * u(); }
    float log_in(float e0, float e1) { return std::exp2(in(e0, e1)); }
    csk::Vec3f box(float a, float b) { return {in(a, b), in(a, b), in(a, b)}; }
    csk::Vec3f unit() {
        float const z = in(-1.0f, 1.0f), phi = in(0.0f, csk::two_pi<float>);
        float const r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        return {r * std::cos(phi), r * std::sin(phi), z};
    }
};

// A random beam and a window of a camera ray, which is aimed near the beam when `aimed`.
inline void beam_case(Rng& rng, bool aimed, csk::beam::Header& b, csk::beam::Query& q) {
    b = {rng.box(-1.0f, 1.0f), rng.box(-1.0f, 1.0f), rng.in(0.01f, 0.3f)};
    q.dir = rng.unit();
    csk::Vec3f const at = b.p0 + (b.p1 - b.p0) * rng.u() + rng.box(-0.3f, 0.3f);
    q.origin = aimed ? at - q.dir * rng.in(0.0f, 3.0f) : rng.box(-2.0f, 2.0f);
    q.t_near = rng.in(0.0f, 1.0f);
    q.t_far = q.t_near + rng.in(0.0f, 4.0f);
    q.u_width = rng.u();
    q.w_pixel = rng.next() % 3 ? rng.in(0.0f, 0.2f) : 0.0f;
}

// A host job system: four std::threads drawing task indices.
inline void pool_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < std::min(count, 4u); ++t)
        ts.emplace_back([&] {
            for (uint32_t i; (i = next++) < count;)
                task(task_user, i);
        });
    for (auto& t : ts)
        t.join();
}

// A host job system of plain threads, one per task (the PxCpuDispatcher pattern).
inline void threads_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    std::vector<std::thread> ts;
    for (uint32_t i = 0; i < count; ++i)
        ts.emplace_back(task, task_user, i);
    for (auto& t : ts)
        t.join();
}

// Photon i's header, as an IAS or GAS map of the same photons holds it.
template <class R> csk::PhotonHeader header_of(csk::PhotonMapView<R> const& v, uint32_t i) {
    return {v.balls[i].pos, v.balls[i].radius, {}, v.host_bits(i)};
}

// Checks a map's tree on the CPU: the leaves hold the photons in order, each once, and each box
// bounds its photons exactly, with their widest radius.
inline void expect_tree(CSKPhotonMapData const& d) {
    using namespace csk;
    PhotonMapView<unsigned char> const m = csk::detail::view<unsigned char>(d);
    if (m.n == 0) {
        EXPECT_GT(m.root.lo.x, m.root.hi.x);
        EXPECT_EQ(d.node_count, 0u);
        return;
    }
    uint32_t next = 0, nodes = 0;
    auto const check = [&](auto const& self, PhotonBox const& b, uint32_t depth) -> void {
        ASSERT_LE(depth, csk::detail::kMaxDepth);
        uint32_t const from = next, at = b.csk_word >> csk::detail::kCountBits;
        if (uint32_t const count = b.csk_word & csk::detail::kCountMask) {
            ASSERT_EQ(at, from);
            next += count;
        } else {
            ASSERT_LT(at, d.node_count);
            ++nodes;
            for (PhotonBox const& side : m.nodes[at].side)
                self(self, side, depth + 1);
        }
        ASSERT_LE(next, m.n);
        PhotonBox want;
        for (uint32_t i = from; i < next; ++i)
            want = {(csk::min)(want.lo, m.balls[i].pos), std::max(want.radius, m.balls[i].radius),
                    (csk::max)(want.hi, m.balls[i].pos)};
        ASSERT_TRUE(b.lo == want.lo && b.hi == want.hi && b.radius == want.radius)
            << "photons " << from << " to " << next;
    };
    check(check, m.root, 0);
    EXPECT_EQ(next, m.n);
    EXPECT_EQ(nodes, d.node_count);
}

// csk::gather by brute force: every photon within its kernel radius of q.x, with its weight,
// in index order.
template <class R>
std::vector<std::pair<uint32_t, float>> brute_gather(csk::PhotonMapView<R> const& m,
                                                     csk::Query const& q, csk::Kernel k) {
    std::vector<std::pair<uint32_t, float>> found;
    for (uint32_t i = 0; i < m.n; ++i) {
        float const r = csk::kernel_radius(m.balls[i].radius, q.r);
        float const d2 = length_squared(m.balls[i].pos - q.x);
        if (!(d2 < r * r))
            continue;
        float const w =
            csk::kernel(k, 1.0f, d2, r) * csk::time_kernel(m.times ? m.times + i : nullptr, q.time);
        if (w > 0.0f && std::isfinite(w))
            found.push_back({i, w});
    }
    return found;
}

// Mitsuba's chi-square test (mitsuba 0.5, chisquare.cpp runTest): cells expected fewer than 5
// times are pooled, and the p-value, by the normal approximation of Wilson & Hilferty (1931),
// must be at least 1%, Sidak-corrected for `tests` tests. `totals`: the distributions the cells
// hold, each of a fixed total. Counts of uniform K-subsets of N cells have the multinomial's
// covariance times fpc = (N - K) / (N - 1), so the statistic is divided by fpc [Rao & Scott 1981,
// JASA 76].
inline ::testing::AssertionResult chi2_test(std::vector<double> const& obs,
                                            std::vector<double> const& expected, int totals = 1,
                                            int tests = 1, double fpc = 1.0) {
    std::vector<size_t> order(obs.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return expected[a] < expected[b]; });
    double chi2 = 0.0, pooled_obs = 0.0, pooled_exp = 0.0;
    int dof = 0;
    for (size_t i : order) {
        if (expected[i] == 0.0 && obs[i] > 0.0)
            return ::testing::AssertionFailure()
                   << obs[i] << " observations in cell " << i << ", where none is expected";
        if (expected[i] < 5.0 || (pooled_obs + pooled_exp > 0.0 && pooled_exp < 5.0)) {
            pooled_obs += obs[i];
            pooled_exp += expected[i];
        } else {
            chi2 += (obs[i] - expected[i]) * (obs[i] - expected[i]) / expected[i];
            ++dof;
        }
    }
    if (pooled_exp > 0.0) {
        chi2 += (pooled_obs - pooled_exp) * (pooled_obs - pooled_exp) / pooled_exp;
        ++dof;
    }
    chi2 /= fpc;
    dof -= totals;
    if (dof < 1)
        return ::testing::AssertionFailure() << "no degrees of freedom";
    double const k = dof, v = 2.0 / (9.0 * k);
    double const p = 0.5 * std::erfc((std::cbrt(chi2 / k) - (1.0 - v)) / std::sqrt(2.0 * v));
    if (p >= 1.0 - std::pow(1.0 - 0.01, 1.0 / tests))
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << "chi2 " << chi2 << ", " << dof << " dof, p " << p;
}

// The mean of `count` samples is within z standard errors of `truth`.
inline ::testing::AssertionResult mean_test(double sum, double sum2, double count, double truth,
                                            double z) {
    double const mean = sum / count;
    double const se = std::sqrt((sum2 / count - mean * mean) / (count - 1.0));
    if (std::abs(mean - truth) <= z * se)
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "mean " << mean << ", truth " << truth << ", " << (mean - truth) / se << " se";
}

// The CPU twin of Refuser (gpu_devices.h): a device memory callback that refuses the refuse-th
// reservation since calls was 0 (0: none) and, if persistent, every later one. These are the two
// modes of SQLite's OOM tests (testing.html 3.1). net: the bytes granted less those released, as
// Embree's verify.cpp counts them.
struct Reservations {
    explicit Reservations(bool mode) : persistent(mode) {}
    bool const persistent;
    int refuse = 0;
    std::atomic<int> calls{0};
    std::atomic<int64_t> net{0};
    std::vector<std::string> why; // each failed op's error message

    static bool monitor(void* u, int64_t bytes, bool) {
        auto& r = *static_cast<Reservations*>(u);
        if (bytes > 0) {
            int const i = ++r.calls;
            if (r.refuse && (r.persistent ? i >= r.refuse : i == r.refuse))
                return false;
        }
        r.net += bytes;
        return true;
    }
    template <class Desc> Desc& on(Desc& d) {
        d.memory = monitor;
        d.memory_user = this;
        return d;
    }
    // Whether some refusal failed op at the reservation named `site`.
    bool reached(char const* site) const {
        return std::any_of(why.begin(), why.end(),
                           [&](std::string const& m) { return m.find(site) == 0; });
    }
};

// Runs op with its k-th reservation refused (and every later one if r.persistent) for k = 1, 2,
// ... until op makes fewer than k, when it must succeed. A failed op must set
// CSK_ERROR_OUT_OF_MEMORY once, and one that recovers no error. refused(ok) checks what op left
// and releases it; the device and the callback must then hold no bytes. Returns the number of
// reservations refused. `errors`, if given, is the device that reports the error instead of d.
template <class Op, class Refused>
int each_reservation_refusal(CSKDevice d, Reservations& r, Op const& op, Refused const& refused,
                             CSKDevice errors = nullptr) {
    if (!errors)
        errors = d;
    r.why.clear();
    for (int k = 1;; ++k) {
        r.calls = 0;
        r.refuse = k;
        bool const ok = op();
        r.refuse = 0;
        char const* m = nullptr;
        CSKError const e = cskDeviceGetError(errors, &m);
        if (errors != d) { // none on the wrong device
            EXPECT_EQ(cskDeviceGetError(d, nullptr), CSK_ERROR_NONE);
        }
        if (r.calls < k) {
            EXPECT_TRUE(ok) << "with no reservation refused";
            EXPECT_EQ(e, CSK_ERROR_NONE) << m;
            return k - 1;
        }
        SCOPED_TRACE(::testing::Message()
                     << (r.persistent ? "from reservation " : "reservation ") << k);
        EXPECT_EQ(e, ok ? CSK_ERROR_NONE : CSK_ERROR_OUT_OF_MEMORY) << m;
        if (!ok)
            r.why.emplace_back(m);
        EXPECT_EQ(cskDeviceGetError(errors, nullptr), CSK_ERROR_NONE);
        refused(ok);
        double bytes = -1.0;
        EXPECT_TRUE(cskDeviceGetStat(d, "memory.bytes", &bytes));
        EXPECT_EQ(bytes, 0.0);
        EXPECT_EQ(r.net.load(), 0);
    }
}

// Host dispatchers that run every task on the calling thread, in index order, in reverse or in a
// seeded shuffle. The library must not depend on the order (CSKDispatchFunction).
inline void serial_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    for (uint32_t i = 0; i < count; ++i)
        task(task_user, i);
}
inline void reverse_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    for (uint32_t i = count; i-- > 0;)
        task(task_user, i);
}
inline void shuffle_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(count));
    for (uint32_t i : order)
        task(task_user, i);
}

} // namespace csktest

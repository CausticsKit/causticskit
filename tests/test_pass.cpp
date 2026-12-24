// Tests of deposit stores: dropped deposits and failures through the public API, and with
// CSK_TEST_INTERNAL the internals: taken deposits join in block order whatever the threads.
#include <causticskit/causticskit.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if CSK_TEST_INTERNAL
#include "pass.h"
#if defined(__GLIBC__) // nested: only glibc defines __GLIBC_PREREQ
#if __GLIBC_PREREQ(2, 33)
#include <malloc.h>
#define CSK_TEST_MALLINFO2 1
#endif
#endif
#if defined(__linux__)
#include <fstream>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#ifndef MADV_POPULATE_WRITE // as src/pass.cpp
#define MADV_POPULATE_WRITE 23
#endif
#endif
#endif

CSK_NAMESPACE_USE

namespace {

using Device = std::unique_ptr<CSKDeviceImpl, decltype(&cskReleaseDevice)>;

struct Errors {
    std::atomic<int> n{0};
    std::atomic<int> last{CSK_ERROR_NONE};
};

void on_error(void* u, CSKError code, CSKSeverity, char const*) {
    auto& e = *static_cast<Errors*>(u);
    e.n++;
    e.last = code;
}

Device new_device(int64_t budget = 0, Errors* errors = nullptr) {
    CSKDeviceDesc dd;
    cskDeviceDescInit(&dd);
    dd.memory_budget = budget;
    if (errors) {
        dd.error = on_error;
        dd.error_user = errors;
    }
    return Device(cskNewDevice(&dd), cskReleaseDevice);
}

enum Kind { kPhotons, kBeams };

// A store of either kind behind one set of calls.
class Store {
  public:
    Store(CSKDevice d, Kind k, uint32_t record_bytes, bool timed, int64_t capacity = 0) {
        CSKDepositsDesc dd;
        cskDepositsDescInit(&dd);
        dd.record_bytes = record_bytes;
        dd.timed = timed;
        dd.capacity = capacity;
        if (k == kBeams)
            beams_ = cskNewBeamDeposits(d, &dd);
        else
            photons_ = cskNewPhotonDeposits(d, &dd);
    }
    Store(Store const&) = delete;
    Store& operator=(Store const&) = delete;
    ~Store() { reset(); }

    void reset() {
        cskReleasePhotonDeposits(std::exchange(photons_, nullptr));
        cskReleaseBeamDeposits(std::exchange(beams_, nullptr));
    }
    bool append(uint32_t b, void const* h, void const* r, CSKPhotonTime const* t,
                uint32_t n) const {
        return beams_
                   ? cskBeamDepositsAppend(beams_, b, static_cast<CSKBeamHeader const*>(h), r, t, n)
                   : cskPhotonDepositsAppend(photons_, b, static_cast<CSKPhotonHeader const*>(h), r,
                                             t, n);
    }
    int64_t count() const {
        return beams_ ? cskBeamDepositsGetCount(beams_) : cskPhotonDepositsGetCount(photons_);
    }
    int64_t capacity() const {
        return beams_ ? cskBeamDepositsGetCapacity(beams_) : cskPhotonDepositsGetCapacity(photons_);
    }
    bool failed() const {
        return beams_ ? cskBeamDepositsHasFailed(beams_) : cskPhotonDepositsHasFailed(photons_);
    }
#if CSK_TEST_INTERNAL
    csk::detail::Pass& pass() const {
        if (beams_)
            return static_cast<csk::detail::CpuStore<CSKBeamDepositsImpl>&>(*beams_).p;
        return static_cast<csk::detail::CpuStore<CSKPhotonDepositsImpl>&>(*photons_).p;
    }
#endif

  private:
    CSKPhotonDeposits photons_ = nullptr;
    CSKBeamDeposits beams_ = nullptr;
};

double memory_bytes(CSKDevice d) {
    double v = -1.0;
    EXPECT_TRUE(cskDeviceGetStat(d, "memory.bytes", &v));
    return v;
}

float const kNan = std::numeric_limits<float>::quiet_NaN();
float const kInf = std::numeric_limits<float>::infinity();
int64_t const kNoCapacity = std::numeric_limits<int64_t>::max(); // only the budget refuses

CSKPhotonHeader photon(float x, float y, float z) {
    CSKPhotonHeader h{};
    h.pos[0] = x;
    h.pos[1] = y;
    h.pos[2] = z;
    return h;
}

} // namespace

#if !CSK_TEST_INTERNAL

TEST(Deposits, DropsNonFinitePositionsAndTimes) {
    Device d = new_device();
    {
        Store p(d.get(), kPhotons, 0, false);
        CSKPhotonHeader h[4] = {photon(0, 0, 0), photon(kNan, 0, 0), photon(0, 0, -kInf),
                                photon(1, 2, 3)};
        h[3].radius = kNan; // kept: only the position is checked
        EXPECT_TRUE(p.append(0, h, nullptr, nullptr, 4));
        EXPECT_EQ(p.count(), 2);
    }
    {
        Store p(d.get(), kBeams, 0, false);
        CSKBeamHeader b[3] = {};
        b[1].p0[1] = kNan;
        b[2].p1[2] = kInf;
        EXPECT_TRUE(p.append(0, b, nullptr, nullptr, 3));
        EXPECT_EQ(p.count(), 1);
    }
    {
        Store p(d.get(), kPhotons, 0, true);
        CSKPhotonHeader h[4] = {};
        CSKPhotonTime t[4] = {{0.5f, 1.0f}, {kNan, 1.0f}, {0.5f, -kInf}, {0.5f, 0.0f}};
        EXPECT_TRUE(p.append(0, h, nullptr, t, 4));
        EXPECT_EQ(p.count(), 2);
    }
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_NONE);
}

TEST(Deposits, NullArrays) {
    Device d = new_device();
    CSKPhotonHeader h[2] = {};
    uint32_t r[2] = {};
    CSKPhotonTime t[2] = {};
    EXPECT_FALSE(cskPhotonDepositsAppend(nullptr, 0, h, r, t, 2));

    Store timed(d.get(), kPhotons, sizeof(uint32_t), true);
    EXPECT_FALSE(timed.append(0, nullptr, r, t, 2));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(timed.append(0, h, nullptr, t, 2));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(timed.append(0, h, r, nullptr, 2));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_TRUE(timed.append(0, nullptr, nullptr, nullptr, 0));
    EXPECT_FALSE(timed.failed()); // a refused call does not fail the store
    EXPECT_EQ(timed.count(), 0);

    // No records, no times: those arrays may be null.
    Store bare(d.get(), kPhotons, 0, false);
    EXPECT_TRUE(bare.append(0, h, nullptr, nullptr, 2));
    EXPECT_EQ(bare.count(), 2);
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_NONE);
}

TEST(Deposits, CapacityFailsTheStore) {
    Errors e;
    Device d = new_device(0, &e);
    Store p(d.get(), kPhotons, sizeof(uint32_t), false, 10);
    std::vector<CSKPhotonHeader> h(8);
    std::vector<uint32_t> r(8);
    EXPECT_TRUE(p.append(3, h.data(), r.data(), nullptr, 6));
    EXPECT_TRUE(p.append(1, h.data(), r.data(), nullptr, 4)); // exactly full
    h[0].pos[0] = kNan;
    EXPECT_TRUE(p.append(1, h.data(), r.data(), nullptr, 1)); // dropped, so it needs no room
    h[0].pos[0] = 0.0f;
    EXPECT_EQ(p.count(), 10);
    EXPECT_FALSE(p.failed());

    EXPECT_FALSE(p.append(2, h.data(), r.data(), nullptr, 1));
    char const* m = nullptr;
    EXPECT_EQ(cskDeviceGetError(d.get(), &m), CSK_ERROR_CAPACITY);
    EXPECT_NE(std::string(m).find("capacity"), std::string::npos);
    EXPECT_TRUE(p.failed());
    EXPECT_EQ(p.count(), 10); // the deposits of the failing append are not held

    // Every later append only returns false, with no error.
    EXPECT_FALSE(p.append(4, h.data(), r.data(), nullptr, 1));
    EXPECT_FALSE(p.append(4, nullptr, nullptr, nullptr, 0));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_NONE);
    EXPECT_EQ(e.n.load(), 1);
    EXPECT_EQ(p.count(), 10);
}

TEST(Deposits, BudgetFailsTheStore) {
    Errors e;
    int64_t const budget = 1 << 16;
    Device d = new_device(budget, &e);
    {
        Store p(d.get(), kPhotons, 40, true, kNoCapacity);
        std::vector<CSKPhotonHeader> h(100);
        std::vector<uint8_t> r(100 * 40);
        std::vector<CSKPhotonTime> t(100);
        int ok = 0;
        while (ok < 1000 && p.append(7, h.data(), r.data(), t.data(), 100))
            ++ok;
        ASSERT_LT(ok, 1000);
        EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_TRUE(p.failed());
        EXPECT_EQ(p.count(), ok * 100);
        double const held = memory_bytes(d.get());
        EXPECT_GT(held, 0.0);
        EXPECT_LE(held, double(budget));

        EXPECT_FALSE(p.append(8, h.data(), r.data(), t.data(), 1));
        EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_NONE);
        EXPECT_EQ(e.n.load(), 1);
        EXPECT_EQ(e.last.load(), CSK_ERROR_OUT_OF_MEMORY);
    }
    EXPECT_EQ(memory_bytes(d.get()), 0.0); // the deposits are freed with the store
}

TEST(Deposits, ConcurrentAppends) {
    Device d = new_device();
    Store p(d.get(), kBeams, 8, true);
    constexpr uint32_t kThreads = 8, kBlocks = 64, kCalls = 10, kN = 10;
    std::vector<CSKBeamHeader> h(kN);
    std::vector<uint64_t> r(kN);
    std::vector<CSKPhotonTime> t(kN);
    std::vector<std::thread> ts;
    for (uint32_t i = 0; i < kThreads; ++i)
        ts.emplace_back([&, i] {
            for (uint32_t b = i; b < kBlocks; b += kThreads)
                for (uint32_t c = 0; c < kCalls; ++c)
                    EXPECT_TRUE(p.append(b * 977u, h.data(), r.data(), t.data(), kN));
        });
    for (auto& th : ts)
        th.join();
    EXPECT_EQ(p.count(), int64_t(kBlocks * kCalls * kN));
    EXPECT_FALSE(p.failed());
}

// Capacity 0 derives the capacity when the store is created: the headroom of the budget over
// the bytes of 3 deposits (CSKDepositsDesc), at most what a map holds. It does not change with
// the budget, and is unlimited under an unlimited budget.
TEST(Deposits, DerivedCapacity) {
    int64_t const budget = 1 << 20;
    Device d = new_device(budget);
    EXPECT_EQ(Store(d.get(), kPhotons, 4, false, 10).capacity(), 10);
    for (Kind kind : {kPhotons, kBeams})
        for (uint32_t rb : {0u, 4u, 100u})
            for (bool timed : {false, true}) {
                int64_t const deposit = (kind == kBeams ? 36 : 24) + int64_t{rb} + (timed ? 8 : 0);
                EXPECT_EQ(Store(d.get(), kind, rb, timed).capacity(), budget / (3 * deposit));
            }

    Store held(d.get(), kPhotons, 0, false, 1000);
    std::vector<CSKPhotonHeader> h(1000);
    ASSERT_TRUE(held.append(0, h.data(), nullptr, nullptr, 1000));
    Store p(d.get(), kPhotons, 0, false);
    int64_t const capacity = (budget - 24000) / 72;
    EXPECT_EQ(p.capacity(), capacity);
    EXPECT_TRUE(cskDeviceSetMemoryBudget(d.get(), 0));
    EXPECT_EQ(p.capacity(), capacity);
    EXPECT_EQ(Store(d.get(), kBeams, 0, false).capacity(), std::numeric_limits<int64_t>::max());
    EXPECT_TRUE(cskDeviceSetMemoryBudget(d.get(), int64_t{1} << 40)); // room for 1.5e10
    EXPECT_EQ(Store(d.get(), kPhotons, 0, false).capacity(), int64_t{1} << 27);
    EXPECT_EQ(Store(d.get(), kBeams, 0, false).capacity(),
              int64_t{std::numeric_limits<uint32_t>::max()});
    EXPECT_EQ(cskPhotonDepositsGetCapacity(nullptr), 0);
}

// The budget may change from any thread while others append (checked by TSan).
TEST(Deposits, BudgetSetDuringAppends) {
    Errors e;
    Device d = new_device(0, &e);
    Store p(d.get(), kPhotons, 4, false, kNoCapacity);
    std::atomic<bool> done{false};
    std::thread setter([&] {
        int64_t const budgets[] = {CSK_MEMORY_BUDGET_AUTO, 0, 1 << 16};
        for (uint32_t i = 0; !done; ++i)
            EXPECT_TRUE(cskDeviceSetMemoryBudget(d.get(), budgets[i % 3]));
    });
    std::vector<CSKPhotonHeader> h(50);
    std::vector<uint32_t> r(50);
    std::vector<std::thread> ts;
    for (uint32_t i = 0; i < 4; ++i)
        ts.emplace_back([&, i] {
            for (int c = 0; c < 200 && p.append(i, h.data(), r.data(), nullptr, 50);)
                ++c;
        });
    for (auto& t : ts)
        t.join();
    done = true;
    setter.join();
    EXPECT_EQ(e.n.load(), int(p.failed()));
    EXPECT_EQ(e.last.load(), p.failed() ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_NONE);
    EXPECT_GT(memory_bytes(d.get()), 0.0);
    p.reset();
    EXPECT_EQ(memory_bytes(d.get()), 0.0);
}

// Threads that outgrow the capacity together: one failure, reported once.
TEST(Deposits, ConcurrentFailureReportedOnce) {
    Errors e;
    Device d = new_device(0, &e);
    Store p(d.get(), kPhotons, 0, false, 1000);
    std::vector<CSKPhotonHeader> h(50);
    std::atomic<int> errors{0};
    std::vector<std::thread> ts;
    for (uint32_t i = 0; i < 8; ++i)
        ts.emplace_back([&, i] {
            int c = 0;
            while (c < 100 && p.append(i, h.data(), nullptr, nullptr, 50))
                ++c;
            errors += cskDeviceGetError(d.get(), nullptr) != CSK_ERROR_NONE;
        });
    for (auto& th : ts)
        th.join();
    EXPECT_TRUE(p.failed());
    EXPECT_LE(p.count(), 1000);
    EXPECT_EQ(errors.load(), 1);
    EXPECT_EQ(e.n.load(), 1);
    EXPECT_EQ(e.last.load(), CSK_ERROR_CAPACITY);
}

#else

namespace {

uint32_t header_bytes(Kind k) {
    return k == kBeams ? sizeof(CSKBeamHeader) : sizeof(CSKPhotonHeader);
}

struct Spec {
    Kind kind;
    uint32_t record_bytes;
    bool timed;
};

// A block's deposits as appended, or as kept.
struct Deposits {
    std::vector<uint8_t> headers, records;
    std::vector<CSKPhotonTime> times;

    void add(Deposits const& o, std::size_t i, Spec const& s) {
        std::size_t const hb = header_bytes(s.kind);
        headers.insert(headers.end(), o.headers.data() + i * hb, o.headers.data() + (i + 1) * hb);
        records.insert(records.end(), o.records.data() + i * s.record_bytes,
                       o.records.data() + (i + 1) * s.record_bytes);
        if (s.timed)
            times.push_back(o.times[i]);
    }
};

// The n deposits of block `key`, some with a non-finite position or time. `kept` gets the rest.
Deposits make_block(Spec const& s, uint32_t key, uint32_t n, Deposits& kept) {
    Deposits all;
    for (uint32_t i = 0; i < n; ++i) {
        float const f = float(key % 1000) + 0.25f * float(i);
        bool drop = false;
        uint8_t h[sizeof(CSKBeamHeader)];
        if (s.kind == kPhotons) {
            CSKPhotonHeader p = photon(f, -f, 0.5f * f);
            p.radius = i % 5 == 1 ? kNan : f; // not a position: kept
            p.host_bits = uint16_t(i);
            if (i % 7 == 3) {
                p.pos[i % 3] = i % 2 ? kNan : -kInf;
                drop = true;
            }
            std::memcpy(h, &p, sizeof(p));
        } else {
            CSKBeamHeader b{{f, 1.0f, 2.0f}, {3.0f, f, 4.0f}, 0.1f * f, 0, uint16_t(i), 0.01f * f};
            if (i % 7 == 3) {
                (i % 2 ? b.p0 : b.p1)[i % 3] = i % 4 == 1 ? kNan : kInf;
                drop = true;
            }
            std::memcpy(h, &b, sizeof(b));
        }
        all.headers.insert(all.headers.end(), h, h + header_bytes(s.kind));
        for (uint32_t b = 0; b < s.record_bytes; ++b)
            all.records.push_back(uint8_t(key * 31u + i * 7u + b));
        if (s.timed) {
            CSKPhotonTime t{0.001f * float(i % 1000), i % 3 ? 1.0f : 0.25f};
            if (i % 11 == 5)
                t.t = kNan;
            if (i % 13 == 6)
                t.h = kInf;
            drop = drop || i % 11 == 5 || i % 13 == 6;
            all.times.push_back(t);
        }
        if (!drop)
            kept.add(all, i, s);
    }
    return all;
}

// Appends deposits [i0, i1) of `all` to block `key` in batches of random sizes.
bool append_range(Store const& p, Spec const& s, uint32_t key, Deposits const& all, uint32_t i0,
                  uint32_t i1) {
    std::mt19937 rng(key ^ i0);
    std::size_t const hb = header_bytes(s.kind);
    bool ok = true;
    for (uint32_t i = i0; i < i1;) {
        uint32_t const m = std::min<uint32_t>(i1 - i, 1 + uint32_t(rng()) % 40);
        ok &= p.append(key, all.headers.data() + i * hb,
                       s.record_bytes ? all.records.data() + i * s.record_bytes : nullptr,
                       s.timed ? all.times.data() + i : nullptr, m);
        i += m;
    }
    return ok;
}

template <class T> std::vector<uint8_t> bytes(T const* p, std::size_t n) {
    auto const* b = reinterpret_cast<uint8_t const*>(p);
    return std::vector<uint8_t>(b, b + n * sizeof(T));
}

void expect_joined(csk::detail::Joined const& j, Deposits const& e, Spec const& s) {
    EXPECT_EQ(j.n, e.headers.size() / header_bytes(s.kind));
    EXPECT_EQ(bytes(j.headers.data(), j.headers.size()), e.headers);
    EXPECT_EQ(bytes(j.records.data(), j.records.size()), e.records);
    EXPECT_EQ(bytes(j.times.data(), j.times.size()), bytes(e.times.data(), e.times.size()));
}

} // namespace

// Blocks appended in two halves by threads on a random schedule join byte for byte as appended,
// in increasing key order.
TEST(PassJoin, IndependentOfSchedule) {
    Spec const specs[] = {
        {kPhotons, 20, false}, {kPhotons, 0, true}, {kBeams, 12, true}, {kBeams, 0, false}};
    Device d = new_device();
    for (Spec const& s : specs) {
        SCOPED_TRACE(testing::Message() << "kind " << s.kind << " record_bytes " << s.record_bytes
                                        << " timed " << s.timed);
        std::mt19937 rng(1);
        std::vector<uint32_t> keys = {0u, std::numeric_limits<uint32_t>::max()};
        while (keys.size() < 40)
            keys.push_back(uint32_t(rng()));
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        std::vector<Deposits> blocks;
        std::vector<uint32_t> sizes;
        Deposits expected;
        for (uint32_t k : keys) {
            sizes.push_back(k % 5 == 0 ? 0 : uint32_t(rng()) % 300);
            blocks.push_back(make_block(s, k, sizes.back(), expected));
        }

        Store p(d.get(), s.kind, s.record_bytes, s.timed);
        for (uint32_t threads : {1u, 3u, 8u}) {
            for (uint32_t half = 0; half < 2; ++half) {
                std::vector<std::size_t> order(keys.size());
                for (std::size_t i = 0; i < order.size(); ++i)
                    order[i] = i;
                std::shuffle(order.begin(), order.end(), rng);
                std::atomic<std::size_t> next{0};
                std::vector<std::thread> ts;
                for (uint32_t t = 0; t < threads; ++t)
                    ts.emplace_back([&] {
                        for (std::size_t i; (i = next++) < order.size();) {
                            std::size_t const b = order[i];
                            uint32_t const mid = sizes[b] / 2;
                            EXPECT_TRUE(append_range(p, s, keys[b], blocks[b], half ? mid : 0,
                                                     half ? sizes[b] : mid));
                        }
                    });
                for (auto& t : ts)
                    t.join();
            }
            EXPECT_EQ(p.count(), int64_t(expected.headers.size() / header_bytes(s.kind)));
            expect_joined(p.pass().take().join(), expected, s);
            EXPECT_EQ(p.count(), 0);
            EXPECT_EQ(memory_bytes(d.get()), 0.0);
        }
    }
}

TEST(PassJoin, ReuseAfterTake) {
    Device d = new_device();
    Spec const s{kPhotons, 8, true};
    Store p(d.get(), s.kind, s.record_bytes, s.timed);
    {
        csk::detail::Joined const j = p.pass().take().join(); // empty
        EXPECT_EQ(j.n, 0u);
        EXPECT_TRUE(j.headers.empty() && j.records.empty() && j.times.empty());
    }
    for (uint32_t round = 0; round < 3; ++round) {
        Deposits expected;
        Deposits const a = make_block(s, 5 + round, 50, expected);
        Deposits const b = make_block(s, 9 + round, 30, expected);
        EXPECT_TRUE(append_range(p, s, 9 + round, b, 0, 30));
        EXPECT_TRUE(append_range(p, s, 5 + round, a, 0, 50));
        {
            csk::detail::Joined const j = p.pass().take().join();
            expect_joined(j, expected, s);
            EXPECT_EQ(p.count(), 0);
            EXPECT_GT(memory_bytes(d.get()), 0.0); // the joined deposits are charged
        }
        EXPECT_EQ(memory_bytes(d.get()), 0.0);
    }
}

// take() on a failed pass throws the failure it kept. The pass is then empty and reusable.
TEST(PassJoin, FailedPassThrowsAfterEmptying) {
    for (bool budget : {false, true}) {
        Device d = new_device(budget ? 4096 : 0);
        Store p(d.get(), kPhotons, 0, false, budget ? kNoCapacity : 100);
        std::vector<CSKPhotonHeader> h(60);
        bool ok = true;
        for (uint32_t b = 0; b < 10 && ok; ++b)
            ok = p.append(b, h.data(), nullptr, nullptr, 60);
        ASSERT_FALSE(ok);
        char const* m = nullptr;
        CSKError const code = cskDeviceGetError(d.get(), &m);
        std::string const message = m;
        EXPECT_EQ(code, budget ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_CAPACITY);
        EXPECT_GT(memory_bytes(d.get()), 0.0); // held until take()
        try {
            p.pass().take();
            ADD_FAILURE() << "a failed pass was taken";
        } catch (csk::detail::Failure const& f) {
            EXPECT_EQ(f.code, code);
            EXPECT_EQ(f.what(), message);
        }
        EXPECT_FALSE(p.failed());
        EXPECT_EQ(p.count(), 0);
        EXPECT_EQ(memory_bytes(d.get()), 0.0);

        EXPECT_TRUE(p.append(0, h.data(), nullptr, nullptr, 50));
        EXPECT_EQ(p.pass().take().n, 50u);
    }
}

// The pass holds its deposits and 16 bytes per append. A join holds the pass and the copy until
// the taken pass is gone, then the copy alone.
TEST(PassJoin, PeakIsThePassAndItsCopy) {
    constexpr uint32_t kBlocks = 100, kN = 100, kRecord = 40;
    int64_t const held = int64_t(kBlocks) * kN * (sizeof(CSKPhotonHeader) + kRecord);
    int64_t const pass = held + 16 * kBlocks; // one append per block
    for (int64_t const budget : {pass + held, pass + held - 1}) {
        Device d = new_device(budget);
        Store p(d.get(), kPhotons, kRecord, false, kNoCapacity);
        std::vector<CSKPhotonHeader> h(kN);
        std::vector<uint8_t> r(kN * kRecord);
        for (uint32_t b = 0; b < kBlocks; ++b)
            ASSERT_TRUE(p.append(b, h.data(), r.data(), nullptr, kN));
        EXPECT_EQ(memory_bytes(d.get()), double(pass));
        if (budget == pass + held) {
            csk::detail::Joined const j = p.pass().take().join();
            EXPECT_EQ(j.n, kBlocks * kN);
            EXPECT_EQ(memory_bytes(d.get()), double(held));
        } else {
            try {
                p.pass().take().join();
                ADD_FAILURE() << "joined over the budget";
            } catch (csk::detail::Failure const& f) {
                EXPECT_EQ(f.code, CSK_ERROR_OUT_OF_MEMORY);
            }
            EXPECT_EQ(p.count(), 0);
            EXPECT_EQ(memory_bytes(d.get()), 0.0);
        }
    }
}

// Segments in several chunks join byte for byte as appended: an append that exactly fills a
// chunk, one larger than a chunk, and threads appending across the end of a chunk. With 8 KiB
// records, 18 appends of 4084 deposits in all fill a 32 MiB chunk (16 bytes per segment).
TEST(PassJoin, SegmentsSpanChunks) {
    constexpr uint32_t kRecord = 8192, kThreads = 4, kPerThread = 1000;
    Device d = new_device();
    Store p(d.get(), kPhotons, kRecord, false);
    // Deposit i of block b: header and record bytes derived from (b, i).
    auto const fill = [](uint32_t b, uint32_t i, CSKPhotonHeader* h, uint8_t* r) {
        *h = photon(float(b), float(i % 4096), 0.5f);
        h->host_bits = uint16_t(i);
        std::memset(r, int(b * 31u + i), kRecord);
        std::memcpy(r, &i, sizeof(i));
    };
    std::vector<uint32_t> sizes(8 + kThreads); // deposits appended to each block
    auto const append = [&](uint32_t b, uint32_t m) {
        std::vector<CSKPhotonHeader> h(m);
        std::vector<uint8_t> r(std::size_t{m} * kRecord);
        for (uint32_t i = 0; i < m; ++i)
            fill(b, sizes[b] + i, &h[i], &r[std::size_t{i} * kRecord]);
        sizes[b] += m;
        return p.append(b, h.data(), r.data(), nullptr, m);
    };
    for (uint32_t k = 0; k < 9; ++k)
        ASSERT_TRUE(append(7, 200));
    for (uint32_t k = 0; k < 8; ++k)
        ASSERT_TRUE(append(3, 250));
    ASSERT_TRUE(append(3, 284));  // fills the first chunk exactly
    ASSERT_TRUE(append(7, 4100)); // a chunk of its own
    ASSERT_TRUE(append(3, 100));
    ASSERT_TRUE(append(7, 50));
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < kThreads; ++t)
        ts.emplace_back([&, t] {
            std::mt19937 rng(t);
            uint32_t const b = 8 + t;
            while (sizes[b] < kPerThread)
                EXPECT_TRUE(append(b, std::min(kPerThread - sizes[b], 1 + uint32_t(rng()) % 300)));
        });
    for (auto& t : ts)
        t.join();

    csk::detail::Joined const j = p.pass().take().join();
    CSKPhotonHeader h;
    std::vector<uint8_t> r(kRecord);
    uint32_t at = 0;
    for (uint32_t b = 0; b < sizes.size(); ++b)
        for (uint32_t i = 0; i < sizes[b]; ++i, ++at) {
            fill(b, i, &h, r.data());
            ASSERT_EQ(std::memcmp(j.headers.data() + std::size_t{at} * sizeof(h), &h, sizeof(h)), 0)
                << "block " << b << " deposit " << i;
            ASSERT_EQ(std::memcmp(j.records.data() + std::size_t{at} * kRecord, r.data(), kRecord),
                      0)
                << "block " << b << " deposit " << i;
        }
    EXPECT_EQ(j.n, at);
    EXPECT_EQ(j.headers.size(), std::size_t{at} * sizeof(h));
}

#if CSK_TEST_MALLINFO2
namespace {

void* volatile g_escape; // so malloc's result is used

// Whether malloc is glibc's (a sanitizer may replace it): glibc maps a 64 MiB malloc and counts
// it in hblkhd of mallinfo2.
bool glibc_malloc() {
    std::size_t const mapped = mallinfo2().hblkhd;
    g_escape = std::malloc(std::size_t{64} << 20);
    bool const seen = mallinfo2().hblkhd >= mapped + (std::size_t{64} << 20);
    std::free(g_escape);
    return seen;
}

// Fills a pass from 8 threads, takes it, fills it again and takes it, after raising glibc's
// mmap threshold to 31 MiB (as freeing a 31 MiB array of an earlier build does; glibc malloc.c,
// free). Returns 0 if the deposits were held in one mapped chunk and not in an arena (uordblks),
// the second fill reused the chunk that the pass kept, and the chunk was unmapped with the pass.
int deposits_stay_out() {
    g_escape = std::malloc(std::size_t{31} << 20);
    std::free(g_escape);
    constexpr uint32_t kBlocks = 64, kN = 4096, kBatch = 256, kRecord = 32;
    Device d = new_device();
    Store p(d.get(), kPhotons, kRecord, false);
    std::vector<CSKPhotonHeader> const h(kBatch, photon(1, 2, 3));
    std::vector<uint8_t> const r(kBatch * kRecord);
    auto const fill = [&] {
        std::atomic<uint32_t> next{0};
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < 8; ++t)
            ts.emplace_back([&] {
                for (uint32_t b; (b = next++) < kBlocks;)
                    for (uint32_t i = 0; i < kN; i += kBatch)
                        p.append(b, h.data(), r.data(), nullptr, kBatch);
            });
        for (auto& t : ts)
            t.join();
        return p.count() == int64_t{kBlocks} * kN;
    };
    struct mallinfo2 const before = mallinfo2();
    bool ok = fill();
    struct mallinfo2 const held = mallinfo2();
    ok = p.pass().take().n == kBlocks * kN && ok;
    ok = fill() && ok;
    struct mallinfo2 const again = mallinfo2();
    ok = p.pass().take().n == kBlocks * kN && ok;
    p.reset();
    struct mallinfo2 const after = mallinfo2();
    std::size_t const slack = std::size_t{256} << 10;
    ok = ok && held.uordblks < before.uordblks + slack &&
         held.hblkhd >= before.hblkhd + (std::size_t{32} << 20) &&
         again.uordblks < before.uordblks + slack && again.hblkhd == held.hblkhd &&
         after.hblkhd == before.hblkhd;
    std::fprintf(stderr, "in use %zu -> %zu -> %zu, mapped %zu -> %zu -> %zu -> %zu\n",
                 before.uordblks, held.uordblks, again.uordblks, before.hblkhd, held.hblkhd,
                 again.hblkhd, after.hblkhd);
    return ok ? 0 : 1;
}

} // namespace

// The deposits of a pass must not sit in a glibc thread arena, whose heaps return pages only
// from their top (arena.c heap_trim). Runs in a new process, whose arenas no earlier test filled.
TEST(PassMemory, DepositsStayOutOfTheArenas) {
    if (!glibc_malloc())
        GTEST_SKIP() << "not glibc's malloc";
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(deposits_stay_out()), testing::ExitedWithCode(0), "");
}

#ifdef MADV_POPULATE_WRITE
namespace {

using Ranges = std::vector<std::pair<std::uintptr_t, std::uintptr_t>>;

Ranges mappings() {
    Ranges r;
    if (FILE* f = std::fopen("/proc/self/maps", "r")) {
        unsigned long s, e;
        while (std::fscanf(f, "%lx-%lx%*[^\n]", &s, &e) == 2)
            r.emplace_back(s, e);
        std::fclose(f);
    }
    return r;
}

// A range of at least `min` bytes mapped in b and not in a.
std::pair<std::uintptr_t, std::uintptr_t> new_mapping(Ranges const& a, Ranges const& b,
                                                      std::uintptr_t min) {
    for (auto [s, e] : b) {
        for (auto const& [as, ae] : a) {
            if (ae <= s || as >= e)
                continue;
            if (as > s && as - s >= min)
                return {s, as};
            s = std::max(s, ae);
        }
        if (e > s && e - s >= min)
            return {s, e};
    }
    return {0, 0};
}

// One thread fills the first chunk of a pass and appends into a second chunk up to 1 MiB short
// of a 2 MiB boundary. THP is turned off after the first claim, which reads its state once, so
// only the populate of a claim makes pages resident. Returns 0 if the pages from the next free
// byte to that boundary are resident where THP was in effect and missing where not, and none past
// the boundary are. glibc maps the chunk after a 16-byte header of its own.
int claimed_pages_resident() {
    constexpr std::uintptr_t kHuge = std::uintptr_t{2} << 20, kMiB = std::uintptr_t{1} << 20;
    bool const thp = [] { // as src/pass.cpp's huge_pages()
        std::ifstream enabled("/sys/kernel/mm/transparent_hugepage/enabled"),
            pmd("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
        std::string mode;
        std::uintptr_t size = 0;
        return prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) == 0 && std::getline(enabled, mode) &&
               mode.find("[always]") != std::string::npos && pmd >> size && size == kHuge;
    }();
    auto const page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    auto const up = [](std::uintptr_t a, std::uintptr_t m) { return (a + m - 1) & ~(m - 1); };
    Device d = new_device();
    Store p(d.get(), kPhotons, 0, false);
    // A segment is 16 bytes plus its headers: 1398100 headers leave 16 bytes of the first chunk.
    std::vector<CSKPhotonHeader> const h(1398100, photon(1, 2, 3));
    bool ok = p.append(0, h.data(), nullptr, nullptr, 1398100);
    if (prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0)
        return 2;
    Ranges const before = mappings();
    ok = ok && p.append(0, h.data(), nullptr, nullptr, 10);
    auto const [m0, m1] = new_mapping(before, mappings(), std::uintptr_t{32} << 20);
    if (!ok || m0 == 0)
        return 3;
    std::uintptr_t const at = up(m0, kHuge) + kMiB;
    std::uintptr_t const next = m0 + 16 + 16 + 10 * sizeof(CSKPhotonHeader);
    auto const n = static_cast<uint32_t>((at - next - 16) / sizeof(CSKPhotonHeader));
    if (!p.append(0, h.data(), nullptr, nullptr, n))
        return 4;
    std::vector<unsigned char> in((m1 - m0) / page);
    if (mincore(reinterpret_cast<void*>(m0), m1 - m0, in.data()) != 0)
        return 5;
    // Counts the pages up to the boundary, the missing ones among them, and the resident ones
    // past it.
    std::size_t pages = 0, below = 0, past = 0;
    for (std::uintptr_t x = up(at, page) + page; x < m1; x += page) {
        bool const resident = in[(x - m0) / page] & 1;
        if (x < at + kMiB) {
            ++pages;
            below += !resident;
        } else {
            past += resident;
        }
    }
    std::fprintf(stderr,
                 "THP %s, chunk at %#lx: %zu of %zu pages to the boundary missing, %zu past it "
                 "resident\n",
                 thp ? "in effect" : "off", static_cast<unsigned long>(m0), below, pages, past);
    return below == (thp ? 0 : pages) && past == 0 ? 0 : 1;
}

} // namespace

// Where THP is in effect, a claim faults in the pages of its chunk up to the 2 MiB boundary
// past the claimed bytes and no further. Elsewhere it leaves them. Checked in a second chunk,
// as each chunk starts its own populate.
TEST(PassMemory, ClaimedPagesAreResident) {
    if (!glibc_malloc())
        GTEST_SKIP() << "not glibc's malloc";
    void* const q = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    bool const populate = q != MAP_FAILED && madvise(q, 4096, MADV_POPULATE_WRITE) == 0;
    if (q != MAP_FAILED)
        munmap(q, 4096);
    if (!populate)
        GTEST_SKIP() << "no MADV_POPULATE_WRITE (Linux 5.14)";
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(claimed_pages_resident()), testing::ExitedWithCode(0), "");
}
#endif
#endif

#endif

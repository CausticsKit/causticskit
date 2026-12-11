// GPU beam deposits (plan-gm GM1): beams appended by device code through
// BeamSlots::append (gpu_deposit.cu) in any order, kept in key order across waves by a beam pass's
// rule, downloaded into a beam pass as the host's pushes in key order, a wave that outgrows its
// slots appended anew, the store grown by doubling, CUB's multi-tile paths, records of any size,
// the memory the device accounts for, each allocation refused, refusals, and a host's CUDA error
// pending.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_deposit.h"
#include "gpu_devices.h"

using csk::PhotonTime;
using csk::RgbBeam;
using csk::beam::Header;
using Beams = csk::BeamDeposits<RgbBeam>;

namespace {

// n beams whose keys are distinct and in no order, about 3 in 4 appended (all with `all`), of
// which about 1 in 8 is left out by a non-finite end coordinate (6 in 64), t or h (1 in 64 each;
// none with `all`).
std::vector<Appended> wave(uint32_t n, uint32_t seed, bool all = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    float const inf = std::numeric_limits<float>::infinity(),
                nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Appended> w(n);
    for (uint32_t i = 0; i < n; ++i) {
        Appended& a = w[i];
        a.b.p0 = {u(rng), u(rng), u(rng)};
        a.b.p1 = {u(rng), u(rng), u(rng)};
        a.b.radius = 0.05f + 0.025f * u(rng);
        a.b.csk_reserved = static_cast<uint16_t>(rng());
        a.b.host_bits = static_cast<uint16_t>(rng());
        a.record.flux = {u(rng) + 1.0f, u(rng) + 1.0f, u(rng) + 1.0f};
        a.record.sigma_t = {u(rng) + 1.0f, u(rng) + 1.0f, u(rng) + 1.0f};
        a.record.guide = static_cast<uint32_t>(rng());
        a.record.light_pdf = u(rng) + 1.0f;
        a.t = {0.5f + 0.5f * u(rng), 0.5f + 0.25f * u(rng)};
        a.key = uint64_t{rng()} << 32 | i;
        a.append = all || rng() % 4 != 0;
        uint32_t const bad = all ? 64 : rng() % 64;
        if (bad < 6)
            (bad < 3 ? a.b.p0 : a.b.p1)[static_cast<int>(bad % 3)] = bad % 2 ? inf : nan;
        else if (bad == 6)
            a.t.t = nan;
        else if (bad == 7)
            a.t.h = -inf;
    }
    return w;
}

// What a beam pass keeps of an appended beam (cskBeamDepositsAppend).
bool kept(Appended const& a, bool timed) {
    auto const f = [](float x) { return std::isfinite(x); };
    return a.append && f(a.b.p0.x) && f(a.b.p0.y) && f(a.b.p0.z) && f(a.b.p1.x) && f(a.b.p1.y) &&
           f(a.b.p1.z) && (!timed || (f(a.t.t) && f(a.t.h)));
}

// w's appended beams in key order.
std::vector<Appended> by_key(std::vector<Appended> const& w) {
    std::vector<Appended> k;
    for (Appended const& a : w)
        if (a.append)
            k.push_back(a);
    std::sort(k.begin(), k.end(),
              [](Appended const& x, Appended const& y) { return x.key < y.key; });
    return k;
}

// A store's arrays, as the host reads them.
struct Store {
    std::vector<Header> headers;
    std::vector<RgbBeam> records;
    std::vector<PhotonTime> times;

    // w's kept beams in key order, after those it holds.
    void add(std::vector<Appended> const& w, bool timed) {
        for (Appended const& a : by_key(w))
            if (kept(a, timed)) {
                headers.push_back(a.b);
                records.push_back(a.record);
                if (timed)
                    times.push_back(a.t);
            }
    }
    bool operator==(Store const& o) const {
        auto const same = [](auto const& a, auto const& b) {
            return a.size() == b.size() &&
                   (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
        };
        return same(headers, o.headers) && same(records, o.records) && same(times, o.times);
    }
};

template <class T> std::vector<T> read(void const* p, std::size_t n) {
    std::vector<T> v(n);
    if (n) {
        EXPECT_EQ(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    }
    return v;
}

Store read(Beams const& b) {
    csk::BeamArrays<RgbBeam> const a = b.arrays();
    return {read<Header>(a.headers, a.count), read<RgbBeam>(a.records, a.count),
            read<PhotonTime>(a.times, a.times ? a.count : 0)};
}

// The wave's appends so far, past the slots too.
uint64_t appended(Beams const& b) {
    return read<uint64_t>(b.slots().count, 1)[0];
}

// w appended on s's CUDA device, made current, by s's stream, through b's slots as they are.
class OnDevice {
  public:
    OnDevice(Beams const& b, std::vector<Appended> const& w, Stream const& s) {
        EXPECT_EQ(cudaSetDevice(s.device), cudaSuccess);
        std::size_t const bytes = w.size() * sizeof(Appended);
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&p_), bytes), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(p_, w.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        queue_appends(b.slots(), p_, static_cast<uint32_t>(w.size()), s.s);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    OnDevice(OnDevice const&) = delete;
    OnDevice& operator=(OnDevice const&) = delete;
    ~OnDevice() { EXPECT_EQ(cudaFree(p_), cudaSuccess); }

  private:
    Appended* p_ = nullptr;
};

// A CPU beam map's arrays, built from a pass (any width the build sets is in its times).
std::vector<unsigned char> built(csk::Device const& cpu, csk::BeamDeposits<RgbBeam> const& pass) {
    csk::BeamMap m(cpu);
    EXPECT_TRUE(m.build(pass, 0.5f));
    csk::BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
    std::vector<unsigned char> b;
    auto const add = [&](void const* p, std::size_t bytes) {
        auto const* c = static_cast<unsigned char const*>(p);
        b.insert(b.end(), c, c + bytes);
    };
    add(v.headers, v.n * sizeof(Header));
    add(v.records, v.n * sizeof(RgbBeam));
    if (v.times)
        add(v.times, v.n * sizeof(PhotonTime));
    return b;
}

// The device's hook: cudaMalloc, with each allocation's bytes kept until its free.
struct Hook {
    std::map<void*, std::size_t> live;
    std::vector<std::size_t> made;

    static void* alloc(void* user, void*, std::size_t bytes, std::size_t) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        static_cast<Hook*>(user)->live[p] = bytes;
        static_cast<Hook*>(user)->made.push_back(bytes);
        return p;
    }
    static void free(void* user, void*, void* p, std::size_t bytes, std::size_t) {
        auto& live = static_cast<Hook*>(user)->live;
        EXPECT_EQ(live.count(p), 1u);
        EXPECT_EQ(live[p], bytes);
        live.erase(p);
        EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
    std::size_t bytes() const {
        std::size_t b = 0;
        for (auto const& kv : live)
            b += kv.second;
        return b;
    }
};

} // namespace

// D1: wave after wave, the store keeps the appended beams whose ends (timed: and t and h) are
// finite, each wave's in key order after the waves before it, bit for bit as appended
// (csk_reserved too); a compact ends the wave, so another adds nothing; Clear drops a wave's
// appends and empties the store.
TEST(GpuBeams, KeepsKeyOrderAcrossWaves) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    uint32_t const slots = 1000, sizes[] = {1000, 637, 1000, 1};
    for (bool const timed : {false, true}) {
        Beams b(gdev, gpu_desc(slots, timed, 4 * slots));
        ASSERT_TRUE(b);
        csk::BeamSlots<RgbBeam> const v = b.slots();
        EXPECT_EQ(v.n, slots);
        EXPECT_TRUE(v.headers && v.records && v.keys && v.count);
        EXPECT_EQ(v.times != nullptr, timed);
        Store want;
        uint32_t seed = 1;
        for (uint32_t const n : sizes) {
            std::vector<Appended> const w = wave(n, seed++);
            OnDevice const on_device(b, w, s);
            ASSERT_TRUE(b.compact());
            want.add(w, timed);
            EXPECT_EQ(appended(b), 0u);
            EXPECT_TRUE(b.compact());
            EXPECT_EQ(b.arrays().count, want.headers.size());
        }
        EXPECT_GT(want.headers.size(), slots);
        EXPECT_TRUE(read(b) == want) << "timed " << timed;
        {
            OnDevice const abandoned(b, wave(10, 99, true), s);
            ASSERT_TRUE(b.clear());
        }
        EXPECT_EQ(b.arrays().count, 0u);
        EXPECT_EQ(appended(b), 0u);
        EXPECT_TRUE(b.compact());
        EXPECT_EQ(b.arrays().count, 0u);
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// Waves downloaded into a beam pass's blocks give the pass what the host's pushes of the same
// beams, in key order, into the same blocks give, bit for bit (both maps built alike), and empty
// the store; only a beam pass of its record and timing takes it.
TEST(GpuBeams, DownloadIsTheHostsPushesInKeyOrder) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    if (!cpu.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device gdev = on(s, &cpu);
    uint32_t const slots = 1000, waves = 3;
    for (bool const timed : {false, true}) {
        Beams b(gdev, gpu_desc(slots, timed));
        csk::BeamDeposits<RgbBeam> from_gpu(cpu, cpu_desc(timed)), from_host(cpu, cpu_desc(timed));
        for (uint32_t k = 0; k < waves; ++k) {
            std::vector<Appended> const w = wave(slots, 100 + k);
            uint32_t const block = waves - 1 - k;
            {
                OnDevice const on_device(b, w, s);
                ASSERT_TRUE(b.compact());
            }
            ASSERT_TRUE(b.download(from_gpu, block));
            EXPECT_EQ(b.arrays().count, 0u);
            auto blk = from_host.block(block);
            for (Appended const& a : by_key(w))
                blk.push(a.b, a.record, a.t);
        }
        EXPECT_TRUE(b.download(from_gpu, 0)); // an empty store adds nothing
        EXPECT_GT(from_host.count(), int64_t{slots});
        EXPECT_EQ(from_gpu.count(), from_host.count());
        EXPECT_TRUE(built(cpu, from_gpu) == built(cpu, from_host)) << "timed " << timed;

        OnDevice const on_device(b, wave(8, 7, true), s);
        ASSERT_TRUE(b.compact());
        csk::BeamDeposits<RgbBeam> other_timing(cpu, cpu_desc(!timed));
        csk::BeamDeposits<float> other_record(cpu, cpu_desc(timed));
        for (CSKBeamDeposits p : {other_timing.get(), other_record.get(), CSKBeamDeposits{}}) {
            EXPECT_FALSE(cskBeamDepositsDownload(b.get(), p, 0));
            EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
        }
        EXPECT_EQ(b.arrays().count, 8u);
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cpu.error(), CSK_ERROR_NONE);
}

// D2: a wave that appends more beams than its slots keeps none and fails with
// CSK_ERROR_CAPACITY (a warning), the slots grown to hold it (at least doubled), the waves
// before it kept; appended anew it is kept. A store that cannot hold a wave grows, keeping its
// beams, by doubling.
TEST(GpuBeams, GrowsItsSlotsAndStore) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    CSKSeverity seen = CSK_SEVERITY_INFO;
    csk::GpuDeviceDesc gd;
    gd.cuda_device = s.device;
    gd.stream = s.s;
    gd.memory_budget = 0;
    gd.error = [](void* u, CSKError, CSKSeverity v, char const*) {
        *static_cast<CSKSeverity*>(u) = v;
    };
    gd.error_user = &seen;
    csk::Device gdev(gd);
    Beams b(gdev, gpu_desc(100, false, 100));
    ASSERT_TRUE(b);
    Store want;
    // appends of 50, 250 (slots to 250, store to 300), 300 (slots to 500, store to 600), 30
    // (store to 1200)
    uint32_t seed = 10;
    for (uint32_t const n : {50u, 250u, 300u, 30u}) {
        SCOPED_TRACE(testing::Message() << n << " beams");
        std::vector<Appended> const w = wave(n, seed++, true);
        uint32_t const before = b.slots().n;
        double const bytes = gdev.stat("memory.bytes");
        {
            OnDevice const on_device(b, w, s);
            if (n <= before) {
                ASSERT_TRUE(b.compact());
            } else {
                EXPECT_FALSE(b.compact());
                EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
                EXPECT_EQ(std::exchange(seen, CSK_SEVERITY_INFO), CSK_SEVERITY_WARNING);
                EXPECT_EQ(b.slots().n, std::max(n, 2 * before));
                EXPECT_EQ(appended(b), 0u);
                EXPECT_TRUE(read(b) == want);
            }
        }
        if (n > before) {
            OnDevice const again(b, w, s);
            ASSERT_TRUE(b.compact());
        }
        want.add(w, false);
        EXPECT_TRUE(read(b) == want);
        if (n == 30) { // the store's alone, 600 to 1200
            EXPECT_EQ(gdev.stat("memory.bytes") - bytes,
                      600.0 * (sizeof(Header) + sizeof(RgbBeam)));
        }
    }
    EXPECT_EQ(b.slots().n, 500u);
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(seen, CSK_SEVERITY_INFO);
}

// One wave past CUB's one-tile sort (256 x 19 keys) and select (1280): its multi-pass 64-bit sort
// and the select's look-back across tiles keep it in key order.
TEST(GpuBeams, KeepsKeyOrderAcrossCubsTiles) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    uint32_t const n = (1u << 17) + 3;
    for (bool const timed : {false, true}) {
        Beams b(gdev, gpu_desc(n, timed));
        ASSERT_TRUE(b);
        std::vector<Appended> const w = wave(n, 40 + timed);
        OnDevice const on_device(b, w, s);
        ASSERT_TRUE(b.compact());
        Store want;
        want.add(w, timed);
        EXPECT_TRUE(read(b) == want) << "timed " << timed;
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// Records whose size is no multiple of 4 B, copied by bytes, and none (record_bytes 0), in slots
// the host fills: kept bit for bit in key order, then downloaded into a beam pass of those records.
TEST(GpuBeams, KeepsRecordsOfAnySizeOrNone) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    uint32_t const n = 1000;
    std::vector<Appended> const w = wave(n, 50, true);
    std::vector<Header> headers;
    std::vector<uint64_t> keys;
    for (Appended const& a : w) {
        headers.push_back(a.b);
        keys.push_back(a.key);
    }
    std::vector<Appended> const sorted = by_key(w);
    for (uint32_t const rb : {6u, 0u}) {
        CSKDepositsDesc bd;
        cskDepositsDescInit(&bd);
        bd.slots = n;
        bd.record_bytes = rb;
        csk::Handle<CSKBeamDeposits, cskRetainBeamDeposits, cskReleaseBeamDeposits> const b(
            cskNewBeamDeposits(gdev.get(), &bd));
        CSKGpuBeamSlots v{};
        ASSERT_TRUE(cskBeamDepositsGetSlots(b.get(), &v));
        EXPECT_EQ(v.records != nullptr, rb != 0);
        // Slot i's record: the first rb bytes of w[i]'s.
        auto const bytes = [&](std::vector<Appended> const& from) {
            std::vector<uint8_t> r;
            for (Appended const& a : from) {
                auto const* p = reinterpret_cast<uint8_t const*>(&a.record);
                r.insert(r.end(), p, p + rb);
            }
            return r;
        };
        std::vector<uint8_t> const records = bytes(w), want_records = bytes(sorted);
        uint64_t const count = n;
        ASSERT_EQ(cudaMemcpy(v.headers, headers.data(), n * sizeof(Header), cudaMemcpyHostToDevice),
                  cudaSuccess);
        if (rb) {
            ASSERT_EQ(cudaMemcpy(v.records, records.data(), records.size(), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
        ASSERT_EQ(cudaMemcpy(v.keys, keys.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(v.count, &count, sizeof(count), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_TRUE(cskBeamDepositsCompact(b.get()));

        CSKGpuBeamArrays a{};
        ASSERT_TRUE(cskBeamDepositsGetArrays(b.get(), &a));
        EXPECT_EQ(a.count, n);
        EXPECT_EQ(a.record_bytes, rb);
        EXPECT_EQ(a.records != nullptr, rb != 0);
        std::vector<Header> want_headers;
        for (Appended const& x : sorted)
            want_headers.push_back(x.b);
        std::vector<Header> const got = read<Header>(a.headers, a.count);
        EXPECT_EQ(std::memcmp(got.data(), want_headers.data(), n * sizeof(Header)), 0) << rb;
        EXPECT_TRUE(read<uint8_t>(a.records, std::size_t{a.count} * rb) == want_records) << rb;

        CSKDepositsDesc pd;
        cskDepositsDescInit(&pd);
        pd.record_bytes = rb;
        csk::Handle<CSKBeamDeposits, cskRetainBeamDeposits, cskReleaseBeamDeposits> const pass(
            cskNewBeamDeposits(cpu.get(), &pd));
        ASSERT_TRUE(cskBeamDepositsDownload(b.get(), pass.get(), 0));
        EXPECT_EQ(cskBeamDepositsGetCount(pass.get()), int64_t{n});
        ASSERT_TRUE(cskBeamDepositsGetArrays(b.get(), &a));
        EXPECT_EQ(a.count, 0u);
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cpu.error(), CSK_ERROR_NONE);
}

// The device accounts for the slots (header, record, time, key, the sort's key and indices, the
// select's index), the store (header, record and time a beam of its capacity), the count word
// and CUB's scratch, every byte through the host's hook: per slot 164 B for csk::RgbBeam at the
// default capacity, 16 B more timed. A budget short of them refuses the beams, holding nothing.
TEST(GpuBeams, MemoryIsTheSlotsTheStoreAndCubsScratch) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    Hook hook;
    csk::GpuDeviceDesc gd;
    gd.stream = s.s;
    gd.memory_budget = 0;
    gd.alloc = Hook::alloc;
    gd.free = Hook::free;
    gd.alloc_user = &hook;
    csk::Device gdev(gd);
    std::size_t const n = 1000, r = sizeof(RgbBeam), hb = sizeof(Header);
    for (bool const timed : {false, true}) {
        for (std::size_t const capacity : {std::size_t{0}, std::size_t{2500}}) {
            std::size_t const c = capacity ? capacity : n, t = timed ? sizeof(PhotonTime) : 0;
            std::multiset<std::size_t> want{hb * n, r * n, 8 * n, 8 * n,  4 * n,
                                            4 * n,  4 * n, 12,    hb * c, r * c};
            if (timed) {
                want.insert(t * n);
                want.insert(t * c);
            }
            hook.made.clear();
            std::size_t total = 0;
            {
                Beams b(gdev,
                        gpu_desc(static_cast<uint32_t>(n), timed, static_cast<int64_t>(capacity)));
                ASSERT_TRUE(b);
                std::multiset<std::size_t> made(hook.made.begin(), hook.made.end());
                ASSERT_EQ(made.size(), want.size() + 1);
                for (std::size_t x : want) {
                    ASSERT_TRUE(made.count(x)) << x;
                    made.erase(made.find(x));
                }
                std::size_t const scratch = *made.begin(); // CUB's
                EXPECT_GT(scratch, 0u);
                total = hook.bytes();
                EXPECT_EQ(gdev.stat("memory.bytes"), static_cast<double>(total));
                EXPECT_EQ(total - scratch, n * (hb + 28 + r + t) + 12 + c * (hb + r + t));
                if (!capacity) {
                    EXPECT_EQ((total - scratch - 12) / n, timed ? 180u : 164u);
                }
                OnDevice const on_device(b, wave(static_cast<uint32_t>(n), 9), s);
                ASSERT_TRUE(b.compact());
                EXPECT_EQ(hook.bytes(), total);
            }
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_TRUE(hook.live.empty());
            ASSERT_TRUE(gdev.set_memory_budget(static_cast<int64_t>(total) - 1));
            {
                Beams b(gdev,
                        gpu_desc(static_cast<uint32_t>(n), timed, static_cast<int64_t>(capacity)));
                EXPECT_FALSE(b);
                EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
            }
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_TRUE(hook.live.empty());
            ASSERT_TRUE(gdev.set_memory_budget(0));
        }
    }
}

// Plan-m3 GL11: each of the beams' allocations refused in turn holds nothing; a store or slots
// that cannot grow keep themselves and the wave, which a retry keeps, or, past the slots, finds
// CSK_ERROR_CAPACITY with no allocation more. Each with every later allocation refused too.
TEST(GpuBeams, EachRefusalLeavesItAsItWas) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(testing::Message() << "persistent " << persistent);
        Refuser r;
        r.persistent = persistent;
        csk::Device gdev = on(s, nullptr, &r);
        Beams b;
        // the slots' 8 (header, record, 2 keys, 3 indices, scratch), the count word, the store's 2
        EXPECT_EQ(each_refusal(
                      r, gdev,
                      [&] {
                          b = Beams(gdev, gpu_desc(100, false, 100));
                          return bool(b);
                      },
                      [&] { EXPECT_EQ(r.held, 0); }),
                  11);
        Store want;
        std::vector<Appended> const first = wave(80, 1, true), second = wave(60, 2, true);
        {
            OnDevice const on_device(b, first, s);
            ASSERT_TRUE(b.compact());
        }
        want.add(first, false);
        // the store's 2 arrays
        {
            OnDevice const on_device(b, second, s);
            EXPECT_EQ(each_refusal(
                          r, gdev, [&] { return b.compact(); },
                          [&] {
                              EXPECT_TRUE(read(b) == want);
                              EXPECT_EQ(appended(b), 60u);
                          }),
                      2);
        }
        want.add(second, false);
        EXPECT_TRUE(read(b) == want);
        // the slots' 8 (header, record, 2 keys, 3 indices, scratch), then none
        std::vector<Appended> const big = wave(150, 3, true);
        {
            OnDevice const on_device(b, big, s);
            for (int k = 1; k <= 9; ++k) {
                SCOPED_TRACE(testing::Message() << "allocation " << k);
                r.refuse = k;
                EXPECT_FALSE(b.compact());
                EXPECT_EQ(gdev.error(), k <= 8 ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_CAPACITY);
                EXPECT_EQ(r.refuse > 0, k > 8);
                r.refuse = 0;
                EXPECT_EQ(appended(b), k <= 8 ? 150u : 0u);
                EXPECT_EQ(b.slots().n, k <= 8 ? 100u : 200u);
                EXPECT_TRUE(read(b) == want);
            }
        }
        {
            OnDevice const again(b, big, s);
            ASSERT_TRUE(b.compact());
        }
        want.add(big, false);
        EXPECT_TRUE(read(b) == want);
        b = {};
        EXPECT_EQ(r.held, 0);
        EXPECT_EQ(r.allocs, r.frees);
    }
}

// Its desc's limits and its arguments; and with the host's CUDA error pending (plan-m5 GH3a), a
// Compact and a Download do nothing and fail with CSK_ERROR_DEVICE, leaving it pending.
TEST(GpuBeams, RefusesWhatItCannotHold) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    CSKDepositsDesc bd;
    cskDepositsDescInit(&bd);
    bd.record_bytes = sizeof(RgbBeam);
    for (uint32_t const slots : {0u, uint32_t{1} << 31}) {
        bd.slots = slots;
        EXPECT_EQ(cskNewBeamDeposits(gdev.get(), &bd), nullptr);
        EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    bd.slots = 8;
    bd.capacity = uint64_t{1} << 32;
    EXPECT_EQ(cskNewBeamDeposits(gdev.get(), &bd), nullptr);
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.capacity = 0;
    bd.size = 0;
    EXPECT_EQ(cskNewBeamDeposits(gdev.get(), &bd), nullptr);
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.size = sizeof(bd);
    EXPECT_EQ(cskNewBeamDeposits(gdev.get(), nullptr), nullptr);
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);

    Beams b(gdev, gpu_desc(8));
    CSKGpuBeamSlots slots{};
    CSKGpuBeamArrays arrays{};
    EXPECT_FALSE(cskBeamDepositsGetSlots(b.get(), nullptr));
    EXPECT_FALSE(cskBeamDepositsGetArrays(b.get(), nullptr));
    EXPECT_FALSE(cskBeamDepositsGetSlots(nullptr, &slots));
    EXPECT_FALSE(cskBeamDepositsGetArrays(nullptr, &arrays));
    EXPECT_FALSE(cskBeamDepositsCompact(nullptr));
    EXPECT_FALSE(cskBeamDepositsClear(nullptr));
    EXPECT_FALSE(cskBeamDepositsDownload(nullptr, nullptr, 0));
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);

    csk::BeamDeposits<RgbBeam> pass(cpu);
    OnDevice const on_device(b, wave(8, 10, true), s);
    auto const refused = [&](bool ok) {
        EXPECT_FALSE(ok);
        EXPECT_EQ(gdev.error(), CSK_ERROR_DEVICE);
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    };
    ASSERT_TRUE(host_error());
    refused(b.compact());
    EXPECT_EQ(b.arrays().count, 0u);
    EXPECT_EQ(appended(b), 8u);
    ASSERT_TRUE(b.compact());
    ASSERT_TRUE(host_error());
    refused(b.download(pass, 0));
    EXPECT_EQ(b.arrays().count, 8u);
    EXPECT_EQ(pass.count(), 0);
    ASSERT_TRUE(b.download(pass, 0));
    EXPECT_EQ(pass.count(), 8);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

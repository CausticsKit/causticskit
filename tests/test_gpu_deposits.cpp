// GPU photon deposits: deposits stored by device code through PhotonSlots::store
// (gpu_deposit.cu), compacted in slot order across waves and across CUB's tiles, records of any
// size or none, downloaded into a CPU pass as the host's own pushes, the capacity's failure until
// Clear, Clear after an abandoned wave, a Download whose copy fails keeping the store and one
// the pass refuses dropping it, the memory the device accounts for and the host copy its parent
// does, refusals, two GPUs downloading into one pass, a host's CUDA error pending, and runs of
// builds over a store.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_deposit.h"
#include "gpu_devices.h"

CSK_NAMESPACE_USE
using csk::PhotonNode;
using csk::PhotonSlots;
using csk::PhotonTime;
using csk::RgbPhoton;

namespace {

// n slots' deposits: about 3 in 4 stored, of which about 1 in 16 has a non-finite position, t
// or h. With `all`, every slot stored and finite.
std::vector<Stored> wave(uint32_t n, uint32_t seed, bool all = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    float const inf = std::numeric_limits<float>::infinity(),
                nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Stored> w(n);
    for (Stored& s : w) {
        s.d.pos = {u(rng), u(rng), u(rng)};
        s.d.radius = 0.25f + 0.125f * u(rng);
        s.d.host_bits = static_cast<uint16_t>(rng());
        s.record.dir = {u(rng), u(rng), u(rng)};
        s.record.flux = {u(rng) + 1.0f, u(rng) + 1.0f, u(rng) + 1.0f};
        s.record.guide = static_cast<uint32_t>(rng());
        s.record.light_pdf = u(rng) + 1.0f;
        s.t = {0.5f + 0.5f * u(rng), 0.5f + 0.25f * u(rng)};
        s.store = all || rng() % 4 != 0;
        switch (all ? 16 : rng() % 16) {
        case 0:
            s.d.pos.x = nan;
            break;
        case 1:
            s.d.pos.y = inf;
            break;
        case 2:
            s.d.pos.z = -inf;
            break;
        case 3:
            s.t.t = nan;
            break;
        case 4:
            s.t.h = inf;
            break;
        default:
            break;
        }
    }
    return w;
}

// What a CPU store keeps of a stored deposit (cskPhotonDepositsAppend).
bool kept(Stored const& s, bool timed) {
    auto const finite = [](float x) { return std::isfinite(x); };
    return s.store && finite(s.d.pos.x) && finite(s.d.pos.y) && finite(s.d.pos.z) &&
           (!timed || (finite(s.t.t) && finite(s.t.h)));
}

// The store's arrays, as the host reads them.
struct Store {
    std::vector<PhotonNode> nodes;
    std::vector<RgbPhoton> records;
    std::vector<PhotonTime> times;

    void add(Stored const& s, bool timed) {
        PhotonNode n;
        n.pos = s.d.pos;
        n.radius = s.d.radius;
        n.host_bits = s.d.host_bits;
        nodes.push_back(n);
        records.push_back(s.record);
        if (timed)
            times.push_back(s.t);
    }
    bool operator==(Store const& o) const {
        auto const same = [](auto const& a, auto const& b) {
            return a.size() == b.size() &&
                   (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
        };
        return same(nodes, o.nodes) && same(records, o.records) && same(times, o.times);
    }
};

template <class T> std::vector<T> read(void const* p, std::size_t n) {
    std::vector<T> v(n);
    if (n) {
        EXPECT_EQ(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    }
    return v;
}

Store read(csk::PhotonDeposits<RgbPhoton> const& dep) {
    csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
    return {read<PhotonNode>(a.nodes, a.count), read<RgbPhoton>(a.records, a.count),
            read<PhotonTime>(a.times, a.times ? a.count : 0)};
}

// Slots [0, n) of w stored on s's CUDA device, made current, by s's stream, as the host's device
// code stores them.
class OnDevice {
  public:
    OnDevice(csk::PhotonDeposits<RgbPhoton> const& dep, std::vector<Stored> const& w, uint32_t n,
             Stream const& s) {
        EXPECT_EQ(cudaSetDevice(s.device), cudaSuccess);
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&p_), w.size() * sizeof(Stored)),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpy(p_, w.data(), w.size() * sizeof(Stored), cudaMemcpyHostToDevice),
                  cudaSuccess);
        queue_stores(dep.slots(), p_, n, s.s);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    OnDevice(OnDevice const&) = delete;
    OnDevice& operator=(OnDevice const&) = delete;
    ~OnDevice() { EXPECT_EQ(cudaFree(p_), cudaSuccess); }

  private:
    Stored* p_ = nullptr;
};

// Every slot's flag, zero once compacted.
bool flags_clear(csk::PhotonDeposits<RgbPhoton> const& dep) {
    PhotonSlots<RgbPhoton> const s = dep.slots();
    for (uint8_t f : read<uint8_t>(s.stored, s.n))
        if (f)
            return false;
    return true;
}

// The map built from a pass: untimed by the deposits' own radii, which Knn would overwrite;
// timed by Knn, the only policy v1 builds timed deposits with.
Store built(csk::Device const& cpu, csk::PhotonDeposits<RgbPhoton> const& pass, bool timed) {
    csk::PhotonMap m(cpu);
    EXPECT_TRUE(m.build(pass, timed ? csk::Radius::knn(8, 1.0f) : csk::Radius::deposited()));
    CSKPhotonMapData d{};
    EXPECT_TRUE(cskPhotonMapGetData(m.get(), &d));
    Store s;
    auto const* nodes = reinterpret_cast<PhotonNode const*>(d.nodes);
    auto const* records = static_cast<RgbPhoton const*>(d.records);
    s.nodes.assign(nodes, nodes + d.count);
    s.records.assign(records, records + d.count);
    if (timed) {
        auto const* times = reinterpret_cast<PhotonTime const*>(d.times);
        s.times.assign(times, times + d.count);
    }
    return s;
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

// A store keeps, wave after wave, each wave's stored slots with a finite position (timed: and t and
// h) in slot order, bit for bit as stored; a compact zeroes the flags it read, so compacting a wave
// again adds nothing.
TEST(GpuDeposits, KeepsFiniteStoredSlotsInOrderAcrossWaves) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    uint32_t const slots = 1000, counts[] = {1000, 637, 1000, 1};
    for (bool const timed : {false, true}) {
        csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(slots, timed, 4 * slots));
        ASSERT_TRUE(dep);
        PhotonSlots<RgbPhoton> const v = dep.slots();
        EXPECT_EQ(v.n, slots);
        EXPECT_TRUE(v.nodes && v.records && v.stored);
        EXPECT_EQ(v.times != nullptr, timed);
        EXPECT_TRUE(flags_clear(dep));
        Store want;
        uint32_t seed = 1;
        for (uint32_t const count : counts) {
            std::vector<Stored> const w = wave(slots, seed++);
            OnDevice const stored(dep, w, count, s);
            ASSERT_TRUE(dep.compact(count));
            for (uint32_t i = 0; i < count; ++i)
                if (kept(w[i], timed))
                    want.add(w[i], timed);
            EXPECT_TRUE(dep.compact(count));
            EXPECT_EQ(dep.arrays().count, want.nodes.size());
            EXPECT_TRUE(flags_clear(dep));
        }
        EXPECT_GT(want.nodes.size(), slots);
        EXPECT_TRUE(read(dep) == want) << "timed " << timed;
        EXPECT_TRUE(dep.compact(0));
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// As above across many of CUB's select tiles (1280 indices in CCCL 3.5's default policy), whose
// look-back carries the kept count: a wave of about 2^20 slots compacted short of its last 5,
// which keep their flags, then after Clear a full one.
TEST(GpuDeposits, KeepsOrderAcrossCubsTiles) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    uint32_t const slots = (1u << 20) + 3, counts[] = {slots - 5, slots};
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(slots));
    ASSERT_TRUE(dep);
    uint32_t seed = 20;
    for (uint32_t const count : counts) {
        std::vector<Stored> const w = wave(slots, seed++);
        OnDevice const stored(dep, w, slots, s);
        ASSERT_TRUE(dep.compact(count));
        Store want;
        for (uint32_t i = 0; i < count; ++i)
            if (kept(w[i], false))
                want.add(w[i], false);
        EXPECT_TRUE(read(dep) == want);
        std::vector<uint8_t> flags(slots);
        for (uint32_t i = count; i < slots; ++i)
            flags[i] = static_cast<uint8_t>(w[i].store);
        EXPECT_TRUE(read<uint8_t>(dep.slots().stored, slots) == flags);
        ASSERT_TRUE(dep.clear());
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// Records whose size is no multiple of 4 B, copied by bytes, and none (record_bytes 0), in slots
// the host fills: kept bit for bit as stored, then downloaded into a pass of those records.
TEST(GpuDeposits, KeepsRecordsOfAnySizeOrNone) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    uint32_t const n = 1000;
    std::vector<Stored> const w = wave(n, 30);
    Store all;
    std::vector<uint8_t> flags;
    for (Stored const& d : w) {
        all.add(d, false);
        flags.push_back(d.store != 0);
    }
    for (uint32_t const rb : {6u, 0u}) {
        CSKDepositsDesc dd;
        cskDepositsDescInit(&dd);
        dd.slots = n;
        dd.record_bytes = rb;
        csk::Handle<CSKPhotonDeposits, cskRetainPhotonDeposits, cskReleasePhotonDeposits> const dep(
            cskNewPhotonDeposits(gdev.get(), &dd));
        CSKGpuPhotonSlots v{};
        ASSERT_TRUE(cskPhotonDepositsGetSlots(dep.get(), &v));
        EXPECT_EQ(v.records != nullptr, rb != 0);
        // Slot i's record: the first rb bytes of w[i]'s.
        std::vector<uint8_t> records, want_records;
        Store want;
        for (uint32_t i = 0; i < n; ++i) {
            auto const* r = reinterpret_cast<uint8_t const*>(&w[i].record);
            records.insert(records.end(), r, r + rb);
            if (kept(w[i], false)) {
                want.nodes.push_back(all.nodes[i]);
                want_records.insert(want_records.end(), r, r + rb);
            }
        }
        ASSERT_EQ(
            cudaMemcpy(v.nodes, all.nodes.data(), n * sizeof(PhotonNode), cudaMemcpyHostToDevice),
            cudaSuccess);
        if (rb) {
            ASSERT_EQ(cudaMemcpy(v.records, records.data(), records.size(), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
        ASSERT_EQ(cudaMemcpy(v.stored, flags.data(), n, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_TRUE(cskPhotonDepositsCompact(dep.get(), n));

        CSKGpuPhotonArrays a{};
        ASSERT_TRUE(cskPhotonDepositsGetArrays(dep.get(), &a));
        EXPECT_EQ(a.record_bytes, rb);
        EXPECT_EQ(a.records != nullptr, rb != 0);
        Store got;
        got.nodes = read<PhotonNode>(a.nodes, a.count);
        EXPECT_TRUE(got == want) << rb;
        EXPECT_TRUE(read<uint8_t>(a.records, std::size_t{a.count} * rb) == want_records) << rb;

        CSKDepositsDesc pd;
        cskDepositsDescInit(&pd);
        pd.record_bytes = rb;
        csk::Handle<CSKPhotonDeposits, cskRetainPhotonDeposits, cskReleasePhotonDeposits> const
            pass(cskNewPhotonDeposits(cpu.get(), &pd));
        ASSERT_TRUE(cskPhotonDepositsDownload(dep.get(), pass.get(), 0));
        EXPECT_EQ(cskPhotonDepositsGetCount(pass.get()), static_cast<int64_t>(want.nodes.size()));
        ASSERT_TRUE(cskPhotonDepositsGetArrays(dep.get(), &a));
        EXPECT_EQ(a.count, 0u);
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cpu.error(), CSK_ERROR_NONE);
}

// Waves downloaded into a pass's blocks give the pass the host's pushes of the same deposits into
// the same blocks give, bit for bit (both maps built alike), and empty the store.
TEST(GpuDeposits, DownloadIsTheHostsPushes) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s, &cpu);
    uint32_t const slots = 1000, waves = 4;
    for (bool const timed : {false, true}) {
        csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(slots, timed));
        csk::PhotonDeposits<RgbPhoton> from_gpu(cpu, cpu_desc(timed)),
            from_host(cpu, cpu_desc(timed));
        for (uint32_t k = 0; k < waves; ++k) {
            std::vector<Stored> const w = wave(slots, 100 + k);
            uint32_t const block = waves - 1 - k;
            OnDevice const stored(dep, w, slots, s);
            ASSERT_TRUE(dep.compact(slots));
            ASSERT_TRUE(dep.download(from_gpu, block));
            EXPECT_EQ(dep.arrays().count, 0u);
            auto b = from_host.block(block);
            for (Stored const& d : w)
                if (d.store)
                    b.push(d.d, d.record, d.t);
        }
        EXPECT_TRUE(dep.download(from_gpu, 0)); // an empty store adds nothing
        EXPECT_GT(from_host.count(), 2 * slots);
        EXPECT_EQ(from_gpu.count(), from_host.count());
        EXPECT_TRUE(built(cpu, from_gpu, timed) == built(cpu, from_host, timed))
            << "timed " << timed;
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cpu.error(), CSK_ERROR_NONE);
}

// Deposits on GPU devices on two CUDA devices, compacted and downloaded with the other's context
// current, which every call leaves current, into one pass in either order: the host's pushes of the
// same deposits into the same blocks, bit for bit. Each device holds its own.
TEST(GpuDeposits, TwoGpusDownloadIntoOnePass) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    csk::Device cpu(csk::DeviceDesc::defaults());
    Stream const s[2] = {Stream(0), Stream(1)};
    csk::Device const g[2] = {on(s[0], &cpu), on(s[1], &cpu)};
    CUcontext primary[2] = {};
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        primary[i] = current();
    }
    uint32_t const slots = 1000;
    csk::PhotonDeposits<RgbPhoton> dep[2] = {csk::PhotonDeposits<RgbPhoton>(g[0], gpu_desc(slots)),
                                             csk::PhotonDeposits<RgbPhoton>(g[1], gpu_desc(slots))};
    EXPECT_EQ(current(), primary[1]);
    csk::PhotonDeposits<RgbPhoton> from_gpu(cpu), from_host(cpu);
    uint32_t block = 0;
    for (int i : {0, 1, 1, 0}) {
        std::vector<Stored> const w = wave(slots, 300 + block);
        OnDevice const stored(dep[i], w, slots, s[i]);
        ASSERT_EQ(cuCtxSetCurrent(primary[1 - i]), CUDA_SUCCESS);
        ASSERT_TRUE(dep[i].compact(slots));
        ASSERT_TRUE(dep[i].download(from_gpu, block));
        EXPECT_EQ(current(), primary[1 - i]);
        auto b = from_host.block(block++);
        for (Stored const& d : w)
            if (d.store)
                b.push(d.d, d.record, d.t);
    }
    EXPECT_GT(from_host.count(), 2 * slots);
    EXPECT_EQ(from_gpu.count(), from_host.count());
    EXPECT_TRUE(built(cpu, from_gpu, false) == built(cpu, from_host, false));
    double const held = g[1].stat("memory.bytes");
    EXPECT_GT(g[0].stat("memory.bytes"), 0.0);
    dep[0] = {}; // released with device 1's context current
    EXPECT_EQ(current(), primary[1]);
    EXPECT_EQ(g[0].stat("memory.bytes"), 0.0);
    EXPECT_EQ(g[1].stat("memory.bytes"), held);
    EXPECT_EQ(g[0].error(), CSK_ERROR_NONE);
    EXPECT_EQ(g[1].error(), CSK_ERROR_NONE);
}

// A compact past the capacity fails the store as a whole, its wave's flags zeroed; Compact (with
// the error once, as an Append), Download and GetArrays fail until Clear or a build (below)
// empties it. A store filled to exactly its capacity has not failed.
TEST(GpuDeposits, CapacityFailsTheStoreUntilClear) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(8, false, 10));
    std::vector<Stored> const w = wave(8, 7, true);
    {
        OnDevice const stored(dep, w, 6, s);
        ASSERT_TRUE(dep.compact(8));
    }
    {
        OnDevice const stored(dep, w, 4, s);
        ASSERT_TRUE(dep.compact(8));
    }
    EXPECT_EQ(dep.arrays().count, 10u);
    {
        OnDevice const stored(dep, w, 1, s);
        EXPECT_FALSE(dep.compact(8));
        EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    }
    EXPECT_TRUE(flags_clear(dep));
    csk::PhotonDeposits<RgbPhoton> pass(cpu);
    EXPECT_FALSE(dep.compact(0));
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_FALSE(dep.download(pass, 0));
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    CSKGpuPhotonArrays a{};
    EXPECT_FALSE(cskPhotonDepositsGetArrays(dep.get(), &a));
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    EXPECT_EQ(dep.arrays().count, 0u);
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    EXPECT_EQ(pass.count(), 0);

    ASSERT_TRUE(dep.clear());
    EXPECT_EQ(dep.arrays().count, 0u);
    std::vector<Stored> const w2 = wave(8, 8, true);
    OnDevice const stored(dep, w2, 3, s);
    ASSERT_TRUE(dep.compact(8));
    Store want;
    for (uint32_t i = 0; i < 3; ++i)
        want.add(w2[i], false);
    EXPECT_TRUE(read(dep) == want);
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// A build over a failed store fails with its error and takes it, as a CPU store's does: the store
// is empty and fills again without a Clear. A refused build leaves it failed.
TEST(GpuDeposits, BuildTakesAFailedStore) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(8, false, 10));
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_NONE;
    csk::PhotonMap map(gdev, md);
    std::vector<Stored> const w = wave(8, 7, true);
    for (bool const fits : {true, false}) { // 8 + 8 past 10
        OnDevice const stored(dep, w, 8, s);
        ASSERT_EQ(dep.compact(8), fits);
    }
    ASSERT_TRUE(dep.failed());
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY); // the compact's
    EXPECT_FALSE(map.build(dep, csk::Radius::knn(65)));
    EXPECT_EQ(gdev.error(), CSK_ERROR_UNSUPPORTED);
    EXPECT_TRUE(dep.failed());
    EXPECT_FALSE(map.build(dep, csk::Radius::deposited()));
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    EXPECT_FALSE(dep.failed());
    EXPECT_EQ(dep.count(), 0);
    {
        OnDevice const stored(dep, w, 3, s);
        ASSERT_TRUE(dep.compact(8));
    }
    ASSERT_TRUE(map.build(dep, csk::Radius::deposited()));
    EXPECT_EQ(map.size(), 3u);
}

// A wave abandoned before its Compact leaves its flags set, which the next wave's Compact would
// take as its own; Clear zeroes them.
TEST(GpuDeposits, ClearForgetsAnAbandonedWave) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device gdev = on(s);
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(16));
    std::vector<Stored> const a = wave(16, 1, true), b = wave(16, 2, true);
    Store want;
    for (uint32_t i = 0; i < 5; ++i)
        want.add(b[i], false);
    for (bool const clear : {false, true}) {
        {
            OnDevice const abandoned(dep, a, 16, s);
        }
        if (clear) {
            ASSERT_TRUE(dep.clear());
        }
        OnDevice const stored(dep, b, 5, s);
        ASSERT_TRUE(dep.compact(16));
        EXPECT_EQ(dep.arrays().count, clear ? 5u : 16u);
        if (clear) {
            EXPECT_TRUE(read(dep) == want);
        }
        ASSERT_TRUE(dep.clear());
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// The host copy is the parent's, which accounts for it and keeps it. A Download whose copy fails
// keeps the store, which a retry into the same pass appends; one the pass refuses (past its
// capacity, or failed already: false at once, without an error, before the copy grows) drops it.
// The pass may be another CPU device's.
TEST(GpuDeposits, FailedCopyKeepsTheStoreRefusedAppendDropsIt) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device parent(csk::DeviceDesc::defaults()), other(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s, &parent);
    for (bool const timed : {false, true}) {
        csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(100, timed, 200));
        std::vector<Stored> const w = wave(100, 3, true);
        auto const compact = [&] {
            OnDevice const stored(dep, w, 100, s);
            return dep.compact(100);
        };
        ASSERT_TRUE(compact());
        double const copy =
            100.0 * (sizeof(PhotonNode) + sizeof(RgbPhoton) + (timed ? sizeof(PhotonTime) : 0));
        EXPECT_EQ(parent.stat("memory.bytes"), 0.0);

        csk::PhotonDeposits<RgbPhoton> pass(other, cpu_desc(timed));
        ASSERT_TRUE(parent.set_memory_budget(static_cast<int64_t>(copy) - 1));
        EXPECT_FALSE(dep.download(pass, 0));
        EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_EQ(dep.arrays().count, 100u);
        EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
        ASSERT_TRUE(parent.set_memory_budget(0));
        ASSERT_TRUE(dep.download(pass, 0));
        EXPECT_EQ(pass.count(), 100);
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(parent.stat("memory.bytes"), copy);

        csk::PhotonDeposits<RgbPhoton> small(other, cpu_desc(timed, 99));
        ASSERT_TRUE(compact());
        EXPECT_FALSE(dep.download(small, 0));
        EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
        EXPECT_EQ(dep.arrays().count, 0u);
        // Twice the copy's deposits, which the parent's budget would refuse the room for.
        ASSERT_TRUE(compact());
        ASSERT_TRUE(compact());
        ASSERT_TRUE(parent.set_memory_budget(static_cast<int64_t>(copy)));
        EXPECT_FALSE(dep.download(small, 0));
        EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(parent.stat("memory.bytes"), copy);
        ASSERT_TRUE(parent.set_memory_budget(0));
        EXPECT_EQ(small.count(), 0);
        EXPECT_EQ(pass.count(), 100);
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// Each allocation of a new deposits refused in turn (the slots' node, record and time arrays, flags
// and index, CUB's scratch, and the store's arrays) fails it, holding nothing; Compact allocates
// nothing (the creation's scratch serves any count up to the slots); a refused host copy, the
// parent's, fails the Download and keeps the store, which the next Download appends; a pass on the
// parent that refuses the append drops it. Each with every later allocation refused too.
TEST(GpuDeposits, EachRefusalCanBeRetried) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Refuser r;
    csk::Device const parent = r.parent(), cpu(csk::DeviceDesc::defaults());
    Stream s;
    csk::Device const gdev = on(s, &parent, &r);
    for (int const mode : {0, 1, 2, 3}) {
        bool const timed = mode & 1;
        r.persistent = mode > 1;
        auto const make = [&] {
            return csk::PhotonDeposits<RgbPhoton>(gdev, gpu_desc(100, timed));
        };
        auto const none = [&] {
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_EQ(r.allocs, r.frees);
        };
        EXPECT_EQ(
            each_refusal(r, gdev, [&] { return static_cast<bool>(make()); }, none), timed ? 9 : 7);
        csk::PhotonDeposits<RgbPhoton> dep = make();
        std::vector<Stored> const w = wave(100, 5, true);
        OnDevice const stored(dep, w, 100, s);
        EXPECT_EQ(each_refusal(r, gdev, [&] { return dep.compact(100); }, [] {}), 0);
        csk::PhotonDeposits<RgbPhoton> pass(cpu, cpu_desc(timed));
        auto const keeps = [&] {
            EXPECT_EQ(dep.arrays().count, 100u);
            EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
            EXPECT_EQ(pass.count(), 0);
        };
        EXPECT_EQ(each_refusal(r, gdev, [&] { return dep.download(pass, 0); }, keeps), 1);
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(pass.count(), 100);

        double const copy = parent.stat("memory.bytes");
        OnDevice const again(dep, w, 100, s);
        ASSERT_TRUE(dep.compact(100));
        csk::PhotonDeposits<RgbPhoton> refusing(parent, cpu_desc(timed));
        r.refuse = 1; // the pass's segment: the copy is held already
        EXPECT_FALSE(dep.download(refusing, 0));
        EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(parent.stat("memory.bytes"), copy);
        EXPECT_EQ(refusing.count(), 0);
        r.refuse = 0;
    }
    EXPECT_EQ(r.allocs, r.frees);
}

// The device accounts for the slots (node, record, flag, the select's 4 B index and time), the
// store (node, record and time a deposit of the capacity) and CUB's scratch, every byte through the
// host's hook; per slot 117 B for csk::RgbPhoton at the default capacity, 16 B more timed. A budget
// short of them refuses the deposits, holding nothing.
TEST(GpuDeposits, MemoryIsTheSlotsTheStoreAndCubsScratch) {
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
    std::size_t const n = 1000, r = sizeof(RgbPhoton);
    for (bool const timed : {false, true}) {
        for (std::size_t const capacity : {std::size_t{0}, std::size_t{2500}}) {
            std::size_t const c = capacity ? capacity : n, t = timed ? sizeof(PhotonTime) : 0;
            std::multiset<std::size_t> want{24 * n, r * n, n, 4 * (n + 1), 24 * c, r * c};
            if (timed) {
                want.insert(t * n);
                want.insert(t * c);
            }
            hook.made.clear();
            std::size_t total = 0;
            {
                csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(static_cast<uint32_t>(n), timed,
                                                                  static_cast<int64_t>(capacity)));
                ASSERT_TRUE(dep);
                std::multiset<std::size_t> made(hook.made.begin(), hook.made.end());
                ASSERT_EQ(made.size(), want.size() + 1);
                for (std::size_t b : want) {
                    ASSERT_EQ(made.count(b) >= 1, true) << b;
                    made.erase(made.find(b));
                }
                std::size_t const scratch = *made.begin(); // CUB's
                EXPECT_GT(scratch, 0u);
                total = hook.bytes();
                EXPECT_EQ(gdev.stat("memory.bytes"), static_cast<double>(total));
                EXPECT_EQ(total - scratch, n * (2 * (24 + r + t) + 5) + 4 + (c - n) * (24 + r + t));
                if (!capacity) {
                    EXPECT_EQ((total - scratch - 4) / n, timed ? 133u : 117u);
                }
                std::vector<Stored> const w = wave(static_cast<uint32_t>(n), 9);
                OnDevice const stored(dep, w, static_cast<uint32_t>(n), s);
                ASSERT_TRUE(dep.compact(static_cast<uint32_t>(n)));
                EXPECT_EQ(hook.bytes(), total);
            }
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_TRUE(hook.live.empty());
            ASSERT_TRUE(gdev.set_memory_budget(static_cast<int64_t>(total) - 1));
            {
                csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(static_cast<uint32_t>(n), timed,
                                                                  static_cast<int64_t>(capacity)));
                EXPECT_FALSE(dep);
                EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
            }
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_TRUE(hook.live.empty());
            ASSERT_TRUE(gdev.set_memory_budget(0));
        }
    }
}

TEST(GpuDeposits, RefusesWhatItCannotHold) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    CSKDepositsDesc dd;
    cskDepositsDescInit(&dd);
    dd.record_bytes = sizeof(RgbPhoton);
    for (uint32_t const slots : {0u, uint32_t{1} << 31}) {
        dd.slots = slots;
        EXPECT_EQ(cskNewPhotonDeposits(gdev.get(), &dd), nullptr);
        EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    dd.slots = 8;
    dd.capacity = uint64_t{1} << 32;
    EXPECT_EQ(cskNewPhotonDeposits(gdev.get(), &dd), nullptr);
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    dd.size = 0;
    EXPECT_EQ(cskNewPhotonDeposits(gdev.get(), &dd), nullptr);
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);

    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(8));
    EXPECT_FALSE(dep.compact(9));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(cskPhotonDepositsDownload(dep.get(), nullptr, 0));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    csk::PhotonDeposits<RgbPhoton> timed(cpu, cpu_desc(true));
    csk::PhotonDeposits<float> other(cpu);
    for (CSKPhotonDeposits p : {timed.get(), other.get()}) {
        EXPECT_FALSE(cskPhotonDepositsDownload(dep.get(), p, 0));
        EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_FALSE(cskPhotonDepositsGetSlots(dep.get(), nullptr));
    EXPECT_FALSE(cskPhotonDepositsGetArrays(dep.get(), nullptr));
    EXPECT_FALSE(cskPhotonDepositsCompact(nullptr, 0));
    EXPECT_FALSE(cskPhotonDepositsClear(nullptr));
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
}

// With a CUDA error of the host's pending (causticskit.h's head), a Compact of stored slots and the
// Download of a non-empty store do nothing and fail with CSK_ERROR_DEVICE, leaving it pending;
// Compact(0) and an empty store's Download make no CUDA call (cskPhotonDepositsCompact,
// cskPhotonDepositsDownload), so they succeed.
TEST(GpuDeposits, LeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream s;
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Device gdev = on(s);
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(8));
    csk::PhotonDeposits<RgbPhoton> pass(cpu);
    OnDevice const stored(dep, wave(8, 10, true), 8, s);
    auto const refused = [&](bool ok) {
        EXPECT_FALSE(ok);
        std::string m;
        EXPECT_EQ(gdev.error(&m), CSK_ERROR_DEVICE);
        EXPECT_NE(m.find("pending"), std::string::npos) << m;
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    };
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(dep.compact(0));
    EXPECT_TRUE(dep.download(pass, 0));
    refused(dep.compact(8));
    EXPECT_EQ(dep.arrays().count, 0u);
    EXPECT_TRUE(read<uint8_t>(dep.slots().stored, 8) == std::vector<uint8_t>(8, 1));
    ASSERT_TRUE(dep.compact(8));
    ASSERT_TRUE(host_error());
    refused(dep.download(pass, 0));
    EXPECT_EQ(dep.arrays().count, 8u);
    EXPECT_EQ(pass.count(), 0);
    ASSERT_TRUE(dep.download(pass, 0));
    EXPECT_EQ(pass.count(), 8);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// cskPhotonMapRunPasses: a store of 1000 deposits takes 5000 photons, a deposit each in waves of
// 256, in ranges halved until they fit (625), each retry a warning and no error, its Compact false
// meanwhile, however often the host calls it; each range's map holds the range's deposits, the
// store is emptied, and the next run starts at 625. A Knn run is one build, which the store's
// capacity fails as a whole, with one error from Compact and the run's. A build out of the
// device's memory is retried as the store; a CUDA error the host's trace, or its use before the
// last range, leaves pending fails the run, which leaves the map empty, and stays the host's.
// Refused: a timed store's Deposited radius; no photons calls nothing.
TEST(GpuDeposits, RunPassesHalveToTheStore) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    struct Said {
        std::atomic<int> warnings{0}, errors{0};
    } said;
    csk::DeviceDesc dd = csk::DeviceDesc::defaults();
    dd.error = [](void* u, CSKError, CSKSeverity severity, char const*) {
        auto& s = *static_cast<Said*>(u);
        ++(severity == CSK_SEVERITY_WARNING ? s.warnings : s.errors);
    };
    dd.error_user = &said;
    csk::Device cpu(dd);
    Stream s;
    csk::Device gdev = on(s, &cpu);
    uint32_t const slots = 256, n = 5000;
    csk::PhotonDeposits<RgbPhoton> dep(gdev, gpu_desc(slots, false, 1000));
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_NONE;
    csk::PhotonMap map(gdev, md);
    std::vector<Stored> const w = wave(n, 3, true);
    Stored* all = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&all), n * sizeof(Stored)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(all, w.data(), n * sizeof(Stored), cudaMemcpyHostToDevice), cudaSuccess);
    std::vector<std::pair<uint64_t, uint64_t>> traced, used;
    bool refused = false;
    uint64_t pending_at = n, pending_use_at = n; // the range whose trace or use leaves a CUDA
                                                 // error pending
    auto const run = [&](csk::PhotonDeposits<RgbPhoton>& d, csk::Radius const& r) {
        traced.clear();
        used.clear();
        refused = false;
        return map.run_passes(
            d, n, r,
            [&](uint64_t first, uint64_t last) {
                traced.emplace_back(first, last);
                for (uint64_t at = first; at < last; at += slots) {
                    auto const k = static_cast<uint32_t>(std::min<uint64_t>(slots, last - at));
                    queue_stores(d.slots(), all + at, k, s.s);
                    refused |= !d.compact(k); // and goes on
                }
                if (first == pending_at) {
                    EXPECT_TRUE(host_error());
                }
            },
            [&](uint64_t first, uint64_t last) {
                used.emplace_back(first, last);
                EXPECT_EQ(map.size(), last - first);
                if (first == pending_use_at) {
                    EXPECT_TRUE(host_error());
                }
            });
    };
    auto const covered = [&] {
        ASSERT_FALSE(used.empty());
        EXPECT_EQ(used.front().first, 0u);
        EXPECT_EQ(used.back().second, n);
        for (std::size_t i = 1; i < used.size(); ++i)
            EXPECT_EQ(used[i].first, used[i - 1].second);
    };
    ASSERT_TRUE(run(dep, csk::Radius::deposited()));
    EXPECT_TRUE(refused);
    EXPECT_EQ(said.warnings.load(), 3); // 5000, 2500 and 1250 overflow
    EXPECT_EQ(said.errors.load(), 0);
    EXPECT_EQ(traced.size(), 11u);
    ASSERT_EQ(used.size(), 8u);
    for (uint64_t i = 0; i < 8; ++i)
        EXPECT_EQ(used[i], std::make_pair(625 * i, 625 * (i + 1)));
    EXPECT_EQ(map.size(), 625u); // the last range's
    EXPECT_EQ(dep.arrays().count, 0u);
    ASSERT_TRUE(run(dep, csk::Radius::deposited()));
    EXPECT_FALSE(refused);
    EXPECT_EQ(traced.size(), 8u);
    EXPECT_EQ(said.warnings.load(), 3);

    EXPECT_FALSE(run(dep, csk::Radius::knn(8, 1.0f)));
    EXPECT_EQ(gdev.error(), CSK_ERROR_CAPACITY);
    EXPECT_EQ(said.errors.load(), 2); // the Compact's and the run's
    EXPECT_EQ(traced.size(), 1u);
    EXPECT_TRUE(used.empty());
    EXPECT_EQ(map.size(), 0u);

    // A store that holds the pass, and a budget the map's builds overflow until halved.
    csk::PhotonDeposits<RgbPhoton> whole(gdev, gpu_desc(slots, false, n));
    ASSERT_TRUE(
        gdev.set_memory_budget(static_cast<int64_t>(gdev.stat("memory.bytes")) + int64_t{24} * n));
    ASSERT_TRUE(run(whole, csk::Radius::deposited()));
    EXPECT_FALSE(refused);
    EXPECT_GT(said.warnings.load(), 3);
    EXPECT_EQ(said.errors.load(), 2);
    covered();
    EXPECT_LT(used.front().second, n);
    ASSERT_TRUE(gdev.set_memory_budget(0));

    pending_at = 625;
    EXPECT_FALSE(run(dep, csk::Radius::deposited()));
    std::string m;
    EXPECT_EQ(gdev.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(used.size(), 1u);
    EXPECT_EQ(map.size(), 0u);
    pending_at = n;
    pending_use_at = 0; // found by the next range's Clear
    EXPECT_FALSE(run(dep, csk::Radius::deposited()));
    EXPECT_EQ(gdev.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(used.size(), 1u);
    EXPECT_EQ(map.size(), 0u);
    pending_use_at = n;
    ASSERT_TRUE(run(dep, csk::Radius::deposited()));
    covered();

    bool called = false;
    auto const call = [&](uint64_t, uint64_t) { called = true; };
    EXPECT_TRUE(map.run_passes(dep, 0, csk::Radius::deposited(), call, call));
    csk::PhotonDeposits<RgbPhoton> timed(gdev, gpu_desc(slots, true, 1000));
    EXPECT_FALSE(map.run_passes(timed, n, csk::Radius::deposited(), call, call));
    EXPECT_EQ(gdev.error(), CSK_ERROR_UNSUPPORTED);
    EXPECT_FALSE(called);
    EXPECT_EQ(cudaFree(all), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

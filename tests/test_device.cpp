#include <causticskit/causticskit.hpp>
#include <causticskit/causticskit_gpu.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

CSK_NAMESPACE_USE

namespace {

// The physical RAM, read as the library reads it; 1 GiB where it does not.
int64_t automatic_budget() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    GlobalMemoryStatusEx(&m);
    return int64_t(m.ullTotalPhys);
#elif defined(__APPLE__)
    int64_t ram = 0;
    size_t len = sizeof(ram);
    sysctlbyname("hw.memsize", &ram, &len, nullptr, 0);
    return ram;
#elif defined(__linux__)
    return int64_t(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGESIZE);
#else
    return int64_t{1} << 30;
#endif
}

} // namespace

TEST(Device, Version) {
    EXPECT_EQ(cskGetVersion(), uint32_t(CSK_VERSION));
    EXPECT_STREQ(cskGetVersionString(), CSK_VERSION_STRING);
    EXPECT_TRUE(CSK_VERSION_GREATER_EQUAL(CSK_VERSION_MAJOR, CSK_VERSION_MINOR, 0));
    EXPECT_FALSE(CSK_VERSION_GREATER_EQUAL(CSK_VERSION_MAJOR, CSK_VERSION_MINOR + 1, 0));
}

TEST(Device, CreateAndSupports) {
    csk::Device d(csk::DeviceDesc::defaults());
    ASSERT_TRUE(d);
    EXPECT_EQ(d.supports("beams"), CSK_ENABLE_BEAMS != 0);
    EXPECT_FALSE(d.supports("no such feature"));
    EXPECT_EQ(d.error(), CSK_ERROR_NONE);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// "Unsupported without beams" (causticskit.h:564).
TEST(Device, BeamMapsNeedBeams) {
    csk::Device d(csk::DeviceDesc::defaults());
    if (d.supports("beams"))
        GTEST_SKIP() << "this build has beams";
    csk::BeamMap const m(d);
    EXPECT_FALSE(m);
    EXPECT_EQ(d.error(), CSK_ERROR_UNSUPPORTED);
}

TEST(Device, GpuNeedsTheGpuRuntime) {
    struct Seen {
        CSKError code = CSK_ERROR_NONE;
    } seen;
    csk::DeviceDesc dd;
    dd.error = [](void* u, CSKError c, CSKSeverity, char const*) {
        static_cast<Seen*>(u)->code = c;
    };
    dd.error_user = &seen;
    csk::Device d(dd);
    EXPECT_EQ(d.supports("gpu"), CSK_ENABLE_GPU != 0);
#if !CSK_ENABLE_GPU
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    EXPECT_EQ(cskNewGpuDevice(d.get(), &gd), nullptr);
    EXPECT_EQ(seen.code, CSK_ERROR_UNSUPPORTED);
    EXPECT_EQ(cskGetDeviceError(nullptr, nullptr), CSK_ERROR_UNSUPPORTED);
    EXPECT_EQ(cskNewGpuDevice(nullptr, &gd), nullptr);
    EXPECT_EQ(cskGetDeviceError(nullptr, nullptr), CSK_ERROR_UNSUPPORTED);
    CSKGpuMapDesc md;
    cskGpuMapDescInit(&md);
    seen.code = CSK_ERROR_NONE;
    EXPECT_EQ(cskNewGpuPhotonMap(d.get(), &md), nullptr);
    EXPECT_EQ(seen.code, CSK_ERROR_UNSUPPORTED);
    EXPECT_EQ(d.error(), CSK_ERROR_UNSUPPORTED);
    CSKGpuPhotonMapData data;
    EXPECT_FALSE(cskGpuPhotonMapGetData(nullptr, &data));
    seen.code = CSK_ERROR_NONE;
    EXPECT_EQ(cskNewGpuBeamMap(d.get(), &md), nullptr);
    EXPECT_EQ(seen.code, CSK_ERROR_UNSUPPORTED);
    EXPECT_EQ(d.error(), CSK_ERROR_UNSUPPORTED);
    CSKGpuBeamMapData beams;
    EXPECT_FALSE(cskGpuBeamMapGetData(nullptr, &beams));
#endif
    // A CPU device's guide refuses the GPU-only calls.
    seen = {};
    csk::Guide const guide(d);
    ASSERT_TRUE(guide);
    EXPECT_FALSE(cskGuideDiscard(guide.get()));
    EXPECT_EQ(seen.code, CSK_ERROR_INVALID_OPERATION);
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_FALSE(cskGuideUpload(guide.get(), guide.get(), CSK_GPU_GUIDE_EMISSION));
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_FALSE(cskGuideCollect(guide.get(), guide.get(), 0));
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_OPERATION);
    // GPU deposits need a GPU device, which only the GPU runtime makes.
    CSKError const want = CSK_ENABLE_GPU ? CSK_ERROR_INVALID_ARGUMENT : CSK_ERROR_UNSUPPORTED;
    seen = {};
    CSKGpuDepositsDesc deposits;
    cskGpuDepositsDescInit(&deposits);
    deposits.slots = 1;
    EXPECT_EQ(cskNewGpuDeposits(d.get(), &deposits), nullptr);
    EXPECT_EQ(seen.code, want);
    EXPECT_EQ(d.error(), want);
    // GPU beams likewise.
    seen = {};
    CSKGpuBeamsDesc beams_desc;
    cskGpuBeamsDescInit(&beams_desc);
    beams_desc.slots = 1;
    EXPECT_EQ(cskNewGpuBeams(d.get(), &beams_desc), nullptr);
    EXPECT_EQ(seen.code, want);
    EXPECT_EQ(d.error(), want);
}

TEST(Device, RefusesAnotherViewVersion) {
    struct Seen {
        CSKError code = CSK_ERROR_NONE;
    } seen;
    csk::DeviceDesc dd;
    dd.view_version = CSK_VIEW_VERSION + 1;
    dd.error = [](void* u, CSKError c, CSKSeverity, char const*) {
        static_cast<Seen*>(u)->code = c;
    };
    dd.error_user = &seen;
    EXPECT_EQ(cskNewDevice(&dd), nullptr);
    EXPECT_EQ(seen.code, CSK_ERROR_VERSION_MISMATCH);
}

TEST(Device, RefusesUninitializedDesc) {
    CSKDeviceDesc dd{};
    EXPECT_EQ(cskNewDevice(&dd), nullptr);
    EXPECT_EQ(cskGetDeviceError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cskNewDevice(nullptr), nullptr);
}

// Without a callback, the creation error is the thread's (Embree, OIDN).
TEST(Device, CreationErrorWithoutCallback) {
    csk::DeviceDesc dd;
    dd.view_version = CSK_VIEW_VERSION + 1;
    csk::Device d(dd);
    EXPECT_FALSE(d);
    std::string m;
    EXPECT_EQ(d.error(&m), CSK_ERROR_VERSION_MISMATCH);
    EXPECT_FALSE(m.empty());
    EXPECT_EQ(d.error(), CSK_ERROR_NONE); // cleared

    csk::DeviceDesc neg;
    neg.memory_budget = -2;
    EXPECT_FALSE(csk::Device(neg));
    EXPECT_EQ(cskGetDeviceError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
}

TEST(Device, RetainRelease) {
    csk::Device a(csk::DeviceDesc::defaults());
    csk::Device b = a; // retains
    a = csk::Device();
    EXPECT_TRUE(b);
    EXPECT_EQ(b.error(), CSK_ERROR_NONE);
}

TEST(Device, MemoryBudget) {
    EXPECT_EQ(csk::DeviceDesc().memory_budget, CSK_MEMORY_BUDGET_AUTO);
    int64_t const values[] = {CSK_MEMORY_BUDGET_AUTO, 0, 12345};
    for (int64_t created : values) {
        csk::DeviceDesc dd;
        dd.memory_budget = created;
        csk::Device d(dd);
        ASSERT_TRUE(d);
        EXPECT_EQ(d.stat("memory.budget"), double(created < 0 ? automatic_budget() : created));
        for (int64_t set : values) {
            EXPECT_TRUE(d.set_memory_budget(set));
            EXPECT_EQ(d.stat("memory.budget"), double(set < 0 ? automatic_budget() : set));
        }
        EXPECT_FALSE(d.set_memory_budget(-2));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(d.stat("memory.budget"), 12345.0); // unchanged
    }
    EXPECT_FALSE(cskDeviceSetMemoryBudget(nullptr, 0));
}

// A budget applies to later reservations: what is held stays, and above the budget nothing
// more is taken until it is raised.
TEST(Device, MemoryBudgetAppliesToLaterReservations) {
    csk::DeviceDesc dd;
    dd.memory_budget = 0;
    csk::Device d(dd);
    auto const push = [](csk::PhotonPass<uint32_t> const& p) {
        auto b = p.block(0);
        b.push(csk::Deposit{}, 1u);
        return b.flush();
    };
    csk::PhotonPass<uint32_t> const held(d, 10);
    ASSERT_TRUE(push(held));
    double const bytes = d.stat("memory.bytes");
    ASSERT_GT(bytes, 0.0);

    EXPECT_TRUE(d.set_memory_budget(int64_t(bytes) / 2));
    EXPECT_EQ(d.stat("memory.bytes"), bytes);
    csk::PhotonPass<uint32_t> const refused(d, 10);
    EXPECT_FALSE(push(refused));
    EXPECT_EQ(d.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(csk::PhotonPass<uint32_t>(d).capacity(), 0); // no headroom

    EXPECT_TRUE(d.set_memory_budget(2 * int64_t(bytes)));
    EXPECT_TRUE(push(csk::PhotonPass<uint32_t>(d, 10)));
    EXPECT_TRUE(push(held));
    EXPECT_EQ(d.stat("memory.bytes"), 2 * bytes);
}

// Maps and guides take their generations from one counter, whatever their device: no two
// share one, and objects made after others are destroyed take none of theirs, so a cache
// keyed on a generation (a GPU upload's) never takes one map for another.
TEST(Device, MapsAndGuidesNeverShareAGeneration) {
    csk::Device const devices[2] = {csk::Device(csk::DeviceDesc()), csk::Device(csk::DeviceDesc())};
    CSKEmitter const emitter{0, 0};
    float const power = 1.0f;
    std::set<uint32_t> seen;
    auto const next = [&](uint32_t& last, uint32_t g) {
        EXPECT_GT(g, last);
        EXPECT_TRUE(seen.insert(g).second) << g;
        last = g;
    };
    for (int round = 0; round < 2; ++round) { // the second round's objects are new
        csk::PhotonMap maps[2] = {csk::PhotonMap(devices[0]), csk::PhotonMap(devices[1])};
        csk::Guide guides[2] = {csk::Guide(devices[0]), csk::Guide(devices[1])};
#if CSK_ENABLE_BEAMS
        csk::BeamMap beams[2] = {csk::BeamMap(devices[0]), csk::BeamMap(devices[1])};
#endif
        uint32_t last[6] = {};
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 2; ++i) {
                ASSERT_TRUE(
                    maps[i].build(csk::PhotonPass<uint32_t>(devices[i]), csk::Radius::knn()));
                next(last[i], maps[i].generation());
                ASSERT_TRUE(guides[i].build(csk::GuideDesc::power(&emitter, 1, &power)));
                CSKGuideData d{};
                ASSERT_TRUE(cskGuideGetData(guides[i].get(), &d));
                next(last[2 + i], d.generation);
#if CSK_ENABLE_BEAMS
                ASSERT_TRUE(beams[i].build(csk::BeamPass<uint32_t>(devices[i]),
                                           std::numeric_limits<float>::infinity()));
                next(last[4 + i], beams[i].generation());
#endif
            }
    }
}

// Maps and guides built on several threads at once, each thread on its own device, still take
// generations no other has had, each object's growing: the counter is shared state, which
// CI's TSan job checks here.
TEST(Device, ThreadsBuildingAtOnceNeverShareAGeneration) {
    constexpr size_t kThreads = 4, kBuilds = 100;
    CSKEmitter const emitter{0, 0};
    float const power = 1.0f;
    struct Seen {
        std::vector<uint32_t> map, guide;
    };
    std::vector<Seen> got(kThreads);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < kThreads; ++t)
        ts.emplace_back([&, t] {
            csk::Device const dev(csk::DeviceDesc::defaults());
            csk::PhotonMap map(dev);
            csk::Guide guide(dev);
            for (size_t k = 0; k < kBuilds; ++k) {
                CSKGuideData d{};
                if (!map.build(csk::PhotonPass<uint32_t>(dev), csk::Radius::knn()) ||
                    !guide.build(csk::GuideDesc::power(&emitter, 1, &power)) ||
                    !cskGuideGetData(guide.get(), &d))
                    return;
                got[t].map.push_back(map.generation());
                got[t].guide.push_back(d.generation);
            }
        });
    for (std::thread& t : ts)
        t.join();
    std::set<uint32_t> seen;
    for (Seen const& s : got)
        for (std::vector<uint32_t> const* g : {&s.map, &s.guide}) {
            ASSERT_EQ(g->size(), kBuilds);
            EXPECT_TRUE(std::is_sorted(g->begin(), g->end())); // strictly, being unique
            for (uint32_t x : *g)
                EXPECT_TRUE(seen.insert(x).second) << x;
        }
}

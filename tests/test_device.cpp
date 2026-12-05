#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#if defined(__linux__)
#include <unistd.h>
#endif

OC_NAMESPACE_USE

namespace {

// mr-sanders' max(RAM / 4, 1 GiB), RAM read by sysconf here; 1 GiB where the library does not
// read it.
int64_t automatic_budget() {
    int64_t mb = 0;
#if defined(__linux__)
    mb = int64_t(sysconf(_SC_PHYS_PAGES)) * int64_t(sysconf(_SC_PAGESIZE)) / (1 << 20);
#endif
    return std::max((mb / 4) << 20, int64_t{1} << 30);
}

} // namespace

TEST(Device, Version) {
    EXPECT_EQ(ocGetVersion(), uint32_t(OC_VERSION));
    EXPECT_STREQ(ocGetVersionString(), OC_VERSION_STRING);
    EXPECT_TRUE(OC_VERSION_GREATER_EQUAL(OC_VERSION_MAJOR, OC_VERSION_MINOR, 0));
    EXPECT_FALSE(OC_VERSION_GREATER_EQUAL(OC_VERSION_MAJOR, OC_VERSION_MINOR + 1, 0));
}

TEST(Device, CreateAndSupports) {
    oc::Device d(oc::DeviceDesc::defaults());
    ASSERT_TRUE(d);
    EXPECT_EQ(d.supports("beams"), OC_ENABLE_BEAMS != 0);
    EXPECT_FALSE(d.supports("no such feature"));
    EXPECT_EQ(d.error(), OC_ERROR_NONE);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// "Unsupported without beams" (opencaustics.h:539).
TEST(Device, BeamMapsNeedBeams) {
    oc::Device d(oc::DeviceDesc::defaults());
    if (d.supports("beams"))
        GTEST_SKIP() << "this build has beams";
    oc::BeamMap const m(d);
    EXPECT_FALSE(m);
    EXPECT_EQ(d.error(), OC_ERROR_UNSUPPORTED);
}

TEST(Device, GpuNeedsTheGpuRuntime) {
    struct Seen {
        OCError code = OC_ERROR_NONE;
    } seen;
    oc::DeviceDesc dd;
    dd.error = [](void* u, OCError c, OCSeverity, char const*) { static_cast<Seen*>(u)->code = c; };
    dd.error_user = &seen;
    oc::Device d(dd);
    EXPECT_EQ(d.supports("gpu"), OC_ENABLE_GPU != 0);
#if !OC_ENABLE_GPU
    OCGpuDeviceDesc gd;
    ocGpuDeviceDescInit(&gd);
    EXPECT_EQ(ocNewGpuDevice(d.get(), &gd), nullptr);
    EXPECT_EQ(seen.code, OC_ERROR_UNSUPPORTED);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_UNSUPPORTED);
    EXPECT_EQ(ocNewGpuDevice(nullptr, &gd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_UNSUPPORTED);
    OCGpuMapDesc md;
    ocGpuMapDescInit(&md);
    seen.code = OC_ERROR_NONE;
    EXPECT_EQ(ocNewGpuPhotonMap(d.get(), &md), nullptr);
    EXPECT_EQ(seen.code, OC_ERROR_UNSUPPORTED);
    EXPECT_EQ(d.error(), OC_ERROR_UNSUPPORTED);
    OCGpuPhotonMapData data;
    EXPECT_FALSE(ocGpuPhotonMapGetData(nullptr, &data));
    seen.code = OC_ERROR_NONE;
    EXPECT_EQ(ocNewGpuBeamMap(d.get(), &md), nullptr);
    EXPECT_EQ(seen.code, OC_ERROR_UNSUPPORTED);
    OCGpuBeamMapData beams;
    EXPECT_FALSE(ocGpuBeamMapGetData(nullptr, &beams));
#endif
    // A GPU guide needs a GPU device, which only the GPU runtime makes.
    seen = {};
    EXPECT_EQ(ocNewGpuGuide(d.get()), nullptr);
    OCError const want = OC_ENABLE_GPU ? OC_ERROR_INVALID_ARGUMENT : OC_ERROR_UNSUPPORTED;
    EXPECT_EQ(seen.code, want);
    EXPECT_EQ(d.error(), want);
    // GPU deposits likewise.
    seen = {};
    OCGpuDepositsDesc deposits;
    ocGpuDepositsDescInit(&deposits);
    deposits.slots = 1;
    EXPECT_EQ(ocNewGpuDeposits(d.get(), &deposits), nullptr);
    EXPECT_EQ(seen.code, want);
    EXPECT_EQ(d.error(), want);
}

TEST(Device, RefusesAnotherViewVersion) {
    struct Seen {
        OCError code = OC_ERROR_NONE;
    } seen;
    oc::DeviceDesc dd;
    dd.view_version = OC_VIEW_VERSION + 1;
    dd.error = [](void* u, OCError c, OCSeverity, char const*) { static_cast<Seen*>(u)->code = c; };
    dd.error_user = &seen;
    EXPECT_EQ(ocNewDevice(&dd), nullptr);
    EXPECT_EQ(seen.code, OC_ERROR_VERSION_MISMATCH);
}

TEST(Device, RefusesUninitializedDesc) {
    OCDeviceDesc dd{};
    EXPECT_EQ(ocNewDevice(&dd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewDevice(nullptr), nullptr);
}

// Without a callback, the creation error is the thread's (Embree, OIDN).
TEST(Device, CreationErrorWithoutCallback) {
    oc::DeviceDesc dd;
    dd.view_version = OC_VIEW_VERSION + 1;
    oc::Device d(dd);
    EXPECT_FALSE(d);
    std::string m;
    EXPECT_EQ(d.error(&m), OC_ERROR_VERSION_MISMATCH);
    EXPECT_FALSE(m.empty());
    EXPECT_EQ(d.error(), OC_ERROR_NONE); // cleared

    oc::DeviceDesc neg;
    neg.memory_budget = -2;
    EXPECT_FALSE(oc::Device(neg));
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
}

TEST(Device, RetainRelease) {
    oc::Device a(oc::DeviceDesc::defaults());
    oc::Device b = a; // retains
    a = oc::Device();
    EXPECT_TRUE(b);
    EXPECT_EQ(b.error(), OC_ERROR_NONE);
}

TEST(Device, MemoryBudget) {
    EXPECT_EQ(oc::DeviceDesc().memory_budget, OC_MEMORY_BUDGET_AUTO);
    int64_t const values[] = {OC_MEMORY_BUDGET_AUTO, 0, 12345};
    for (int64_t created : values) {
        oc::DeviceDesc dd;
        dd.memory_budget = created;
        oc::Device d(dd);
        ASSERT_TRUE(d);
        EXPECT_EQ(d.stat("memory.budget"), double(created < 0 ? automatic_budget() : created));
        for (int64_t set : values) {
            EXPECT_TRUE(d.set_memory_budget(set));
            EXPECT_EQ(d.stat("memory.budget"), double(set < 0 ? automatic_budget() : set));
        }
        EXPECT_FALSE(d.set_memory_budget(-2));
        EXPECT_EQ(d.error(), OC_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(d.stat("memory.budget"), 12345.0); // unchanged
    }
    EXPECT_FALSE(ocDeviceSetMemoryBudget(nullptr, 0));
}

// A budget applies to later reservations: what is held stays, and above the budget nothing
// more is taken until it is raised.
TEST(Device, MemoryBudgetAppliesToLaterReservations) {
    oc::DeviceDesc dd;
    dd.memory_budget = 0;
    oc::Device d(dd);
    auto const push = [](oc::PhotonPass<uint32_t> const& p) {
        auto b = p.block(0);
        b.push(oc::Deposit{}, 1u);
        return b.flush();
    };
    oc::PhotonPass<uint32_t> const held(d, 10);
    ASSERT_TRUE(push(held));
    double const bytes = d.stat("memory.bytes");
    ASSERT_GT(bytes, 0.0);

    EXPECT_TRUE(d.set_memory_budget(int64_t(bytes) / 2));
    EXPECT_EQ(d.stat("memory.bytes"), bytes);
    oc::PhotonPass<uint32_t> const refused(d, 10);
    EXPECT_FALSE(push(refused));
    EXPECT_EQ(d.error(), OC_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(oc::PhotonPass<uint32_t>(d).capacity(), 0); // no headroom

    EXPECT_TRUE(d.set_memory_budget(2 * int64_t(bytes)));
    EXPECT_TRUE(push(oc::PhotonPass<uint32_t>(d, 10)));
    EXPECT_TRUE(push(held));
    EXPECT_EQ(d.stat("memory.bytes"), 2 * bytes);
}

// Maps and guides take their generations from one counter, whatever their device: no two
// share one, and objects made after others are destroyed take none of theirs, so a cache
// keyed on a generation (a GPU upload's) never takes one map for another.
TEST(Device, MapsAndGuidesNeverShareAGeneration) {
    oc::Device const devices[2] = {oc::Device(oc::DeviceDesc()), oc::Device(oc::DeviceDesc())};
    OCEmitter const emitter{0, 0};
    float const power = 1.0f;
    std::set<uint32_t> seen;
    auto const next = [&](uint32_t& last, uint32_t g) {
        EXPECT_GT(g, last);
        EXPECT_TRUE(seen.insert(g).second) << g;
        last = g;
    };
    for (int round = 0; round < 2; ++round) { // the second round's objects are new
        oc::PhotonMap maps[2] = {oc::PhotonMap(devices[0]), oc::PhotonMap(devices[1])};
        oc::Guide guides[2] = {oc::Guide(devices[0]), oc::Guide(devices[1])};
#if OC_ENABLE_BEAMS
        oc::BeamMap beams[2] = {oc::BeamMap(devices[0]), oc::BeamMap(devices[1])};
#endif
        uint32_t last[6] = {};
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 2; ++i) {
                ASSERT_TRUE(maps[i].build(oc::PhotonPass<uint32_t>(devices[i]), oc::Radius::knn()));
                next(last[i], maps[i].generation());
                ASSERT_TRUE(guides[i].build(oc::GuideDesc::power(&emitter, 1, &power)));
                OCGuideData d{};
                ASSERT_TRUE(ocGuideGetData(guides[i].get(), &d));
                next(last[2 + i], d.generation);
#if OC_ENABLE_BEAMS
                ASSERT_TRUE(beams[i].build(oc::BeamPass<uint32_t>(devices[i]),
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
    OCEmitter const emitter{0, 0};
    float const power = 1.0f;
    struct Seen {
        std::vector<uint32_t> map, guide;
    };
    std::vector<Seen> got(kThreads);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < kThreads; ++t)
        ts.emplace_back([&, t] {
            oc::Device const dev(oc::DeviceDesc::defaults());
            oc::PhotonMap map(dev);
            oc::Guide guide(dev);
            for (size_t k = 0; k < kBuilds; ++k) {
                OCGuideData d{};
                if (!map.build(oc::PhotonPass<uint32_t>(dev), oc::Radius::knn()) ||
                    !guide.build(oc::GuideDesc::power(&emitter, 1, &power)) ||
                    !ocGuideGetData(guide.get(), &d))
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

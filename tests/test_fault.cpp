// The device under allocation failure: every operator new on the calling thread fails
// while t_fail_new is set, and the countdown fails each allocation of a call in turn (PLAN.md
// 9, the Open PGL fork's method). Not built with the sanitizers, whose runtimes define new too.
#include <atomic>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "device.h"
#include "pass.h"
#include "support.h"
#if OC_ENABLE_BEAMS
#include <embree4/rtcore.h>
RTC_NAMESPACE_USE
#endif

OC_NAMESPACE_USE

namespace {
thread_local bool t_fail_new = false;
// The new that brings t_fail_at to 0 fails, and with t_persistent every later one too.
thread_local long t_fail_at = 0;
thread_local bool t_persistent = false;
thread_local long t_news = 0, t_live = 0; // this thread's calls, and its allocations not deleted
std::atomic<long> g_news{0};              // every thread's calls
} // namespace

void* operator new(std::size_t n) {
    ++t_news;
    g_news.fetch_add(1, std::memory_order_relaxed);
    if (t_fail_at > 0 && --t_fail_at == 0)
        t_fail_new = t_persistent;
    else if (!t_fail_new)
        if (void* p = std::malloc(n ? n : 1)) {
            ++t_live;
            return p;
        }
    throw std::bad_alloc();
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete" // this new is malloc, inlined or not
#endif
void operator delete(void* p) noexcept {
    if (p)
        --t_live;
    std::free(p);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
void operator delete(void* p, std::size_t) noexcept {
    operator delete(p);
}

namespace {

// Runs call with its k-th operator new on this thread failing (persistent: and every later
// one); whether it made a k-th. k = 0 fails none.
template <class F> bool failing(long k, bool persistent, F&& call) {
    t_persistent = persistent;
    t_fail_at = k;
    call();
    bool const hit = k > 0 && t_fail_at == 0;
    t_fail_at = 0;
    t_fail_new = false;
    return hit;
}

// SQLite's OOM loop (sqlite.org/testing.html 3.1), once failing only the k-th allocation and
// once every one from the k-th on: trial(k, persistent) runs a call so, checks it, and returns
// whether it failed one; k = 1, 2, ... until the call completes. A dry run first, as Embree's
// MemoryMonitorTest (tutorials/verify/verify.cpp), completes and makes what is made once per
// process. Returns the sites.
template <class Trial> long each_new(Trial&& trial) {
    trial(0, false);
    long sites[2] = {};
    for (bool const persistent : {false, true}) {
        long k = 1;
        for (;; ++k) {
            SCOPED_TRACE(testing::Message() << "k " << k << (persistent ? ", persistent" : ""));
            if (!trial(k, persistent))
                break;
        }
        sites[persistent] = k - 1;
    }
    EXPECT_EQ(sites[0], sites[1]);
    return sites[0];
}

double stat_of(OCDevice d, char const* name) {
    double v = -1.0;
    EXPECT_TRUE(ocDeviceGetStat(d, name, &v));
    return v;
}

// Every task on the calling thread, so the countdown sees each allocation.
OCDevice serial_device() {
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    desc.dispatch = octest::serial_dispatch;
    return ocNewDevice(&desc);
}

// One call on a fresh serial device: make(d) before it, the call, check(o, ok) for the
// object's documented state, then release(o). It fails with OC_ERROR_OUT_OF_MEMORY or not at
// all (opencaustics.h OCError; the slot's own allocation failing loses only the message),
// and the device holds no bytes after. Where check says the outcome is the library's alone,
// the call failed exactly when an allocation did, and every allocation the thread made is
// freed, as Embree's MemoryMonitorTest has its bytes return to 0.
template <class Make, class Call, class Check, class Release>
auto trial(Make make, Call call, Check check, Release release) {
    return [=](long k, bool persistent) {
        long const live = t_live;
        OCDevice const d = serial_device();
        auto o = make(d);
        bool ok = false;
        bool const hit = failing(k, persistent, [&] { ok = call(o); });
        EXPECT_EQ(ocGetDeviceError(d, nullptr), ok ? OC_ERROR_NONE : OC_ERROR_OUT_OF_MEMORY);
        bool const ours = check(o, ok);
        release(o);
        EXPECT_EQ(stat_of(d, "memory.bytes"), 0.0);
        ocReleaseDevice(d);
        if (ours) {
            EXPECT_EQ(ok, !hit);
            EXPECT_EQ(t_live, live);
        }
        return hit;
    };
}

} // namespace

// An error recorded without memory for its slot is kept as the thread's first, and dies
// with its device, so a device released unpolled cannot hide another device's.
TEST(Device, LostErrorsStayWithTheirDevice) {
    auto lose = [](OCDeviceImpl& d) {
        t_fail_new = true;
        d.record(OC_ERROR_OUT_OF_MEMORY, "lost");
        t_fail_new = false;
    };
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    char const* m = nullptr;
    {
        OCDeviceImpl a(desc);
        lose(a);
        a.record(OC_ERROR_INVALID_ARGUMENT, "later");
        EXPECT_EQ(a.take_error(&m), OC_ERROR_OUT_OF_MEMORY);
        EXPECT_STREQ(m, "(message lost: out of memory)");
        EXPECT_EQ(a.take_error(&m), OC_ERROR_NONE);
        lose(a); // still pending when a dies
    }
    OCDeviceImpl b(desc);
    lose(b);
    EXPECT_EQ(b.take_error(&m), OC_ERROR_OUT_OF_MEMORY);
}

// A thread that lost an error and exited unpolled does not hide later losses.
TEST(Device, LostErrorOfExitedThread) {
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    OCDeviceImpl d(desc);
    auto lose = [&d](OCError code) {
        t_fail_new = true;
        d.record(code, "lost");
        t_fail_new = false;
    };
    char const* m = nullptr;
    std::thread([&] { lose(OC_ERROR_OUT_OF_MEMORY); }).join();
    lose(OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(d.take_error(&m), OC_ERROR_INVALID_ARGUMENT);
    std::thread([&] {
        lose(OC_ERROR_CAPACITY);
        char const* m2 = nullptr;
        EXPECT_EQ(d.take_error(&m2), OC_ERROR_CAPACITY);
    }).join();
}

// An append whose chunk cannot be allocated fails the pass with OC_ERROR_OUT_OF_MEMORY and
// returns its bytes; the pass keeps what it held until take(), which throws. A budget of
// 64 KiB bounds the first chunk; lifted, the next append needs another.
TEST(Pass, RefusedChunkFailsThePass) {
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    desc.memory_budget = 1 << 16;
    OCDevice const d = ocNewDevice(&desc);
    OCPassDesc pd;
    ocPassDescInit(&pd);
    pd.capacity = 1 << 20;
    OCPass const p = ocNewPass(d, &pd);
    std::vector<OCPhotonHeader> const h(3000);
    ASSERT_TRUE(ocPassAppend(p, 0, h.data(), nullptr, nullptr, 100));
    ASSERT_TRUE(ocDeviceSetMemoryBudget(d, 0));
    double held = 0.0;
    ASSERT_TRUE(ocDeviceGetStat(d, "memory.bytes", &held));
    EXPECT_EQ(held, 16.0 + 100 * sizeof(OCPhotonHeader));
    t_fail_new = true;
    bool const ok = ocPassAppend(p, 0, h.data(), nullptr, nullptr, 3000);
    t_fail_new = false;
    EXPECT_FALSE(ok);
    EXPECT_EQ(ocGetDeviceError(d, nullptr), OC_ERROR_OUT_OF_MEMORY);
    EXPECT_TRUE(ocPassFailed(p));
    EXPECT_EQ(ocPassCount(p), 100);
    double bytes = 0.0;
    ASSERT_TRUE(ocDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, held);
    try {
        p->take();
        ADD_FAILURE() << "a failed pass was taken";
    } catch (oc::detail::Failure const& f) {
        EXPECT_EQ(f.code, OC_ERROR_OUT_OF_MEMORY);
    }
    ASSERT_TRUE(ocDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, 0.0);
    ocReleasePass(p);
    ocReleaseDevice(d);
}

// A run table whose chunk cannot be allocated returns its bytes, and the deposits stay
// charged until they are freed. A budget of their one segment leaves its chunk no room.
TEST(Pass, RefusedRunTableReturnsItsBytes) {
    double const held = 16.0 + 100 * sizeof(OCPhotonHeader);
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    desc.memory_budget = static_cast<int64_t>(held);
    OCDevice const d = ocNewDevice(&desc);
    OCPassDesc pd;
    ocPassDescInit(&pd);
    pd.capacity = 100;
    OCPass const p = ocNewPass(d, &pd);
    std::vector<OCPhotonHeader> const h(100);
    ASSERT_TRUE(ocPassAppend(p, 0, h.data(), nullptr, nullptr, 100));
    ASSERT_TRUE(ocDeviceSetMemoryBudget(d, 0));
    double bytes = 0.0;
    {
        OCPassImpl::Taken t = p->take();
        bool refused = false;
        t_fail_new = true;
        try {
            t.index();
        } catch (std::bad_alloc const&) {
            refused = true;
        }
        t_fail_new = false;
        EXPECT_TRUE(refused);
        ASSERT_TRUE(ocDeviceGetStat(d, "memory.bytes", &bytes));
        EXPECT_EQ(bytes, held);
    }
    ASSERT_TRUE(ocDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, 0.0);
    ocReleasePass(p);
    ocReleaseDevice(d);
}

// ------------------------------------------------- each allocation of a call, in turn
// Each bound counts the library's own allocations, which happen under every STL; a comment
// names those an STL may add.

// ocNewDevice: null, its error kept for ocGetDeviceError(NULL) (opencaustics.h), the
// default backend's arena included. AUTO's read of the RAM, on Linux only, may fail with it,
// which is RAM that cannot be read: 1 GiB (OC_MEMORY_BUDGET_AUTO). Elsewhere AUTO is 1 GiB
// without a read, so no failure may leave a device.
TEST(EveryNew, NewDevice) {
    OCDeviceDesc desc;
    ocDeviceDescInit(&desc);
    long const sites = each_new([&](long k, bool persistent) {
        long const live = t_live;
        OCDevice d = nullptr;
        bool const hit = failing(k, persistent, [&] { d = ocNewDevice(&desc); });
#if defined(__linux__)
        bool const fell_back = hit && d && stat_of(d, "memory.budget") == 0x1p30;
#else
        bool const fell_back = false;
#endif
        EXPECT_EQ(d == nullptr, hit && !fell_back);
        EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), d ? OC_ERROR_NONE : OC_ERROR_OUT_OF_MEMORY);
        ocReleaseDevice(d);
        EXPECT_EQ(t_live, live);
        return hit;
    });
    // The device, a node for each of the 14 summed stats, and the TBB arena. An STL may add
    // more: each name longer than its short-string buffer, MSVC's map its sentinel and its hash
    // table a sentinel and buckets, and on Linux the stream that reads the RAM.
    EXPECT_GE(sites, 15 + OC_TASKING_TBB);
}

// Each object's creation: null with the error set. MSVC's map adds a pass's sentinel.
TEST(EveryNew, NewObjects) {
    auto const created = [](auto make, auto release, bool ours = true) {
        struct O {
            OCDevice d;
            decltype(make(OCDevice{})) o;
        };
        return each_new(trial([](OCDevice d) { return O{d, nullptr}; },
                              [&](O& o) { return (o.o = make(o.d)) != nullptr; },
                              [&](O&, bool) { return ours; }, [&](O& o) { release(o.o); }));
    };
    OCPassDesc pd;
    ocPassDescInit(&pd);
    EXPECT_GE(created([&](OCDevice d) { return ocNewPass(d, &pd); }, ocReleasePass), 1);
    EXPECT_GE(created(ocNewPhotonMap, ocReleasePhotonMap), 1);
    EXPECT_GE(created([](OCDevice d) { return ocNewCullMask(d, 0.1f); }, ocReleaseCullMask), 2);
    EXPECT_GE(created(ocNewGuide, ocReleaseGuide), 2);
#if OC_ENABLE_BEAMS
    OCBeamMapDesc bd;
    ocBeamMapDescInit(&bd);
    RTCDevice const rtc = rtcNewDevice(nullptr);
    bd.rtc_device = rtc;
    EXPECT_GE(created([&](OCDevice d) { return ocNewBeamMap(d, &bd); }, ocReleaseBeamMap), 2);
    rtcReleaseDevice(rtc);
    // The library's own Embree device, whose failure it reads at rtcGetDeviceError(NULL), a slot
    // Embree makes once per thread. Embree 4.4.1's rtcNewDevice keeps an allocation or two after
    // some failed ones and goes on after others (os_init's read of /proc/meminfo, a stream's), so
    // only the outcome is checked.
    rtcGetDeviceError(nullptr);
    bd.rtc_device = nullptr;
    EXPECT_GE(created([&](OCDevice d) { return ocNewBeamMap(d, &bd); }, ocReleaseBeamMap, false),
              2);
#endif
}

// ocPassAppend: a new block, a new chunk and the list of full chunks, past the current chunk
// (budget lifted) or in a chunk of its own (budget just met). The pass fails as a whole: the
// append returns false and every later one too, holding only what it held (opencaustics.h)
// until take() throws. The append's block 0 sorts before the held deposits' block 1, so take()
// chains past the block a failure left empty.
TEST(EveryNew, PassAppend) {
    std::vector<OCPhotonHeader> const h(3000);
    // Lifted, or the bytes of both appends: a 16-byte segment header each, 24 bytes a deposit.
    for (int64_t const budget : {0, 2 * 16 + 3100 * 24}) {
        long const sites = each_new(trial(
            [&](OCDevice d) {
                OCPassDesc pd;
                ocPassDescInit(&pd);
                pd.capacity = 1 << 20;
                EXPECT_TRUE(ocDeviceSetMemoryBudget(d, 1 << 16));
                OCPass const p = ocNewPass(d, &pd);
                EXPECT_TRUE(ocPassAppend(p, 1, h.data(), nullptr, nullptr, 100));
                EXPECT_TRUE(ocDeviceSetMemoryBudget(d, budget));
                return std::pair{d, p};
            },
            [&](auto& o) { return ocPassAppend(o.second, 0, h.data(), nullptr, nullptr, 3000); },
            [&](auto& o, bool ok) {
                EXPECT_EQ(ocPassFailed(o.second), !ok);
                EXPECT_EQ(ocPassCount(o.second), ok ? 3100 : 100);
                if (!ok) {
                    EXPECT_FALSE(ocPassAppend(o.second, 0, h.data(), nullptr, nullptr, 1));
                    EXPECT_EQ(ocGetDeviceError(o.first, nullptr), OC_ERROR_NONE);
                    EXPECT_THROW(o.second->take(), oc::detail::Failure);
                }
                return true;
            },
            [](auto& o) { ocReleasePass(o.second); }));
        EXPECT_GE(sites, 3) << budget;
    }
}

// A failed build: false, the map empty and the pass's deposits taken (ocPhotonMapBuild).
// Knn over timed deposits with records, and Global over enough for the wide splits.
TEST(EveryNew, PhotonMapBuild) {
    for (uint32_t const n : {5000u, (1u << 17) + 1}) {
        bool const timed = n == 5000;
        octest::Rng rng{n};
        std::vector<OCPhotonHeader> h(n);
        std::vector<OCPhotonTime> t(n);
        std::vector<float> r(n);
        for (uint32_t i = 0; i < n; ++i) {
            oc::Vec3f const x = rng.box(0.0f, 1.0f);
            h[i] = {{x.x, x.y, x.z}, 0.0f, 0.0f, 0, 0};
            t[i] = {rng.u(), 0.0f};
        }
        OCRadiusDesc rd;
        ocRadiusDescInit(&rd);
        rd.policy = timed ? OC_RADIUS_KNN : OC_RADIUS_GLOBAL;
        rd.max_radius = 0.1f;
        rd.r0 = 0.01f;
        long const sites = each_new(trial(
            [&](OCDevice d) {
                OCPassDesc pd;
                ocPassDescInit(&pd);
                pd.timed = timed;
                pd.record_bytes = timed ? sizeof(float) : 0;
                OCPass const p = ocNewPass(d, &pd);
                EXPECT_TRUE(ocPassAppend(p, 0, h.data(), r.data(), t.data(), n));
                return std::pair{p, ocNewPhotonMap(d)};
            },
            [&](auto& o) { return ocPhotonMapBuild(o.second, o.first, &rd); },
            [&](auto& o, bool ok) {
                OCPhotonMapData data;
                EXPECT_TRUE(ocPhotonMapGetData(o.second, &data));
                EXPECT_EQ(data.count, ok ? n : 0);
                EXPECT_EQ(ocPassCount(o.first), 0);
                EXPECT_FALSE(ocPassFailed(o.first));
                return true;
            },
            [](auto& o) {
                ocReleasePhotonMap(o.second);
                ocReleasePass(o.first);
            }));
        // Knn: the map's nodes, records and times, the timed flags, and in each of the 5 chunks
        // (of up to 1024 deposits) a neighbour heap and two time-neighbour buffers. Global: the
        // nodes, the root's bounds and its selection's sample and counts. The run table is
        // claimed from the pass's chunk.
        EXPECT_GE(sites, timed ? 19 : 4) << n;
    }
}

// A failed build: false and the guide empty (ocGuideBuild). Power, and Pairs.
TEST(EveryNew, GuideBuild) {
    OCEmitter const emitters[2] = {{0, 0}, {1, 1}};
    OCCaster const casters[2] = {{7, {0.0f, 0.0f, 0.0f}, 1.0f}, {8, {2.0f, 0.0f, 0.0f}, 0.5f}};
    float const weights[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (OCGuideKind const kind : {OC_GUIDE_POWER, OC_GUIDE_PAIRS}) {
        OCGuideDesc desc;
        ocGuideDescInit(&desc);
        desc.kind = kind;
        desc.emitters = emitters;
        desc.n_emitters = 2;
        desc.casters = casters;
        desc.n_casters = 2;
        desc.weights = weights;
        desc.tile_res = 4;
        long const sites = each_new(trial(
            ocNewGuide, [&](OCGuide g) { return ocGuideBuild(g, &desc); },
            [](OCGuide g, bool ok) {
                OCGuideData data;
                EXPECT_TRUE(ocGuideGetData(g, &data));
                EXPECT_EQ(data.n_pairs + data.n_lights + data.n_feedback > 0, ok);
                return true;
            },
            ocReleaseGuide));
        EXPECT_GE(sites, kind == OC_GUIDE_POWER ? 4 : 9) << kind;
    }
}

#if OC_ENABLE_BEAMS
// A failed build: false, the map empty and the pass's deposits taken (ocBeamMapBuild), timed
// so its widths are swept too. The BVH builds on Embree's tasking, so the map takes a host
// device of one thread (OCBeamMapDesc.rtc_device; Embree rtcNewDevice "threads=1"), whose
// allocations the countdown sees only if they all come from the calling thread. Embree
// reports its own failures to the device's error function [Emb rtcSetDeviceErrorFunction];
// those are checked for their outcome only, since Embree 4.4.1 keeps some of its allocations
// after them, and after one (kernels/common/alloc.h ThreadLocal2::bind, whose join() fails
// once it has bound) leaves the thread's allocator cache on the freed scene, which a later
// build on that thread reads. So each trial runs on a thread of its own.
TEST(EveryNew, BeamMapBuild) {
    uint32_t const n = 2000;
    octest::Rng rng{n};
    std::vector<OCBeamHeader> h(n);
    std::vector<OCPhotonTime> t(n);
    for (uint32_t i = 0; i < n; ++i) {
        oc::Vec3f const a = rng.box(-1.0f, 1.0f), b = rng.box(-1.0f, 1.0f);
        h[i] = {{a.x, a.y, a.z}, {b.x, b.y, b.z}, 0.05f, 0, 0};
        t[i] = {rng.u(), 0.0f};
    }
    RTCDevice const rtc = rtcNewDevice("threads=1");
    bool embree_failed = false;
    rtcSetDeviceErrorFunction(
        rtc, [](void* u, RTCError, char const*) { *static_cast<bool*>(u) = true; }, &embree_failed);
    OCBeamMapDesc bd;
    ocBeamMapDescInit(&bd);
    bd.rtc_device = rtc;
    auto const make = [&](OCDevice d) {
        OCPassDesc pd;
        ocPassDescInit(&pd);
        pd.kind = OC_PASS_BEAMS;
        pd.timed = true;
        OCPass const p = ocNewPass(d, &pd);
        EXPECT_TRUE(ocPassAppend(p, 0, h.data(), nullptr, t.data(), n));
        embree_failed = false;
        return std::pair{p, ocNewBeamMap(d, &bd)};
    };
    auto const build = [](auto& o) { return ocBeamMapBuild(o.second, o.first, 0.2f); };
    auto const release = [](auto& o) {
        ocReleaseBeamMap(o.second);
        ocReleasePass(o.first);
    };
    // A build outside the sweep, after which Embree has made the thread's error slots and
    // allocator cache; and whether every allocation came from the calling thread.
    auto const warm = [&] {
        rtcGetDeviceError(nullptr);
        OCDevice const d = serial_device();
        auto o = make(d);
        long const mine = t_news, all = g_news.load();
        EXPECT_TRUE(build(o));
        long const off = g_news.load() - all - (t_news - mine);
        release(o);
        ocReleaseDevice(d);
        return off;
    };
    if (long const off = warm()) {
        rtcReleaseDevice(rtc);
        GTEST_SKIP() << off << " allocations off the calling thread";
    }
    auto const each = trial(
        make, build,
        [&](auto& o, bool ok) {
            OCBeamMapData data;
            EXPECT_TRUE(ocBeamMapGetData(o.second, &data));
            EXPECT_EQ(data.count, ok ? n : 0);
            EXPECT_EQ(ocPassCount(o.first), 0);
            EXPECT_FALSE(embree_failed && ok);
            return !embree_failed;
        },
        release);
    long const sites = each_new([&](long k, bool persistent) {
        bool hit = false;
        std::thread([&] {
            // each_new's trace again: gtest keeps one stack per thread
            SCOPED_TRACE(testing::Message() << "k " << k << (persistent ? ", persistent" : ""));
            EXPECT_EQ(warm(), 0);
            hit = each(k, persistent);
        }).join();
        return hit;
    });
    EXPECT_GE(sites, 7); // the library's: Embree's own may come from another runtime's new
    rtcReleaseDevice(rtc);
}
#endif

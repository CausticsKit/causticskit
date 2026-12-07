// The device under allocation failure: every operator new on the calling thread fails
// while t_fail_new is set. Not built with the sanitizers, whose runtimes define new too.
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "device.h"
#include "pass.h"

OC_NAMESPACE_USE

namespace {
thread_local bool t_fail_new = false;
}

void* operator new(std::size_t n) {
    if (!t_fail_new)
        if (void* p = std::malloc(n ? n : 1))
            return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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

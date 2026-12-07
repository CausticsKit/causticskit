// The device under allocation failure: every operator new on the calling thread fails
// while t_fail_new is set. Not built with the sanitizers, whose runtimes define new too.
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "device.h"
#include "pass.h"

CSK_NAMESPACE_USE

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
    auto lose = [](CSKDeviceImpl& d) {
        t_fail_new = true;
        d.record(CSK_ERROR_OUT_OF_MEMORY, "lost");
        t_fail_new = false;
    };
    CSKDeviceDesc desc;
    cskDeviceDescInit(&desc);
    char const* m = nullptr;
    {
        CSKDeviceImpl a(desc);
        lose(a);
        a.record(CSK_ERROR_INVALID_ARGUMENT, "later");
        EXPECT_EQ(a.take_error(&m), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_STREQ(m, "(message lost: out of memory)");
        EXPECT_EQ(a.take_error(&m), CSK_ERROR_NONE);
        lose(a); // still pending when a dies
    }
    CSKDeviceImpl b(desc);
    lose(b);
    EXPECT_EQ(b.take_error(&m), CSK_ERROR_OUT_OF_MEMORY);
}

// A thread that lost an error and exited unpolled does not hide later losses.
TEST(Device, LostErrorOfExitedThread) {
    CSKDeviceDesc desc;
    cskDeviceDescInit(&desc);
    CSKDeviceImpl d(desc);
    auto lose = [&d](CSKError code) {
        t_fail_new = true;
        d.record(code, "lost");
        t_fail_new = false;
    };
    char const* m = nullptr;
    std::thread([&] { lose(CSK_ERROR_OUT_OF_MEMORY); }).join();
    lose(CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(d.take_error(&m), CSK_ERROR_INVALID_ARGUMENT);
    std::thread([&] {
        lose(CSK_ERROR_CAPACITY);
        char const* m2 = nullptr;
        EXPECT_EQ(d.take_error(&m2), CSK_ERROR_CAPACITY);
    }).join();
}

// An append whose chunk cannot be allocated fails the pass with CSK_ERROR_OUT_OF_MEMORY and
// returns its bytes; the pass keeps what it held until take(), which throws. A budget of
// 64 KiB bounds the first chunk; lifted, the next append needs another.
TEST(Pass, RefusedChunkFailsThePass) {
    CSKDeviceDesc desc;
    cskDeviceDescInit(&desc);
    desc.memory_budget = 1 << 16;
    CSKDevice const d = cskNewDevice(&desc);
    CSKPassDesc pd;
    cskPassDescInit(&pd);
    pd.capacity = 1 << 20;
    CSKPass const p = cskNewPass(d, &pd);
    std::vector<CSKPhotonHeader> const h(3000);
    ASSERT_TRUE(cskPassAppend(p, 0, h.data(), nullptr, nullptr, 100));
    ASSERT_TRUE(cskDeviceSetMemoryBudget(d, 0));
    double held = 0.0;
    ASSERT_TRUE(cskDeviceGetStat(d, "memory.bytes", &held));
    EXPECT_EQ(held, 16.0 + 100 * sizeof(CSKPhotonHeader));
    t_fail_new = true;
    bool const ok = cskPassAppend(p, 0, h.data(), nullptr, nullptr, 3000);
    t_fail_new = false;
    EXPECT_FALSE(ok);
    EXPECT_EQ(cskGetDeviceError(d, nullptr), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_TRUE(cskPassFailed(p));
    EXPECT_EQ(cskPassCount(p), 100);
    double bytes = 0.0;
    ASSERT_TRUE(cskDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, held);
    try {
        p->take();
        ADD_FAILURE() << "a failed pass was taken";
    } catch (csk::detail::Failure const& f) {
        EXPECT_EQ(f.code, CSK_ERROR_OUT_OF_MEMORY);
    }
    ASSERT_TRUE(cskDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, 0.0);
    cskReleasePass(p);
    cskReleaseDevice(d);
}

// A run table whose chunk cannot be allocated returns its bytes, and the deposits stay
// charged until they are freed. A budget of their one segment leaves its chunk no room.
TEST(Pass, RefusedRunTableReturnsItsBytes) {
    double const held = 16.0 + 100 * sizeof(CSKPhotonHeader);
    CSKDeviceDesc desc;
    cskDeviceDescInit(&desc);
    desc.memory_budget = static_cast<int64_t>(held);
    CSKDevice const d = cskNewDevice(&desc);
    CSKPassDesc pd;
    cskPassDescInit(&pd);
    pd.capacity = 100;
    CSKPass const p = cskNewPass(d, &pd);
    std::vector<CSKPhotonHeader> const h(100);
    ASSERT_TRUE(cskPassAppend(p, 0, h.data(), nullptr, nullptr, 100));
    ASSERT_TRUE(cskDeviceSetMemoryBudget(d, 0));
    double bytes = 0.0;
    {
        CSKPassImpl::Taken t = p->take();
        bool refused = false;
        t_fail_new = true;
        try {
            t.index();
        } catch (std::bad_alloc const&) {
            refused = true;
        }
        t_fail_new = false;
        EXPECT_TRUE(refused);
        ASSERT_TRUE(cskDeviceGetStat(d, "memory.bytes", &bytes));
        EXPECT_EQ(bytes, held);
    }
    ASSERT_TRUE(cskDeviceGetStat(d, "memory.bytes", &bytes));
    EXPECT_EQ(bytes, 0.0);
    cskReleasePass(p);
    cskReleaseDevice(d);
}

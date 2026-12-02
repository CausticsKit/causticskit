// The device under allocation failure: every operator new on the calling thread fails
// while t_fail_new is set. Not built with the sanitizers, whose runtimes define new too.
#include <cstdlib>
#include <new>
#include <thread>

#include <gtest/gtest.h>

#include "device.h"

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

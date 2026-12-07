// The runtime's device internals: tasks, failures and memory accounting.
#include <atomic>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "device.h"

CSK_NAMESPACE_USE

namespace {

// A host job system of plain threads (the PxCpuDispatcher pattern).
void threads_dispatch(void*, uint32_t count, CSKTaskFunction task, void* task_user) {
    std::vector<std::thread> ts;
    for (uint32_t i = 0; i < count; ++i)
        ts.emplace_back(task, task_user, i);
    for (auto& t : ts)
        t.join();
}

CSKDeviceDesc desc(bool dispatcher) {
    CSKDeviceDesc d;
    cskDeviceDescInit(&d);
    if (dispatcher)
        d.dispatch = threads_dispatch;
    return d;
}

bool flushes_denormals() {
    volatile float tiny = std::numeric_limits<float>::min();
    return tiny * 0.5f == 0.0f;
}

} // namespace

class Tasks : public ::testing::TestWithParam<bool> {};

TEST_P(Tasks, RunEveryIndexWithFtz) {
    CSKDeviceImpl d(desc(GetParam()));
    std::vector<std::atomic<int>> seen(64);
    std::atomic<int> ftz{0};
    d.parallel_for(64, [&](uint32_t i) {
        seen[i]++;
        ftz += flushes_denormals();
    });
    for (auto& s : seen)
        EXPECT_EQ(s.load(), 1);
    EXPECT_EQ(ftz.load(), 64);
    EXPECT_FALSE(flushes_denormals()); // the caller's mode is its own
}

TEST_P(Tasks, RethrowOnTheCaller) {
    CSKDeviceImpl d(desc(GetParam()));
    EXPECT_THROW(d.parallel_for(16,
                                [](uint32_t i) {
                                    if (i == 3)
                                        throw csk::detail::Failure(CSK_ERROR_CAPACITY, "full");
                                }),
                 csk::detail::Failure);
}

INSTANTIATE_TEST_SUITE_P(Device, Tasks, ::testing::Values(false, true));

TEST(Device, ErrorsArePerThread) {
    CSKDeviceImpl d(desc(false));
    d.record(CSK_ERROR_CAPACITY, "first");
    d.record(CSK_ERROR_UNKNOWN, "second"); // the first is kept
    std::thread([&] {
        char const* m = nullptr;
        EXPECT_EQ(d.take_error(&m), CSK_ERROR_NONE);
        EXPECT_STREQ(m, "");
    }).join();
    char const* m = nullptr;
    EXPECT_EQ(d.take_error(&m), CSK_ERROR_CAPACITY);
    EXPECT_STREQ(m, "first");
    EXPECT_EQ(d.take_error(nullptr), CSK_ERROR_NONE);
}

TEST(Device, Budget) {
    CSKDeviceDesc dd = desc(false);
    dd.memory_budget = 100;
    CSKDeviceImpl d(dd);
    d.reserve(60, "a");
    EXPECT_THROW(d.reserve(60, "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 60);
    EXPECT_THROW(d.reserve(std::numeric_limits<int64_t>::max(), "c"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 60);
    d.set_budget(50); // below what is held: nothing more
    EXPECT_THROW(d.reserve(1, "d"), csk::detail::Failure);
    d.set_budget(0);
    d.reserve(60, "e");
    EXPECT_EQ(d.bytes(), 120);
    d.release(120);
    EXPECT_EQ(d.bytes(), 0);
}

TEST(Device, MonitorRefuses) {
    CSKDeviceDesc dd = desc(false);
    dd.memory = [](void*, int64_t bytes, bool) { return bytes < 10; };
    CSKDeviceImpl d(dd);
    d.reserve(5, "a");
    EXPECT_THROW(d.reserve(20, "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 5);
}

TEST(Device, OverflowWithoutBudget) {
    CSKDeviceDesc dd = desc(false);
    dd.memory_budget = 0;
    CSKDeviceImpl d(dd);
    d.reserve(10, "a");
    EXPECT_THROW(d.reserve(std::numeric_limits<int64_t>::max(), "b"), csk::detail::Failure);
    EXPECT_EQ(d.bytes(), 10);
}

// A thread that exits with an unread error does not pass it on to a later thread, which
// may get the same std::thread::id.
TEST(Device, ErrorsDieWithTheirThread) {
    CSKDeviceImpl d(desc(false));
    std::thread([&] { d.record(CSK_ERROR_CAPACITY, "unread"); }).join();
    std::atomic<int> seen{-1};
    std::thread([&] { seen = d.take_error(nullptr); }).join();
    EXPECT_EQ(seen.load(), CSK_ERROR_NONE);
}

// A host's thread_local object may read errors as its thread exits, after the library's
// own thread-local state would have been destroyed.
TEST(Device, ErrorsReadDuringThreadExit) {
    CSKDeviceImpl d(desc(false));
    std::atomic<int> seen{-1};
    std::thread([&] {
        struct Ctx {
            CSKDeviceImpl* d;
            std::atomic<int>* seen;
            ~Ctx() { *seen = d->take_error(nullptr); }
        };
        thread_local Ctx ctx{&d, &seen};
        (void)ctx;
        d.record(CSK_ERROR_CAPACITY, "at exit");
    }).join();
    EXPECT_EQ(seen.load(), CSK_ERROR_CAPACITY);
}

#include "device.h"

#include <exception>
#include <limits>
#include <string>
#include <utility>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include "fp_env.h"
#include "isa.h"

#if CSK_TASKING_TBB
#include <tbb/parallel_for.h>
#endif

CSK_API_NAMESPACE_BEGIN

namespace {

std::atomic<uint64_t> g_serial{0}, g_thread{0};

// Trivially destructible, so they stay valid through thread and static teardown.
thread_local uint64_t t_thread = 0;

uint64_t thread_key() noexcept {
    if (!t_thread)
        t_thread = g_thread.fetch_add(1, std::memory_order_relaxed) + 1;
    return t_thread;
}

// The physical RAM, read as Cycles' system_physical_ram (intern/cycles/util/system.cpp);
// 1 GiB where it cannot be read.
int64_t automatic_budget() {
    int64_t ram = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    if (GlobalMemoryStatusEx(&m))
        ram = static_cast<int64_t>(m.ullTotalPhys);
#elif defined(__APPLE__)
    uint64_t bytes = 0;
    size_t len = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) == 0)
        ram = static_cast<int64_t>(bytes);
#elif defined(__linux__)
    if (long pages = sysconf(_SC_PHYS_PAGES); pages > 0)
        ram = int64_t{pages} * sysconf(_SC_PAGESIZE);
#endif
    return ram > 0 ? ram : int64_t{1} << 30;
}

} // namespace

CSKDeviceImpl::CSKDeviceImpl(CSKDeviceDesc const& d)
    : desc(d), serial(g_serial.fetch_add(1, std::memory_order_relaxed)),
      isa_level(csk::detail::isa_level()) {
    set_budget(desc.memory_budget);
    for (char const* name :
         {"device.dispatches", "deposits.failed", "photon_map.deposits", "photon_map.build_seconds",
          "photon_map.take_seconds", "photon_map.copy_seconds", "photon_map.top_seconds",
          "photon_map.bottom_seconds", "photon_map.payload_seconds", "photon_map.radius_seconds",
          "photon_map.reach_seconds", "beam_map.beams", "beam_map.pieces", "beam_map.build_seconds",
          "guide.build_seconds"})
        stats_.emplace(name, 0.0);
#if CSK_TASKING_TBB
    // The library's own arena, so the host's TBB settings stay its own (no global_control).
    if (!desc.dispatch)
        arena_ = std::make_unique<tbb::task_arena>(desc.threads ? static_cast<int>(desc.threads)
                                                                : tbb::task_arena::automatic);
#endif
}

void CSKDeviceImpl::record(CSKError code, char const* message, CSKSeverity severity) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        uint64_t const key = thread_key();
        // A lost error is the thread's first, so nothing is recorded behind it.
        if (lost_code_ == CSK_ERROR_NONE || lost_thread_ != key) {
            try {
                Slot& s = errors_[key];
                if (s.code == CSK_ERROR_NONE) {
                    s.message = message; // before the code, so a failed copy records nothing
                    s.code = code;
                }
            } catch (...) { // out of memory: keep the code without a message
                lost_thread_ = key;
                lost_code_ = code;
            }
        }
    }
    if (desc.error)
        desc.error(desc.error_user, code, severity, message);
}

CSKError CSKDeviceImpl::take_error(char const** message) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t const key = thread_key();
    auto const it = errors_.find(key);
    if (lost_code_ != CSK_ERROR_NONE && lost_thread_ == key) {
        if (it != errors_.end()) {
            it->second.code = CSK_ERROR_NONE;
            it->second.message.clear();
        }
        if (message)
            *message = "(message lost: out of memory)";
        return std::exchange(lost_code_, CSK_ERROR_NONE);
    }
    if (it == errors_.end() || it->second.code == CSK_ERROR_NONE) {
        if (message)
            *message = "";
        return CSK_ERROR_NONE;
    }
    Slot& s = it->second;
    s.taken.swap(s.message);
    s.message.clear();
    if (message)
        *message = s.taken.c_str();
    return std::exchange(s.code, CSK_ERROR_NONE);
}

void CSKDeviceImpl::reserve(int64_t n, char const* what) {
    if (n <= 0)
        return;
    // The budget is checked before the bytes are published, so its refusals are never
    // visible to other threads; a host refusal is, until it is rolled back.
    int64_t const budget = budget_.load(std::memory_order_relaxed);
    int64_t cur = bytes_.load(std::memory_order_relaxed);
    bool over;
    do {
        over = cur > std::numeric_limits<int64_t>::max() - n || (budget > 0 && cur + n > budget);
    } while (!over && !bytes_.compare_exchange_weak(cur, cur + n, std::memory_order_relaxed));
    bool const host = !over && desc.memory && !desc.memory(desc.memory_user, n, false);
    if (host)
        bytes_.fetch_sub(n, std::memory_order_relaxed);
    if (over || host)
        throw csk::detail::Failure(CSK_ERROR_OUT_OF_MEMORY,
                                   std::string(what) + ": " + std::to_string(n) + " bytes refused" +
                                       (over ? " by the memory budget" : " by the host"));
}

void CSKDeviceImpl::release(int64_t n) noexcept {
    if (n <= 0)
        return;
    bytes_.fetch_sub(n, std::memory_order_relaxed);
    if (desc.memory)
        desc.memory(desc.memory_user, -n, true);
}

void CSKDeviceImpl::set_budget(int64_t b) {
    budget_.store(b == CSK_MEMORY_BUDGET_AUTO ? automatic_budget() : b, std::memory_order_relaxed);
}

void CSKDeviceImpl::parallel_for(uint32_t n, Call call, void const* fn) {
    if (n == 0)
        return;
    add_stat("device.dispatches", 1.0);
    if (desc.dispatch) {
        // Nothing may unwind into the host's job system: keep the first exception and
        // skip the remaining tasks.
        struct Run {
            Call call;
            void const* fn;
            std::atomic<bool> failed{false};
            std::mutex mutex;
            std::exception_ptr error;
        } run;
        run.call = call;
        run.fn = fn;
        desc.dispatch(
            desc.dispatch_user, n,
            [](void* u, uint32_t i) {
                auto& r = *static_cast<Run*>(u);
                if (r.failed.load(std::memory_order_relaxed))
                    return;
                try {
                    csk::detail::FtzScope const ftz;
                    r.call(r.fn, i);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(r.mutex);
                    if (!r.failed.exchange(true))
                        r.error = std::current_exception();
                }
            },
            &run);
        if (run.error)
            std::rethrow_exception(run.error);
        return;
    }
    auto const task = [call, fn](uint32_t i) {
        csk::detail::FtzScope const ftz;
        call(fn, i);
    };
#if CSK_TASKING_TBB
    // TBB cancels the rest and rethrows the first exception here.
    arena_->execute([&] { tbb::parallel_for(uint32_t{0}, n, task); });
#else
    for (uint32_t i = 0; i < n; ++i)
        task(i);
#endif
}

void CSKDeviceImpl::add_stat(std::string_view name, double v) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto const it = stats_.find(name);
    if (it != stats_.end())
        it->second += v;
    else
        stats_.emplace(name, v);
}

bool CSKDeviceImpl::stat(std::string_view name, double& v) const {
    if (name == "memory.bytes" || name == "memory.budget") {
        v = static_cast<double>(name == "memory.bytes" ? bytes() : budget());
        return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto const it = stats_.find(name);
    if (it == stats_.end())
        return false;
    v = it->second;
    return true;
}

CSK_API_NAMESPACE_END

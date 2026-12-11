// The runtime's device: errors, memory, threads and statistics.
#pragma once

#include <causticskit/causticskit.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#if CSK_TASKING_TBB
#include <tbb/task_arena.h>
#endif

#ifdef __CUDACC__
#error "a .cu includes gpu/kernels.h, not the runtime's host headers"
#endif

CSK_NAMESPACE_BEGIN
namespace detail {

// A failure inside the runtime, reported by the C entry point on its calling thread; a
// warning where the call's contract expects it, for the host to act on.
struct Failure : std::runtime_error {
    Failure(CSKError c, std::string const& message, CSKSeverity s = CSK_SEVERITY_ERROR)
        : std::runtime_error(message), code(c), severity(s) {}
    CSKError code;
    CSKSeverity severity;
};

struct Gpu; // gpu/device.h

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKDeviceImpl {
    explicit CSKDeviceImpl(CSKDeviceDesc const& d);

    // Keeps the first error on the calling thread since its last take_error, and passes
    // every error to the host's callback.
    void record(CSKError code, char const* message,
                CSKSeverity severity = CSK_SEVERITY_ERROR) noexcept;
    CSKError take_error(char const** message) noexcept;
    // A failure the library recovers from: to the host's callback as a warning, kept nowhere.
    void warn(CSKError code, char const* message) const noexcept {
        if (desc.error)
            desc.error(desc.error_user, code, CSK_SEVERITY_WARNING, message);
    }

    // Accounts `bytes` against the budget and the host's monitor, throwing a Failure
    // if either refuses.
    void reserve(int64_t bytes, char const* what);
    void release(int64_t bytes) noexcept;
    int64_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
    // CSKDeviceDesc.memory_budget's values (>= -1), for later reservations.
    void set_budget(int64_t bytes);
    int64_t budget() const { return budget_.load(std::memory_order_relaxed); } // 0: unlimited

    // fn(i) for every i < n, on the host's dispatcher or the device's arena, each task
    // with flush-to-zero and denormals-are-zero set; returns when all have run, then
    // rethrows the first exception a task threw. Each call with n > 0 adds 1 to the stat
    // "device.dispatches". fn is referenced for the call, as C++26's std::function_ref
    // does [P0792], so nothing is copied or allocated.
    template <class F> void parallel_for(uint32_t n, F const& fn) {
        parallel_for(n, [](void const* f, uint32_t i) { (*static_cast<F const*>(f))(i); }, &fn);
    }

    // cskDeviceGetStat's names exist from the start, so adding to one never allocates.
    void add_stat(std::string_view name, double v);
    bool stat(std::string_view name, double& v) const;

    std::atomic<int> refs{1};
    CSKDeviceDesc desc;
    uint64_t const serial; // never reused
    // The CPU's level, by which a kernel's instruction-set variant is picked (isa.h). A test
    // lowers it.
    int isa_level;
    // A GPU device's CUDA and OptiX state; null on a CPU device. Shared, so that it is destroyed
    // where it is complete (a build without the GPU runtime never makes one).
    std::shared_ptr<csk::detail::Gpu> gpu;

  private:
    using Call = void (*)(void const* fn, uint32_t i);
    void parallel_for(uint32_t n, Call call, void const* fn);

    // A thread's errors on this device, keyed by an id threads never reuse (Embree keeps
    // per-device storage and only a key in TLS, so nothing in TLS needs destroying).
    struct Slot {
        CSKError code = CSK_ERROR_NONE;
        std::string message, taken;
    };
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Slot> errors_;
    // An error no slot could hold for lack of memory, kept here so it dies with the
    // device. The newest replaces another thread's, so an exited thread's cannot linger.
    uint64_t lost_thread_ = 0;
    CSKError lost_code_ = CSK_ERROR_NONE;
    std::atomic<int64_t> bytes_{0}, budget_{0};
    std::map<std::string, double, std::less<>> stats_;
#if CSK_TASKING_TBB
    std::unique_ptr<tbb::task_arena> arena_;
#endif
};

CSK_API_NAMESPACE_END

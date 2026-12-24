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
#error "a .cu includes gpu_kernels.h, not the runtime's host headers"
#endif

CSK_NAMESPACE_BEGIN
namespace detail {

// A failure inside the runtime, which the C entry point reports on its calling thread. It is a
// warning where the call's contract expects the failure.
struct Failure : std::runtime_error {
    Failure(CSKError c, std::string const& message, CSKSeverity s = CSK_SEVERITY_ERROR)
        : std::runtime_error(message), code(c), severity(s) {}
    CSKError code;
    CSKSeverity severity;
};

struct Gpu; // gpu_device.h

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
    // Reports a recovered failure to the host's callback as a warning. It is not kept.
    void warn(CSKError code, char const* message) const noexcept {
        if (desc.error)
            desc.error(desc.error_user, code, CSK_SEVERITY_WARNING, message);
    }

    // Counts `bytes` against the budget and the host's monitor. Throws a Failure if refused.
    void reserve(int64_t bytes, char const* what);
    void release(int64_t bytes) noexcept;
    int64_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
    // Takes the values of CSKDeviceDesc.memory_budget (>= -1). Applies to later reservations.
    void set_budget(int64_t bytes);
    int64_t budget() const { return budget_.load(std::memory_order_relaxed); } // 0: unlimited

    // Runs fn(i) for every i < n on the host's dispatcher or the device's arena, each task with
    // flush-to-zero and denormals-are-zero set. Returns when all have run, then rethrows the
    // first exception a task threw. A call with n > 0 adds 1 to the stat "device.dispatches".
    template <class F> void parallel_for(uint32_t n, F const& fn) {
        parallel_for(n, [](void const* f, uint32_t i) { (*static_cast<F const*>(f))(i); }, &fn);
    }

    // The documented stat names exist from construction, so adding to one never allocates.
    void add_stat(std::string_view name, double v);
    bool stat(std::string_view name, double& v) const;

    std::atomic<int> refs{1};
    CSKDeviceDesc desc;
    // The CPU's instruction-set level, which picks a kernel's variant (isa.h). Tests may lower it.
    int isa_level;
    // The CUDA and OptiX state of a GPU device; null on a CPU device. A shared_ptr destroys it
    // where its type is complete.
    std::shared_ptr<csk::detail::Gpu> gpu;

  private:
    using Call = void (*)(void const* fn, uint32_t i);
    void parallel_for(uint32_t n, Call call, void const* fn);

    // A thread's errors, keyed by an id that threads never reuse. TLS holds only the key, so
    // nothing in TLS needs destroying.
    struct Slot {
        CSKError code = CSK_ERROR_NONE;
        std::string message, taken;
    };
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Slot> errors_;
    // The newest error that no slot could hold for lack of memory, and its thread.
    uint64_t lost_thread_ = 0;
    CSKError lost_code_ = CSK_ERROR_NONE;
    std::atomic<int64_t> bytes_{0}, budget_{0};
    std::map<std::string, double, std::less<>> stats_;
#if CSK_TASKING_TBB
    std::unique_ptr<tbb::task_arena> arena_;
#endif
};

CSK_API_NAMESPACE_END

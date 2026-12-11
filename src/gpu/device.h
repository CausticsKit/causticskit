// The GPU runtime's device (oc-work plan-m3 2.5), declared without CUDA's or OptiX's headers.
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "../device.h"
#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// A GPU device's state (CSKDeviceImpl::gpu), fixed at its creation.
struct Gpu {
    Gpu() = default;
    Gpu(Gpu const&) = delete;
    Gpu& operator=(Gpu const&) = delete;
    ~Gpu();

    CSKGpuDeviceDesc desc{};
    CSKDeviceImpl* parent = nullptr; // retained
    void* context = nullptr;         // CUcontext: desc.cuda_context, or the primary one, retained
    int primary = -1;                // the CUdevice whose primary context is retained
    // OptiX's limits (critic G15), 0 without OptiX
    uint32_t max_primitives_per_gas = 0, max_sbt_offset = 0, visibility_mask_bits = 0;
};

// cskNewGpuDevice after its argument checks: the device, or a Failure.
CSKDeviceImpl* new_gpu_device(CSKDeviceImpl* parent, CSKGpuDeviceDesc const& gd, CSKDeviceDesc d);

// A device's AUTO budget while it holds nothing: the free memory cudaMemGetInfo reports, less
// 256 MiB (PLAN.md 7); cskDeviceSetMemoryBudget adds what it holds. An entry point's work (Scope).
int64_t automatic_gpu_budget(Gpu const& g);

// The device's context current while it lives, the caller's restored after (critic G6),
// switched only when another is current. An entry point's first (enter) also fails when a CUDA
// error not the library's is pending, leaving it to its owner (Open PGL fork flat/Fit.cu enter).
class Scope {
  public:
    explicit Scope(Gpu const& g, bool enter = true);
    ~Scope();
    Scope(Scope const&) = delete;
    Scope& operator=(Scope const&) = delete;

  private:
    void* caller_ = nullptr;
    bool switched_ = false;
};

// A failed CUDA runtime call (a cudaError_t) as a Failure naming it: OUT_OF_MEMORY for
// cudaErrorMemoryAllocation, else DEVICE. None was pending at entry, so the error is the
// library's and is consumed (cudaGetLastError resets it).
void check_cuda(int error, char const* call);
// Copies `bytes` of device memory to the host's after the work queued on d's stream, and
// waits: an asynchronous copy into pageable memory need not have completed on return (CUDA's
// API synchronization behavior).
void read_back(CSKDeviceImpl* d, void* to, void const* from, std::size_t bytes);
// After a failure, waits for d's stream and consumes its error, so that a failed call, as one
// that succeeds, returns with no queued work reading or writing the caller's memory.
void drain(CSKDeviceImpl* d) noexcept;

// Device memory from the host's hook or cudaMalloc, charged to the device before it is
// allocated (plan-m3 2.5 Memory), and freed, its bytes returned, by reset or destruction.
class DeviceMemory {
  public:
    DeviceMemory() = default;
    DeviceMemory(DeviceMemory&& o) noexcept { *this = std::move(o); }
    DeviceMemory& operator=(DeviceMemory&& o) noexcept {
        if (this != &o) {
            reset();
            d_ = o.d_;
            p_ = std::exchange(o.p_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            alignment_ = o.alignment_;
        }
        return *this;
    }
    ~DeviceMemory() { reset(); }

    // Frees what it holds, then allocates `bytes` on d (a GPU device) or throws a Failure.
    void allocate(CSKDeviceImpl* d, std::size_t bytes, std::size_t alignment, char const* what);
    // Allocates `bytes` at max_align_t's 16 B, a record's most (is_record), and queues their
    // copy from host or device memory (cudaMemcpyDefault, by unified addressing) on the
    // device's stream.
    void upload(CSKDeviceImpl* d, void const* from, std::size_t bytes, char const* what);
    void reset() noexcept;
    void* get() const { return p_; }
    std::size_t bytes() const { return bytes_; }

  private:
    CSKDeviceImpl* d_ = nullptr;
    void* p_ = nullptr;
    std::size_t bytes_ = 0, alignment_ = 0;
};

} // namespace detail
CSK_NAMESPACE_END

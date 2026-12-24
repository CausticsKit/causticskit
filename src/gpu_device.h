// The GPU device, declared without the CUDA and OptiX headers.
#pragma once

#include <causticskit/causticskit.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "device.h"
#include "gpu_kernels.h"

struct CUstream_st; // a cudaStream_t points to one

CSK_NAMESPACE_BEGIN
namespace detail {

// The state of a GPU device (CSKDeviceImpl::gpu), fixed at creation.
struct Gpu {
    Gpu() = default;
    Gpu(Gpu const&) = delete;
    Gpu& operator=(Gpu const&) = delete;
    ~Gpu();

    CSKGpuDeviceDesc desc{};
    CSKDeviceImpl* parent = nullptr; // retained
    void* context = nullptr;         // CUcontext: desc.cuda_context, or the primary one, retained
    int primary = -1;                // the CUdevice whose primary context is retained
    // The OptiX limits, 0 without OptiX.
    uint32_t max_primitives_per_gas = 0, max_instances_per_ias = 0, max_sbt_offset = 0,
             visibility_mask_bits = 0;
};

inline CUstream_st* stream(Gpu const& g) {
    return static_cast<CUstream_st*>(g.desc.stream);
}

// cskNewGpuDevice after the argument checks. Returns the device or throws a Failure.
CSKDeviceImpl* new_gpu_device(CSKDeviceImpl* parent, CSKGpuDeviceDesc const& gd, CSKDeviceDesc d);

// The AUTO budget before what the device holds is added: the free device memory less 225 MiB.
// Enters a Scope as an entry point does.
int64_t automatic_gpu_budget(Gpu const& g);

// Makes the context of the device current while the Scope lives, then restores the caller's
// context. With `enter` (the first Scope of an entry point) the constructor throws if a CUDA
// error is already pending, and leaves that error to its owner.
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

// Does nothing if `error` (a cudaError_t) is success. Otherwise consumes the error and throws a
// Failure that names `call`: OUT_OF_MEMORY for cudaErrorMemoryAllocation, otherwise DEVICE.
void check_cuda(int error, char const* call);
// Copies `bytes` from device to host memory after the work queued on the stream of d, then waits
// for the stream: the copy may still be running when cudaMemcpyAsync returns (CUDA Runtime API,
// API synchronization behavior).
void read_back(CSKDeviceImpl* d, void* to, void const* from, std::size_t bytes);
// After a failure: waits for the stream of d and consumes the CUDA error, so that no queued work
// still reads or writes the caller's memory.
void drain(CSKDeviceImpl* d) noexcept;

// Device memory from the host's allocator or cudaMalloc. The bytes are charged to the device's
// budget before the allocation. reset and the destructor free the memory and return the bytes.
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
    // Allocates `bytes` aligned to 16 B, the most a record needs (is_record), and queues the
    // copy from host or device memory (cudaMemcpyDefault) on the device's stream.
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

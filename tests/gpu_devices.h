// The GPU tests' CUDA devices, streams, GPU devices on them, the calling thread's context, a CUDA
// error of the host's pending, and an allocator that refuses with its sweep. After OptiX's headers
// where a test has them (causticskit.hpp).
#pragma once

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

CSK_NAMESPACE_USE

// Stores' descs, without C++20's designated initializers.
inline csk::DepositsDesc gpu_desc(uint32_t slots, bool timed = false, int64_t capacity = 0) {
    csk::DepositsDesc d;
    d.timed = timed;
    d.capacity = capacity;
    d.slots = slots;
    return d;
}
inline csk::DepositsDesc cpu_desc(bool timed, int64_t capacity = 0) {
    return gpu_desc(0, timed, capacity);
}

// 0 where CUDA has no device.
inline int cuda_devices() {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess)
        return n;
    (void)cudaGetLastError();
    return 0;
}

// Whether ordinals 0 and 1 exist, printing which GPU each is: CUDA orders them fastest first
// unless CUDA_DEVICE_ORDER=PCI_BUS_ID, not as nvidia-smi does (critic G18).
inline bool two_gpus() {
    if (cuda_devices() < 2)
        return false;
    for (int i = 0; i < 2; ++i) {
        cudaDeviceProp p{};
        EXPECT_EQ(cudaGetDeviceProperties(&p, i), cudaSuccess);
        std::printf("CUDA device %d: %s, PCI bus %02x\n", i, p.name, p.pciBusID);
    }
    return true;
}

// Leaves a CUDA error of the host's pending: an allocation CUDA refuses.
inline bool host_error() {
    void* p = nullptr;
    return cudaMalloc(&p, std::size_t{1} << 50) == cudaErrorMemoryAllocation;
}

inline CUcontext current() {
    CUcontext c = nullptr;
    EXPECT_EQ(cuCtxGetCurrent(&c), CUDA_SUCCESS);
    return c;
}

// A stream on a CUDA device, made current.
struct Stream {
    explicit Stream(int d = 0) : device(d) {
        EXPECT_EQ(cudaSetDevice(d), cudaSuccess);
        EXPECT_EQ(cudaStreamCreate(&s), cudaSuccess);
    }
    ~Stream() { EXPECT_EQ(cudaStreamDestroy(s), cudaSuccess); }
    Stream(Stream const&) = delete;
    Stream& operator=(Stream const&) = delete;
    int device;
    cudaStream_t s = nullptr;
};

// Plan-m3 GL11's allocator: a GPU device's alloc and free (cudaMalloc, cudaFree) and a CPU
// device's memory monitor, which refuse the refuse-th allocation from now (0: none); persistent,
// SQLite's second mode (plan-m5 GH3e), every one after it too, refuse -1 until it is reset.
struct Refuser {
    int refuse = 0;
    bool persistent = false;
    int allocs = 0, frees = 0;  // the GPU device's
    int64_t held = 0, peak = 0; // its bytes
    bool faulted = false;       // set after a sticky fault, whose error cudaFree returns
    bool dirty = false;         // allocations come with every bit set

    bool take() {
        if (refuse == 0 || (refuse > 0 && --refuse > 0))
            return true;
        refuse = persistent ? -1 : 0;
        return false;
    }
    // Memory aligned as asked and no more, as a pool may return it: below cudaMalloc's 256 B,
    // that far past it.
    static std::size_t pad(std::size_t alignment) { return alignment < 256 ? alignment : 0; }
    static void* alloc(void* u, void*, std::size_t bytes, std::size_t alignment) {
        auto& r = *static_cast<Refuser*>(u);
        void* p = nullptr;
        if (!r.take())
            return nullptr;
        if (cudaMalloc(&p, bytes + pad(alignment)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        p = static_cast<unsigned char*>(p) + pad(alignment);
        if (r.dirty) {
            EXPECT_EQ(cudaMemset(p, 0xFF, bytes), cudaSuccess);
        }
        ++r.allocs;
        r.held += static_cast<int64_t>(bytes);
        r.peak = std::max(r.peak, r.held);
        return p;
    }
    static void free(void* u, void*, void* p, std::size_t bytes, std::size_t alignment) {
        auto& r = *static_cast<Refuser*>(u);
        EXPECT_TRUE(cudaFree(static_cast<unsigned char*>(p) - pad(alignment)) == cudaSuccess ||
                    r.faulted);
        ++r.frees;
        r.held -= static_cast<int64_t>(bytes);
    }
    static bool memory(void* u, int64_t, bool post) {
        return post || static_cast<Refuser*>(u)->take();
    }
    // A CPU device, unlimited, whose host allocations this refuses.
    csk::Device parent() {
        csk::DeviceDesc d;
        d.memory_budget = 0;
        d.memory = memory;
        d.memory_user = this;
        return csk::Device(d);
    }
};

// A GPU device on a CUDA device that queues its work on `stream` (a cudaStream_t of it),
// allocating through r if given. The C desc: GpuDeviceDesc is each file's own
// (causticskit.hpp).
inline csk::Device on(int device, void* stream, csk::Device const* parent = nullptr,
                      Refuser* r = nullptr) {
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    gd.cuda_device = device;
    gd.stream = stream;
    gd.memory_budget = 0;
    if (r) {
        gd.alloc = Refuser::alloc;
        gd.free = Refuser::free;
        gd.alloc_user = r;
    }
    return parent ? csk::Device(*parent, gd) : csk::Device(gd);
}
inline csk::Device on(Stream const& s, csk::Device const* parent = nullptr, Refuser* r = nullptr) {
    return on(s.device, s.s, parent, r);
}

// Plan-m3 GL11: op with its k-th allocation refused (r.persistent: and every later one), for
// k = 1, 2, ... until it makes fewer than k, when it must succeed: each refusal fails it with
// CSK_ERROR_OUT_OF_MEMORY and no CUDA error pending, and refused() checks what it left, which the
// next k retries. The allocations refused.
template <class Op, class Refused>
int each_refusal(Refuser& r, csk::Device const& gdev, Op const& op, Refused const& refused) {
    for (int k = 1;; ++k) {
        r.refuse = k;
        bool const ok = op();
        if (r.refuse > 0) {
            r.refuse = 0;
            EXPECT_TRUE(ok) << "with no allocation refused";
            EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
            return k - 1;
        }
        r.refuse = 0;
        EXPECT_FALSE(ok) << "allocation " << k;
        EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY) << "allocation " << k;
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "allocation " << k;
        SCOPED_TRACE(testing::Message() << "allocation " << k);
        refused();
    }
}

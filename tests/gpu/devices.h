// The GPU tests' CUDA devices, streams, GPU devices on them and the calling thread's context.
// After OptiX's headers where a test has them (opencaustics_gpu.hpp).
#pragma once

#include <opencaustics/opencaustics_gpu.hpp>

#include <cstdio>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

OC_NAMESPACE_USE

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

// A GPU device on s's CUDA device that queues its work on s. The C desc: gpu::DeviceDesc is
// each file's own (opencaustics_gpu.hpp).
inline oc::gpu::Device on(Stream const& s, oc::Device const* parent = nullptr) {
    OCGpuDeviceDesc gd;
    ocGpuDeviceDescInit(&gd);
    gd.cuda_device = s.device;
    gd.stream = s.s;
    gd.memory_budget = 0;
    return parent ? oc::gpu::Device(*parent, gd) : oc::gpu::Device(gd);
}

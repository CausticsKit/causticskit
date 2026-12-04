// The GPU device on a CUDA device: creation, refusals, contexts, errors, budget, OptiX's ABI.
// The OptiX table is this host's, as mr-sanders' (gpu/device.cpp) and pbrt-v4's are.
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <opencaustics/opencaustics_gpu.hpp>

#include <algorithm>
#include <cstddef>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <string>

#include <gtest/gtest.h>

OC_NAMESPACE_USE

namespace {

int cuda_devices() {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess)
        return n;
    (void)cudaGetLastError();
    return 0;
}

struct Seen {
    OCError code = OC_ERROR_NONE;
    int calls = 0;
};

void seen_error(void* u, OCError c, OCSeverity, char const*) {
    auto& s = *static_cast<Seen*>(u);
    s.code = c;
    ++s.calls;
}

oc::DeviceDesc watched(Seen& seen) {
    oc::DeviceDesc dd;
    dd.error = seen_error;
    dd.error_user = &seen;
    return dd;
}

CUcontext current() {
    CUcontext c = nullptr;
    EXPECT_EQ(cuCtxGetCurrent(&c), CUDA_SUCCESS);
    return c;
}

// A context of the host's own on CUDA device 0, current once made.
struct OwnContext {
    OwnContext() {
        CUdevice dev{};
        EXPECT_EQ(cuDeviceGet(&dev, 0), CUDA_SUCCESS);
#if CUDA_VERSION >= 13000
        EXPECT_EQ(cuCtxCreate(&ctx, nullptr, 0, dev), CUDA_SUCCESS);
#else
        EXPECT_EQ(cuCtxCreate(&ctx, 0, dev), CUDA_SUCCESS);
#endif
    }
    ~OwnContext() { EXPECT_EQ(cuCtxDestroy(ctx), CUDA_SUCCESS); }
    CUcontext ctx = nullptr;
};

} // namespace

TEST(GpuDevice, CreatesOnEveryCudaDevice) {
    int const n = cuda_devices();
    if (n == 0)
        GTEST_SKIP() << "no CUDA device";
    Seen seen;
    oc::Device parent(watched(seen));
    for (int32_t i = 0; i < n; ++i) {
        for (OCDevice p : {parent.get(), OCDevice{}}) {
            seen = {};
            OCGpuDeviceDesc gd;
            ocGpuDeviceDescInit(&gd);
            gd.cuda_device = i;
            OCDevice const g = ocNewGpuDevice(p, &gd);
            ASSERT_NE(g, nullptr) << "CUDA device " << i;
            EXPECT_TRUE(ocDeviceSupports(g, "gpu"));
            double bytes = -1.0;
            EXPECT_TRUE(ocDeviceGetStat(g, "memory.bytes", &bytes));
            EXPECT_EQ(bytes, 0.0);
            ocRetainDevice(g);
            ocReleaseDevice(g);
            EXPECT_EQ(ocGetDeviceError(g, nullptr), OC_ERROR_NONE);
            EXPECT_EQ(seen.calls, 0);
            // Its errors go to the parent's callback, if any, and are kept on it, not the parent.
            EXPECT_FALSE(ocDeviceSetMemoryBudget(g, -2));
            EXPECT_EQ(seen.calls, p ? 1 : 0);
            EXPECT_EQ(seen.code, p ? OC_ERROR_INVALID_ARGUMENT : OC_ERROR_NONE);
            EXPECT_EQ(ocGetDeviceError(g, nullptr), OC_ERROR_INVALID_ARGUMENT);
            ocReleaseDevice(g);
        }
    }
    EXPECT_EQ(parent.error(), OC_ERROR_NONE);
    // The desc's callback, if set, replaces the parent's.
    Seen own;
    oc::gpu::DeviceDesc gd;
    gd.error = seen_error;
    gd.error_user = &own;
    seen = {};
    oc::gpu::Device g(parent, gd);
    EXPECT_FALSE(g.set_memory_budget(-2));
    EXPECT_EQ(own.calls, 1);
    EXPECT_EQ(seen.calls, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(GpuDevice, RefusesWhatNamesNoCudaDevice) {
    int const n = cuda_devices();
    if (n == 0) // CUDA may be unusable then, its errors sticky (under ASan's shadow gap, say)
        GTEST_SKIP() << "no CUDA device";
    Seen seen;
    oc::Device parent(watched(seen));
    OCGpuDeviceDesc gd;
    ocGpuDeviceDescInit(&gd);
    for (int32_t bad : {-1, n}) {
        gd.cuda_device = bad;
        EXPECT_EQ(ocNewGpuDevice(parent.get(), &gd), nullptr) << bad;
        EXPECT_EQ(seen.code, OC_ERROR_INVALID_ARGUMENT);
        char const* m = nullptr;
        EXPECT_EQ(ocGetDeviceError(nullptr, &m), OC_ERROR_INVALID_ARGUMENT);
        EXPECT_STRNE(m, "");
        EXPECT_EQ(ocNewGpuDevice(nullptr, &gd), nullptr);
        EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(seen.calls, 2);
    EXPECT_EQ(parent.error(), OC_ERROR_NONE); // kept for ocGetDeviceError(NULL), not the parent

    gd.cuda_device = 0;
    gd.view_version = OC_VIEW_VERSION + 1;
    EXPECT_EQ(ocNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_VERSION_MISMATCH);
    EXPECT_EQ(seen.code, OC_ERROR_VERSION_MISMATCH);
    gd.view_version = OC_VIEW_VERSION;
    gd.size = 0;
    EXPECT_EQ(ocNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewGpuDevice(parent.get(), nullptr), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(seen.calls, 5);

    // A budget below -1, and one allocator hook without the other.
    ocGpuDeviceDescInit(&gd);
    gd.memory_budget = -2;
    EXPECT_EQ(ocNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    ocGpuDeviceDescInit(&gd);
    gd.alloc = [](void*, void*, size_t, size_t) -> void* { return nullptr; };
    EXPECT_EQ(ocNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(seen.calls, 7);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Critic G18: the CPU's objects refuse it, and it is no parent.
TEST(GpuDevice, IsNoCpuDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Seen seen;
    oc::Device parent(watched(seen));
    oc::gpu::Device g(parent, oc::gpu::DeviceDesc{});
    ASSERT_TRUE(g);
    std::string m;
    OCPassDesc pd;
    ocPassDescInit(&pd);
    EXPECT_EQ(ocNewPass(g.get(), &pd), nullptr);
    EXPECT_EQ(g.error(&m), OC_ERROR_INVALID_ARGUMENT) << m;
    EXPECT_EQ(ocNewPhotonMap(g.get()), nullptr);
    EXPECT_EQ(g.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewCullMask(g.get(), 1.0f), nullptr);
    EXPECT_EQ(g.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewGuide(g.get()), nullptr);
    EXPECT_EQ(g.error(), OC_ERROR_INVALID_ARGUMENT);
    int calls = 4;
#if OC_ENABLE_BEAMS
    OCBeamMapDesc bd;
    ocBeamMapDescInit(&bd);
    EXPECT_EQ(ocNewBeamMap(g.get(), &bd), nullptr);
    EXPECT_EQ(g.error(), OC_ERROR_INVALID_ARGUMENT);
    ++calls;
#endif
    EXPECT_FALSE(oc::gpu::Device(g, oc::gpu::DeviceDesc{}));
    EXPECT_EQ(oc::Device().error(&m), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(m.find("parent"), std::string::npos) << m;
    EXPECT_EQ(seen.calls, calls + 1);
    EXPECT_EQ(parent.error(), OC_ERROR_NONE);
}

// Critic G6: each call makes the device's context current and restores the caller's, whichever
// the two are (a second CUDA device waits for GL12).
TEST(GpuDevice, RestoresTheCallersContext) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    CUcontext const primary = current();
    OwnContext own;
    ASSERT_EQ(current(), own.ctx);
    oc::gpu::DeviceDesc gd;
    oc::gpu::Device on_primary(gd);
    ASSERT_TRUE(on_primary);
    EXPECT_EQ(current(), own.ctx);
    gd.cuda_context = own.ctx;
    oc::gpu::Device on_own(gd);
    ASSERT_TRUE(on_own);
    for (CUcontext caller : {own.ctx, primary, CUcontext{}}) {
        ASSERT_EQ(cuCtxSetCurrent(caller), CUDA_SUCCESS);
        for (CUcontext c = current(); !caller && c; c = current()) // NULL pops only the top
            ASSERT_EQ(cuCtxPopCurrent(&c), CUDA_SUCCESS);
        for (oc::gpu::Device const* g : {&on_primary, &on_own}) {
            EXPECT_TRUE(ocDeviceSetMemoryBudget(g->get(), OC_MEMORY_BUDGET_AUTO));
            EXPECT_EQ(current(), caller);
        }
    }
    // A host context on another device than cuda_device names is refused.
    ASSERT_EQ(cuCtxSetCurrent(own.ctx), CUDA_SUCCESS);
    if (cuda_devices() > 1) {
        gd.cuda_device = 1;
        EXPECT_FALSE(oc::gpu::Device(gd));
        EXPECT_EQ(oc::Device().error(), OC_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 2.5: an error pending at entry is not the library's; the call does nothing.
TEST(GpuDevice, LeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    oc::gpu::Device g{oc::gpu::DeviceDesc{}};
    ASSERT_TRUE(g);
    double const budget = g.stat("memory.budget");
    void* p = nullptr;
    ASSERT_EQ(cudaMalloc(&p, std::size_t{1} << 50), cudaErrorMemoryAllocation); // the host's
    std::string m;
    EXPECT_FALSE(g.set_memory_budget(OC_MEMORY_BUDGET_AUTO));
    EXPECT_EQ(g.error(&m), OC_ERROR_DEVICE);
    EXPECT_NE(m.find("cudaErrorMemoryAllocation"), std::string::npos) << m;
    EXPECT_EQ(g.stat("memory.budget"), budget);
    oc::gpu::DeviceDesc gd;
    EXPECT_FALSE(oc::gpu::Device(gd));
    EXPECT_EQ(oc::Device().error(&m), OC_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation); // left to its owner
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_TRUE(g.set_memory_budget(OC_MEMORY_BUDGET_AUTO));
    EXPECT_TRUE(oc::gpu::Device(gd));
}

// PLAN.md 7: AUTO is cudaMemGetInfo's free bytes less 256 MiB, read at creation and when set.
TEST(GpuDevice, AutoBudgetLeaves256MiB) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Other processes may take or free memory meanwhile: free is read before and after.
    auto const check = [](oc::Device const& g, auto&& call) {
        std::size_t before = 0, after = 0, total = 0;
        ASSERT_EQ(cudaMemGetInfo(&before, &total), cudaSuccess);
        call();
        ASSERT_EQ(cudaMemGetInfo(&after, &total), cudaSuccess);
        double const reserve = 256.0 * (1 << 20), slack = 64.0 * (1 << 20);
        double const budget = g.stat("memory.budget");
        EXPECT_GE(budget, static_cast<double>(std::min(before, after)) - reserve - slack);
        EXPECT_LE(budget, static_cast<double>(std::max(before, after)) - reserve + slack);
    };
    oc::gpu::Device g;
    check(g, [&] { g = oc::gpu::Device(oc::gpu::DeviceDesc{}); });
    ASSERT_TRUE(g);
    EXPECT_TRUE(g.set_memory_budget(1000));
    EXPECT_EQ(g.stat("memory.budget"), 1000.0);
    check(g, [&] { EXPECT_TRUE(g.set_memory_budget(OC_MEMORY_BUDGET_AUTO)); });
    oc::gpu::DeviceDesc gd;
    gd.memory_budget = 0;
    EXPECT_EQ(oc::gpu::Device(gd).stat("memory.budget"), 0.0);
}

// Critic G8: OptiX is called through the host's table, of the ABI the runtime was compiled
// with; gpu::DeviceDesc names the table of a host that included OptiX's headers first.
TEST(GpuDevice, TakesTheHostsOptixTable) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    oc::gpu::DeviceDesc gd;
    EXPECT_EQ(gd.optix_function_table, &OPTIX_FUNCTION_TABLE_SYMBOL);
    EXPECT_EQ(gd.optix_abi_version, uint32_t{OPTIX_ABI_VERSION});
    gd.optix_context = optix;
    EXPECT_TRUE(oc::gpu::Device(gd));
    std::string m;
    gd.optix_abi_version = OPTIX_ABI_VERSION + 1;
    EXPECT_FALSE(oc::gpu::Device(gd));
    EXPECT_EQ(oc::Device().error(&m), OC_ERROR_VERSION_MISMATCH);
    EXPECT_NE(m.find(std::to_string(OPTIX_ABI_VERSION + 1)), std::string::npos) << m;
    gd.optix_abi_version = OPTIX_ABI_VERSION;
    gd.optix_function_table = nullptr;
    EXPECT_FALSE(oc::gpu::Device(gd));
    EXPECT_EQ(oc::Device().error(), OC_ERROR_INVALID_ARGUMENT);
    // Without an OptiX context, the table and its ABI are not read.
    gd.optix_context = nullptr;
    gd.optix_abi_version = 0;
    EXPECT_TRUE(oc::gpu::Device(gd));
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

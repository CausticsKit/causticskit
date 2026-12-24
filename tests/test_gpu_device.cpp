// The GPU device on a CUDA device: creation, refusals, contexts, errors, budget, OptiX's ABI.
// Defines the OptiX function table, as a host does (pbrt-v4 gpu/optix/aggregate.cpp).
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
// After OptiX's headers, so that GpuDeviceDesc fills in the OptiX function table.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_devices.h"

CSK_NAMESPACE_USE

namespace {

struct Seen {
    CSKError code = CSK_ERROR_NONE;
    int calls = 0;
};

void seen_error(void* u, CSKError c, CSKSeverity, char const*) {
    auto& s = *static_cast<Seen*>(u);
    s.code = c;
    ++s.calls;
}

csk::DeviceDesc watched(Seen& seen) {
    csk::DeviceDesc dd;
    dd.error = seen_error;
    dd.error_user = &seen;
    return dd;
}

// Makes c current on the calling thread. NULL leaves no context current.
void make_current(CUcontext c) {
    ASSERT_EQ(cuCtxSetCurrent(c), CUDA_SUCCESS);
    for (CUcontext t = current(); !c && t; t = current()) // NULL pops only the top
        ASSERT_EQ(cuCtxPopCurrent(&t), CUDA_SUCCESS);
}

// Expects that the AUTO budget of g, which call() sets, is the free memory of CUDA device
// `device` less 225 MiB, plus what g holds. Other processes may take or free memory meanwhile,
// so the free memory is read before and after call(), with the caller's context restored.
template <class F> void expect_auto_budget(csk::Device const& g, int device, F const& call) {
    CUcontext const caller = current();
    auto const free_bytes = [&] {
        std::size_t free_b = 0, total = 0;
        EXPECT_EQ(cudaSetDevice(device), cudaSuccess);
        EXPECT_EQ(cudaMemGetInfo(&free_b, &total), cudaSuccess);
        make_current(caller);
        return static_cast<double>(free_b);
    };
    double const before = free_bytes();
    call();
    double const after = free_bytes();
    double const reserve = 225.0 * (1 << 20), slack = 16.0 * (1 << 20);
    double const budget = g.stat("memory.budget") - g.stat("memory.bytes");
    EXPECT_GE(budget, std::min(before, after) - reserve - slack);
    EXPECT_LE(budget, std::max(before, after) - reserve + slack);
}

// A context of the host's own on CUDA device 0. Creating it makes it current.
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
    csk::Device parent(watched(seen));
    for (int32_t i = 0; i < n; ++i) {
        for (CSKDevice p : {parent.get(), CSKDevice{}}) {
            seen = {};
            CSKGpuDeviceDesc gd;
            cskGpuDeviceDescInit(&gd);
            gd.cuda_device = i;
            CSKDevice const g = cskNewGpuDevice(p, &gd);
            ASSERT_NE(g, nullptr) << "CUDA device " << i;
            EXPECT_TRUE(cskDeviceSupports(g, "gpu"));
            double bytes = -1.0;
            EXPECT_TRUE(cskDeviceGetStat(g, "memory.bytes", &bytes));
            EXPECT_EQ(bytes, 0.0);
            cskRetainDevice(g);
            cskReleaseDevice(g);
            EXPECT_EQ(cskDeviceGetError(g, nullptr), CSK_ERROR_NONE);
            EXPECT_EQ(seen.calls, 0);
            // Errors of the GPU device go to the parent's callback, if any, but are kept on the
            // GPU device, not on the parent.
            EXPECT_FALSE(cskDeviceSetMemoryBudget(g, -2));
            EXPECT_EQ(seen.calls, p ? 1 : 0);
            EXPECT_EQ(seen.code, p ? CSK_ERROR_INVALID_ARGUMENT : CSK_ERROR_NONE);
            EXPECT_EQ(cskDeviceGetError(g, nullptr), CSK_ERROR_INVALID_ARGUMENT);
            cskReleaseDevice(g);
        }
    }
    EXPECT_EQ(parent.error(), CSK_ERROR_NONE);
    // The desc's callback, if set, replaces the parent's.
    Seen own;
    csk::GpuDeviceDesc gd;
    gd.error = seen_error;
    gd.error_user = &own;
    seen = {};
    csk::Device g(parent, gd);
    EXPECT_FALSE(g.set_memory_budget(-2));
    EXPECT_EQ(own.calls, 1);
    EXPECT_EQ(seen.calls, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(GpuDevice, RefusesWhatNamesNoCudaDevice) {
    int const n = cuda_devices();
    if (n == 0) // CUDA may then be unusable, with sticky errors (under ASan's shadow gap, say)
        GTEST_SKIP() << "no CUDA device";
    Seen seen;
    csk::Device parent(watched(seen));
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    for (int32_t bad : {-1, n}) {
        gd.cuda_device = bad;
        EXPECT_EQ(cskNewGpuDevice(parent.get(), &gd), nullptr) << bad;
        EXPECT_EQ(seen.code, CSK_ERROR_INVALID_ARGUMENT);
        char const* m = nullptr;
        EXPECT_EQ(cskDeviceGetError(nullptr, &m), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_STRNE(m, "");
        EXPECT_EQ(cskNewGpuDevice(nullptr, &gd), nullptr);
        EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(seen.calls, 2);
    EXPECT_EQ(parent.error(), CSK_ERROR_NONE); // kept for cskDeviceGetError(NULL), not the parent

    gd.cuda_device = 0;
    gd.view_version = CSK_VIEW_VERSION + 1;
    EXPECT_EQ(cskNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_VERSION_MISMATCH);
    EXPECT_EQ(seen.code, CSK_ERROR_VERSION_MISMATCH);
    gd.view_version = CSK_VIEW_VERSION;
    gd.size = 0;
    EXPECT_EQ(cskNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cskNewGpuDevice(parent.get(), nullptr), nullptr);
    EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(seen.calls, 5);

    // A budget below -1, and one allocator hook without the other.
    cskGpuDeviceDescInit(&gd);
    gd.memory_budget = -2;
    EXPECT_EQ(cskNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    cskGpuDeviceDescInit(&gd);
    gd.alloc = [](void*, void*, size_t, size_t) -> void* { return nullptr; };
    EXPECT_EQ(cskNewGpuDevice(parent.get(), &gd), nullptr);
    EXPECT_EQ(cskDeviceGetError(nullptr, nullptr), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(seen.calls, 7);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Objects of a GPU device refuse the CPU-only calls, and a GPU device cannot be a parent.
TEST(GpuDevice, IsNoCpuDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Seen seen;
    csk::Device parent(watched(seen));
    csk::Device g(parent, csk::GpuDeviceDesc{});
    ASSERT_TRUE(g);
    std::string m;
    csk::PhotonDeposits<float> const photons(g, gpu_desc(1));
    CSKPhotonHeader const h{};
    float const r = 0.0f;
    EXPECT_FALSE(cskPhotonDepositsAppend(photons.get(), 0, &h, &r, nullptr, 1));
    EXPECT_EQ(g.error(&m), CSK_ERROR_INVALID_OPERATION) << m;
    csk::BeamDeposits<float> const beams(g, gpu_desc(1));
    CSKBeamHeader const b{};
    EXPECT_FALSE(cskBeamDepositsAppend(beams.get(), 0, &b, &r, nullptr, 1));
    EXPECT_EQ(g.error(), CSK_ERROR_INVALID_OPERATION);
    int calls = 2;
    if (g.supports("beams")) {
        csk::BeamMapDesc bd;
        bd.gpu.accel = CSK_GPU_ACCEL_NONE;
        csk::BeamMap const map(g, bd);
        ASSERT_TRUE(map);
        EXPECT_FALSE(cskBeamMapGather(map.get(), nullptr, nullptr, nullptr));
        EXPECT_EQ(g.error(), CSK_ERROR_INVALID_OPERATION);
        EXPECT_FALSE(cskBeamMapGatherPoint(map.get(), nullptr, nullptr, nullptr));
        EXPECT_EQ(g.error(), CSK_ERROR_INVALID_OPERATION);
        calls += 2;
    }
    EXPECT_FALSE(csk::Device(g, csk::GpuDeviceDesc{}));
    EXPECT_EQ(csk::Device().error(&m), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(m.find("parent"), std::string::npos) << m;
    EXPECT_EQ(seen.calls, calls + 1);
    EXPECT_EQ(parent.error(), CSK_ERROR_NONE);
}

// Each call makes the device's context current and restores the caller's, whichever the two
// contexts are. TwoGpusKeepTheirOwn covers a caller's context on another CUDA device.
TEST(GpuDevice, RestoresTheCallersContext) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    CUcontext const primary = current();
    OwnContext own;
    ASSERT_EQ(current(), own.ctx);
    csk::GpuDeviceDesc gd;
    csk::Device on_primary(gd);
    ASSERT_TRUE(on_primary);
    EXPECT_EQ(current(), own.ctx);
    gd.cuda_context = own.ctx;
    csk::Device on_own(gd);
    ASSERT_TRUE(on_own);
    for (CUcontext caller : {own.ctx, primary, CUcontext{}}) {
        make_current(caller);
        for (csk::Device const* g : {&on_primary, &on_own}) {
            EXPECT_TRUE(cskDeviceSetMemoryBudget(g->get(), CSK_MEMORY_BUDGET_AUTO));
            EXPECT_EQ(current(), caller);
        }
    }
    // A host context on a device other than cuda_device is refused.
    ASSERT_EQ(cuCtxSetCurrent(own.ctx), CUDA_SUCCESS);
    if (cuda_devices() > 1) {
        gd.cuda_device = 1;
        EXPECT_FALSE(csk::Device(gd));
        EXPECT_EQ(csk::Device().error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A CUDA error pending at entry is not the library's: the call fails, does nothing and leaves it.
TEST(GpuDevice, LeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device g{csk::GpuDeviceDesc{}};
    ASSERT_TRUE(g);
    double const budget = g.stat("memory.budget");
    ASSERT_TRUE(host_error());
    std::string m;
    EXPECT_FALSE(g.set_memory_budget(CSK_MEMORY_BUDGET_AUTO));
    EXPECT_EQ(g.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("cudaErrorMemoryAllocation"), std::string::npos) << m;
    EXPECT_EQ(g.stat("memory.budget"), budget);
    csk::GpuDeviceDesc gd;
    EXPECT_FALSE(csk::Device(gd));
    EXPECT_EQ(csk::Device().error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation); // left to its owner
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_TRUE(g.set_memory_budget(CSK_MEMORY_BUDGET_AUTO));
    EXPECT_TRUE(csk::Device(gd));
}

// AUTO is cudaMemGetInfo's free bytes less 225 MiB, plus what the device holds, read at creation
// and when set.
TEST(GpuDevice, AutoBudgetLeaves225MiB) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    csk::Device g;
    expect_auto_budget(g, 0, [&] { g = csk::Device(csk::GpuDeviceDesc{}); });
    ASSERT_TRUE(g);
    EXPECT_TRUE(g.set_memory_budget(1000));
    EXPECT_EQ(g.stat("memory.budget"), 1000.0);
    expect_auto_budget(g, 0, [&] { EXPECT_TRUE(g.set_memory_budget(CSK_MEMORY_BUDGET_AUTO)); });
    // A store of 2^24 deposits of 28 B holds 448 MiB, which is not free and must count once.
    csk::PhotonDeposits<float> const held(g, gpu_desc(1, false, int64_t{1} << 24));
    ASSERT_GE(g.stat("memory.bytes"), 448.0 * (1 << 20));
    expect_auto_budget(g, 0, [&] { EXPECT_TRUE(g.set_memory_budget(CSK_MEMORY_BUDGET_AUTO)); });
    csk::GpuDeviceDesc gd;
    gd.memory_budget = 0;
    EXPECT_EQ(csk::Device(gd).stat("memory.budget"), 0.0);
}

// With no more than 225 MiB free, AUTO fails with CSK_ERROR_OUT_OF_MEMORY and no CUDA error
// pending: a set leaves the budget unchanged and a creation makes no device. The test takes the
// GPU's free memory, so it runs only if CSK_TEST_MEMORY_HOG is set and needs the GPU to itself.
TEST(GpuDevice, AutoRefusesWhereNoMoreThan225MiBIsFree) {
    if (!std::getenv("CSK_TEST_MEMORY_HOG"))
        GTEST_SKIP() << "takes the GPU's free memory: set CSK_TEST_MEMORY_HOG";
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    csk::Device g{csk::GpuDeviceDesc{}};
    ASSERT_TRUE(g);
    double const budget = g.stat("memory.budget");
    std::size_t constexpr MiB = std::size_t{1} << 20;
    struct Hog {
        std::vector<void*> p;
        ~Hog() {
            for (void* q : p)
                EXPECT_EQ(cudaFree(q), cudaSuccess);
        }
    } hog;
    // Takes memory in chunks, which fragmentation refuses less often than one large request,
    // down to about 64-128 MiB free. Called once more if memory was freed meanwhile.
    auto const take = [&] {
        std::size_t f = 0, total = 0;
        for (std::size_t chunk = 256 * MiB;; chunk /= 2) {
            void* q = nullptr;
            while (cudaMemGetInfo(&f, &total) == cudaSuccess && f > 128 * MiB &&
                   cudaMalloc(&q, std::min(chunk, f - 64 * MiB)) == cudaSuccess)
                hog.p.push_back(q);
            (void)cudaGetLastError();
            if (f <= 128 * MiB || chunk < MiB)
                return f;
        }
    };
    std::size_t f = take();
    if (f > 225 * MiB && (f = take()) > 225 * MiB)
        GTEST_SKIP() << f / MiB << " MiB free after the hog";
    std::string m;
    EXPECT_FALSE(g.set_memory_budget(CSK_MEMORY_BUDGET_AUTO));
    EXPECT_EQ(g.error(&m), CSK_ERROR_OUT_OF_MEMORY);
    std::printf("%s\n", m.c_str());
    EXPECT_EQ(g.stat("memory.budget"), budget);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_FALSE(csk::Device(csk::GpuDeviceDesc{}));
    EXPECT_EQ(csk::Device().error(&m), CSK_ERROR_OUT_OF_MEMORY);
    std::printf("%s\n", m.c_str());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// GPU devices on two CUDA devices, called with their own context current, the other's, or none.
// Every call, including creation and release, leaves the caller's context current (with none,
// CUDA's device stays 0), and each AUTO budget comes from the free memory of the device's own GPU.
TEST(GpuDevice, TwoGpusKeepTheirOwn) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    CUcontext primary[2] = {};
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        primary[i] = current();
    }
    csk::Device g[2];
    for (int i = 0; i < 2; ++i) {
        make_current(primary[1 - i]);
        csk::GpuDeviceDesc gd;
        gd.cuda_device = i;
        expect_auto_budget(g[i], i, [&] {
            g[i] = csk::Device(gd);
            EXPECT_EQ(current(), primary[1 - i]);
        });
        ASSERT_TRUE(g[i]);
    }
    for (CUcontext caller : primary) {
        make_current(caller);
        for (int i = 0; i < 2; ++i) {
            expect_auto_budget(g[i], i, [&] {
                EXPECT_TRUE(g[i].set_memory_budget(CSK_MEMORY_BUDGET_AUTO));
                EXPECT_EQ(current(), caller);
            });
        }
    }
    std::thread([&] {
        for (csk::Device& d : g)
            EXPECT_TRUE(d.set_memory_budget(CSK_MEMORY_BUDGET_AUTO));
        int device = -1;
        EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
        EXPECT_EQ(device, 0);
        EXPECT_EQ(current(), nullptr);
    }).join();
    for (int i = 0; i < 2; ++i) {
        make_current(primary[1 - i]);
        g[i] = csk::Device();
        EXPECT_EQ(current(), primary[1 - i]);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// OptiX is called through the host's function table, which must have the ABI version the runtime
// was compiled with. GpuDeviceDesc fills in the table if the host included OptiX's headers first.
TEST(GpuDevice, TakesTheHostsOptixTable) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    csk::GpuDeviceDesc gd;
    EXPECT_EQ(gd.optix_function_table, &OPTIX_FUNCTION_TABLE_SYMBOL);
    EXPECT_EQ(gd.optix_abi_version, uint32_t{OPTIX_ABI_VERSION});
    gd.optix_context = optix;
    EXPECT_TRUE(csk::Device(gd));
    std::string m;
    gd.optix_abi_version = OPTIX_ABI_VERSION + 1;
    EXPECT_FALSE(csk::Device(gd));
    EXPECT_EQ(csk::Device().error(&m), CSK_ERROR_VERSION_MISMATCH);
    EXPECT_NE(m.find(std::to_string(OPTIX_ABI_VERSION + 1)), std::string::npos) << m;
    gd.optix_abi_version = OPTIX_ABI_VERSION;
    gd.optix_function_table = nullptr;
    EXPECT_FALSE(csk::Device(gd));
    EXPECT_EQ(csk::Device().error(), CSK_ERROR_INVALID_ARGUMENT);
    // Without an OptiX context, the table and its ABI are not read.
    gd.optix_context = nullptr;
    gd.optix_abi_version = 0;
    EXPECT_TRUE(csk::Device(gd));
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

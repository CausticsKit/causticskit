#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#include <cuda_runtime_api.h>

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

oc::DeviceDesc watched(Seen& seen) {
    oc::DeviceDesc dd;
    dd.error = [](void* u, OCError c, OCSeverity, char const*) {
        auto& s = *static_cast<Seen*>(u);
        s.code = c;
        ++s.calls;
    };
    dd.error_user = &seen;
    return dd;
}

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
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

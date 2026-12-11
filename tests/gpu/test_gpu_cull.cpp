// The GPU cull mask (PLAN.md M6, Kern et al. 2023 sec. 3.7 on the device): a kernel's marks
// leave the CPU mask's bits, so it keeps the CPU's photons; creation and clear unmark every
// cell; the memory it holds, its refusals, and a host's CUDA error pending. The OptiX table is
// test_gpu_device.cpp's.
#include <optix_stubs.h>
// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <causticskit/causticskit_gpu.hpp>

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "cull.h"
#include "devices.h"
#include "optix_harness.h"

CSK_NAMESPACE_USE
using csktest::DeviceArray;

namespace {

constexpr std::size_t kWords = csk::detail::kCullCells / 32;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// The mask's bits once the stream's work is done.
std::vector<uint32_t> bits(csk::gpu::CullMask const& m, cudaStream_t stream) {
    std::vector<uint32_t> v(kWords);
    EXPECT_EQ(cudaMemcpyAsync(v.data(), m.view().bits, kWords * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    return v;
}

} // namespace

// On every CUDA device and a stream of its own: a new mask has no cell marked, though its
// memory came with every bit set; after the same marks (balls up to the mask's radius, wider
// ones, one past the cells' clamp, one NaN) the device's bits are the CPU mask's, word for
// word, and a kernel's keeps is the CPU's for every photon; clear unmarks every cell. Marked
// from 256 threads a block at once, as the host's kernels mark.
TEST(GpuCullMask, MarksAndKeepsAsTheCpuMask) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    float const radius = 0.01f;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const point = [&] {
        return csk::Vec3f{u01(rng) - 0.5f, u01(rng) - 0.5f, u01(rng) - 0.5f};
    };
    csk::Vec3f const beyond{3e30f, -3e30f, 3e30f};
    std::vector<uint32_t> const none(kWords, 0u);
    for (int device = 0; device < cuda_devices(); ++device) {
        SCOPED_TRACE(testing::Message() << "device " << device);
        Stream const stream(device);
        Refuser h;
        h.dirty = true;
        csk::gpu::Device const gd = on(device, stream.s, nullptr, &h);
        ASSERT_TRUE(gd);
        csk::Device const cpu(csk::DeviceDesc::defaults());
        csk::CullMask host(cpu, radius);
        csk::gpu::CullMask mask(gd, radius);
        ASSERT_TRUE(mask);
        csk::gpu::CullMask const copy = mask; // retained: the same bits
        EXPECT_EQ(copy.view().bits, mask.view().bits);
        EXPECT_EQ(mask.view().inv_cell, host.view().inv_cell);
        EXPECT_TRUE(bits(mask, stream.s) == none);

        for (int wide : {0, 1, 2}) { // 2: a NaN radius marks every cell
            ASSERT_TRUE(host.clear());
            ASSERT_TRUE(mask.clear());
            std::vector<Ball> balls(5000);
            for (Ball& b : balls)
                b = {point(), radius * u01(rng)};
            balls[1].x = beyond;
            if (wide)
                for (std::size_t k = 0; k < balls.size(); k += 100)
                    balls[k].r = radius * (2.0f + 8.0f * u01(rng));
            if (wide == 2)
                balls[4999].r = kNaN;
            std::vector<csk::Vec3f> photons(20000);
            for (csk::Vec3f& x : photons)
                x = point();
            photons[0] = beyond;
            for (Ball const& b : balls)
                host.view().mark(b.x, b.r);
            DeviceArray<Ball> const db(balls);
            DeviceArray<csk::Vec3f> const dx(photons);
            DeviceArray<uint8_t> const kept(photons.size());
            queue_marks(mask.view(), db.get(), static_cast<uint32_t>(balls.size()), stream.s);
            queue_keeps(copy.view(), dx.get(), static_cast<uint32_t>(photons.size()), kept.get(),
                        stream.s);
            std::vector<uint32_t> const got = bits(mask, stream.s);
            EXPECT_TRUE(got == std::vector<uint32_t>(host.view().bits, host.view().bits + kWords))
                << "wide " << wide;
            std::vector<uint8_t> const k = kept.download();
            std::size_t n_kept = 0;
            for (std::size_t i = 0; i < photons.size(); ++i) {
                EXPECT_EQ(k[i] != 0, host.view().keeps(photons[i])) << i;
                n_kept += k[i];
            }
            EXPECT_TRUE(k[0]);
            if (wide == 2)
                EXPECT_EQ(n_kept, photons.size());
            else
                EXPECT_LT(n_kept, photons.size() / 2);
        }
        ASSERT_TRUE(mask.clear());
        EXPECT_TRUE(bits(mask, stream.s) == none);
        EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
}

// The mask holds 512 KiB of the device's memory, from its allocator and against its budget,
// until its release. A CPU device, a radius that is not finite and positive or whose cells'
// edge does not invert, and an allocation the host or the budget refuses make none, with the
// error on the device asked; without a mask, clear fails and the view keeps every photon.
TEST(GpuCullMask, HoldsItsBitsAndRefuses) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream const stream(0);
    Refuser h;
    csk::gpu::Device gd = on(0, stream.s, nullptr, &h);
    ASSERT_TRUE(gd);
    int64_t const bytes = csk::detail::kCullCells / 8;
    {
        csk::gpu::CullMask const mask(gd, 0.5f);
        ASSERT_TRUE(mask);
        EXPECT_EQ(h.held, bytes);
        EXPECT_EQ(gd.stat("memory.bytes"), static_cast<double>(bytes));
        CSKCullMaskData d{};
        EXPECT_TRUE(cskGpuCullMaskGetData(mask.get(), &d));
        EXPECT_NE(d.bits, nullptr);
        EXPECT_EQ(d.inv_cell, 1.0f);
        EXPECT_FALSE(cskGpuCullMaskGetData(mask.get(), nullptr));
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(gd.stat("memory.bytes"), 0.0);

    csk::Device const cpu(csk::DeviceDesc::defaults());
    EXPECT_EQ(cskNewGpuCullMask(cpu.get(), 0.5f), nullptr);
    std::string m;
    EXPECT_EQ(cpu.error(&m), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(m.find("not a GPU device"), std::string::npos) << m;
    for (float r : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), kNaN, 1e-39f}) {
        EXPECT_FALSE(csk::gpu::CullMask(gd, r)) << r;
        EXPECT_EQ(gd.error(&m), CSK_ERROR_INVALID_ARGUMENT) << r;
        EXPECT_NE(m.find("radius"), std::string::npos) << m;
    }
    h.refuse = 1;
    EXPECT_FALSE(csk::gpu::CullMask(gd, 0.5f));
    EXPECT_EQ(gd.error(), CSK_ERROR_OUT_OF_MEMORY);
    ASSERT_TRUE(gd.set_memory_budget(bytes - 1));
    EXPECT_FALSE(csk::gpu::CullMask(gd, 0.5f));
    EXPECT_EQ(gd.error(&m), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_NE(m.find("budget"), std::string::npos) << m;
    ASSERT_TRUE(gd.set_memory_budget(0));
    EXPECT_EQ(h.held, 0);

    csk::gpu::CullMask none;
    EXPECT_FALSE(none.clear());
    EXPECT_EQ(none.view().bits, nullptr);
    EXPECT_TRUE(none.view().keeps({0.0f, 0.0f, 0.0f}));
    EXPECT_FALSE(cskGpuCullMaskGetData(nullptr, nullptr));
}

// With a CUDA error of the host's pending, a clear leaves every mark and a creation allocates
// nothing; each fails with CSK_ERROR_DEVICE and leaves the error to its owner.
TEST(GpuCullMask, LeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Stream const stream(0);
    Refuser h;
    csk::gpu::Device const gd = on(0, stream.s, nullptr, &h);
    ASSERT_TRUE(gd);
    csk::gpu::CullMask mask(gd, 0.5f);
    ASSERT_TRUE(mask);
    DeviceArray<Ball> const all(std::vector<Ball>{{{0.0f, 0.0f, 0.0f}, kNaN}});
    queue_marks(mask.view(), all.get(), 1, stream.s);
    std::vector<uint32_t> const marked(kWords, ~0u);
    ASSERT_TRUE(bits(mask, stream.s) == marked);

    int const allocs = h.allocs;
    std::string m;
    ASSERT_TRUE(host_error());
    EXPECT_FALSE(mask.clear());
    EXPECT_EQ(gd.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_FALSE(csk::gpu::CullMask(gd, 0.5f));
    EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
    EXPECT_EQ(h.allocs, allocs);
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_TRUE(bits(mask, stream.s) == marked);
    EXPECT_TRUE(mask.clear());
    EXPECT_TRUE(bits(mask, stream.s) == std::vector<uint32_t>(kWords, 0u));
}

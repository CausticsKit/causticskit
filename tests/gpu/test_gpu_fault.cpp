// GPU objects used and released after a sticky fault (critic G16, plan-m3 GL11, plan-m5 GH3b). The
// fault ends CUDA in the process (driver_types.h, cudaErrorIllegalAddress: "the process must be
// terminated and relaunched"), hence an executable of its own; it faults the GPU on purpose (an MMU
// fault, Xid 31 in the kernel log), so it runs only where OC_TEST_STICKY_FAULT is set.
#include <opencaustics/opencaustics_gpu.hpp>

#include <cstdlib>
#include <cuda_runtime_api.h>
#include <thread>

#include <gtest/gtest.h>

#include "devices.h"

OC_NAMESPACE_USE
using oc::RgbPhoton;

// Queues a store through a null pointer on `stream` (fault.cu).
void queue_fault(cudaStream_t stream);

// After the fault, from a thread with no context current, each object's call that would do work
// fails (plan-m5 GH3b; opencaustics_gpu.h:13-14: the fault returns at every later call): uploads of
// CPU photon and beam maps of a new generation, a Compact, a non-empty store's Download, a build on
// the device and a collect, with OC_ERROR_DEVICE, or OC_ERROR_OUT_OF_MEMORY where the host's
// allocator returns null as its cudaMalloc meets the fault (opencaustics_gpu.h:11-12, 31-32). Then
// every GPU object, holding device memory and, for the guide's tables and a download's copy, the
// parent's, then the GPU devices, are released: each allocation is freed through the host's
// allocator or cudaFree, every byte returns to its device, and no call throws (a throw out of the
// noexcept C ABI would end the process). On the legacy stream, as the test could not destroy a
// stream of its own.
TEST(GpuFault, ReleasesEveryObjectAfterAStickyFault) {
    if (!std::getenv("OC_TEST_STICKY_FAULT"))
        GTEST_SKIP() << "faults the GPU on purpose: set OC_TEST_STICKY_FAULT";
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    oc::Device const cpu(oc::DeviceDesc::defaults());
    oc::PhotonPass<RgbPhoton> photons(cpu);
    photons.block(0).push({{0.0f, 0.0f, 0.0f}, 0.1f}, {});
    oc::PhotonMap pm(cpu), again(cpu);
    ASSERT_TRUE(pm.build(photons, oc::Radius::deposited()));
    photons.block(0).push({{1.0f, 0.0f, 0.0f}, 0.1f}, {});
    ASSERT_TRUE(again.build(photons, oc::Radius::deposited()));
    bool const beams = cpu.supports("beams");
    oc::BeamMap bm(cpu), bm_again(cpu);
    if (beams) {
        oc::BeamPass<oc::RgbBeam> pass(cpu);
        oc::beam::Header h{};
        h.p1 = {1.0f, 0.0f, 0.0f};
        h.radius = 0.1f;
        pass.block(0).push(h, {});
        ASSERT_TRUE(bm.build(pass, 0.1f));
        pass.block(0).push(h, {});
        ASSERT_TRUE(bm_again.build(pass, 0.1f));
    }
    OCEmitter const em{7, 0};
    OCCaster const ca{3, {0.0f, 0.0f, 0.0f}, 0.5f};
    float const prior = 1.0f;
    oc::Guide g(cpu);
    ASSERT_TRUE(g.build(oc::GuideDesc::pairs(&em, 1, &ca, 1, &prior)));

    Refuser r;
    oc::Device const parent = r.parent();
    oc::gpu::Device gdev[2] = {on(0, nullptr, &parent, &r), on(0, nullptr, &parent)};
    struct Objects {
        oc::gpu::PhotonMap pm;
        oc::gpu::BeamMap bm;
        oc::gpu::Guide guide;
        oc::gpu::Deposits<RgbPhoton> dep;
    } o[2];
    oc::gpu::MapDesc md;
    md.accel = OC_GPU_ACCEL_NONE;
    for (int i = 0; i < 2; ++i) {
        o[i].pm = oc::gpu::PhotonMap(gdev[i], md);
        ASSERT_TRUE(o[i].pm.upload(pm));
        if (beams) {
            o[i].bm = oc::gpu::BeamMap(gdev[i], md);
            ASSERT_TRUE(o[i].bm.upload(bm));
        }
        o[i].guide = oc::gpu::Guide(gdev[i]);
        ASSERT_TRUE(o[i].guide.upload(g));
        o[i].dep = oc::gpu::Deposits<RgbPhoton>(gdev[i], 8);
        oc::gpu::DepositSlots<RgbPhoton> const s = o[i].dep.slots();
        ASSERT_EQ(cudaMemset(s.nodes, 0, 8 * sizeof(oc::PhotonNode)), cudaSuccess); // finite
        ASSERT_EQ(cudaMemset(s.stored, 1, 8), cudaSuccess);
        ASSERT_TRUE(o[i].dep.compact(8));
        oc::PhotonPass<RgbPhoton> pass(cpu);
        ASSERT_TRUE(o[i].dep.download(pass, 0));
        EXPECT_EQ(pass.count(), 8);
        ASSERT_EQ(cudaMemset(s.stored, 1, 8), cudaSuccess);
        ASSERT_TRUE(o[i].dep.compact(8)); // a store for the Download after the fault
    }
    EXPECT_GT(parent.stat("memory.bytes"), 0.0);

    queue_fault(nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaErrorIllegalAddress);
    r.faulted = true;
    std::thread([&] {
        EXPECT_EQ(current(), nullptr);
        for (int i = 0; i < 2; ++i) {
            auto const fails = [&](bool ok, bool allocates = false) {
                EXPECT_FALSE(ok);
                OCError const e = gdev[i].error();
                EXPECT_TRUE(e == OC_ERROR_DEVICE ||
                            (i == 0 && allocates && e == OC_ERROR_OUT_OF_MEMORY))
                    << e;
            };
            oc::PhotonPass<RgbPhoton> pass(cpu);
            fails(o[i].pm.upload(again), true);
            if (beams)
                fails(o[i].bm.upload(bm_again), true);
            fails(o[i].dep.compact(8));
            fails(o[i].dep.download(pass, 0));
            fails(o[i].pm.build(o[i].dep.arrays(), oc::Radius::deposited()), true);
            fails(o[i].guide.collect(g));
        }
        for (Objects& x : o)
            x = {};
        for (oc::gpu::Device& d : gdev) {
            EXPECT_EQ(d.stat("memory.bytes"), 0.0);
            d = {};
        }
        EXPECT_EQ(current(), nullptr);
    }).join();
    EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
    EXPECT_GT(r.allocs, 0);
    EXPECT_EQ(r.frees, r.allocs);
}

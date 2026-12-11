// GPU objects used and released after a sticky fault (critic G16, plan-m3 GL11, plan-m5 GH3b). The
// fault ends CUDA in the process (driver_types.h, cudaErrorIllegalAddress: "the process must be
// terminated and relaunched"), hence an executable of its own; it faults the GPU on purpose (an MMU
// fault, Xid 31 in the kernel log), so it runs only where CSK_TEST_STICKY_FAULT is set.
#include <causticskit/causticskit.hpp>

#include <cstdlib>
#include <cuda_runtime_api.h>
#include <thread>

#include <gtest/gtest.h>

#include "gpu_devices.h"

CSK_NAMESPACE_USE
using csk::RgbPhoton;

// Queues a store through a null pointer on `stream` (gpu_fault.cu).
void queue_fault(cudaStream_t stream);

// After the fault, from a thread with no context current, each object's call that would do work
// fails (plan-m5 GH3b; causticskit.h:13-14: the fault returns at every later call): uploads of
// CPU photon and beam maps of a new generation, a download and a copy of a photon map, a photon
// or beam store's Compact and non-empty Download, builds on the device, a find of pairs, a
// collect and the clears, with CSK_ERROR_DEVICE, or CSK_ERROR_OUT_OF_MEMORY where the host's
// allocator returns null as its cudaMalloc meets the fault (causticskit.h:11-12, 31-32); a
// CPU map's Knn build with the device succeeds (CSKPhotonMapDesc knn_device). Then every GPU
// object, holding device memory and, for the guide's tables and a download's copy, the parent's,
// then the GPU devices, are released: each allocation is freed through the host's allocator or
// cudaFree, every byte returns to its device, and no call throws (a throw out of the noexcept C ABI
// would end the process). On the legacy stream, as the test could not destroy a stream of its own.
TEST(GpuFault, ReleasesEveryObjectAfterAStickyFault) {
    if (!std::getenv("CSK_TEST_STICKY_FAULT"))
        GTEST_SKIP() << "faults the GPU on purpose: set CSK_TEST_STICKY_FAULT";
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const cpu(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<RgbPhoton> photons(cpu);
    photons.block(0).push({{0.0f, 0.0f, 0.0f}, 0.1f}, {});
    csk::PhotonMap pm(cpu), again(cpu);
    ASSERT_TRUE(pm.build(photons, csk::Radius::deposited()));
    photons.block(0).push({{1.0f, 0.0f, 0.0f}, 0.1f}, {});
    ASSERT_TRUE(again.build(photons, csk::Radius::deposited()));
    bool const beams = cpu.supports("beams");
    csk::BeamMap bm(cpu), bm_again(cpu);
    if (beams) {
        csk::BeamDeposits<csk::RgbBeam> pass(cpu);
        csk::beam::Header h{};
        h.p1 = {1.0f, 0.0f, 0.0f};
        h.radius = 0.1f;
        pass.block(0).push(h, {});
        ASSERT_TRUE(bm.build(pass, 0.1f));
        pass.block(0).push(h, {});
        ASSERT_TRUE(bm_again.build(pass, 0.1f));
    }
    CSKEmitter const em{7, 0};
    CSKCaster const ca{3, {0.0f, 0.0f, 0.0f}, 0.5f};
    float const prior = 1.0f;
    csk::Guide g(cpu);
    ASSERT_TRUE(g.build(csk::GuideDesc::pairs(&em, 1, &ca, 1, &prior)));

    Refuser r;
    csk::Device const parent = r.parent();
    csk::Device gdev[2] = {on(0, nullptr, &parent, &r), on(0, nullptr, &parent)};
    struct Objects {
        csk::PhotonMap pm, again; // again: a copy's source, and a find's map
        csk::BeamMap bm;
        csk::Guide guide;
        csk::PhotonDeposits<RgbPhoton> dep;
        csk::CullMask cull;
        csk::BeamDeposits<csk::RgbBeam> beams;
        csk::GpuPairs pairs;
        csk::GpuQueries queries; // the store's deposits, taken before the fault
    } o[2];
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_NONE;
    csk::BeamMapDesc bd;
    bd.gpu.accel = CSK_GPU_ACCEL_NONE;
    for (int i = 0; i < 2; ++i) {
        o[i].pm = csk::PhotonMap(gdev[i], md);
        ASSERT_TRUE(o[i].pm.upload(pm));
        o[i].again = csk::PhotonMap(gdev[i], md);
        ASSERT_TRUE(o[i].again.upload(again));
        if (beams) {
            o[i].bm = csk::BeamMap(gdev[i], bd);
            ASSERT_TRUE(o[i].bm.upload(bm));
        }
        o[i].guide = csk::Guide(gdev[i]);
        ASSERT_TRUE(o[i].guide.upload(g));
        o[i].dep = csk::PhotonDeposits<RgbPhoton>(gdev[i], 0, false, 8);
        csk::PhotonSlots<RgbPhoton> const s = o[i].dep.slots();
        ASSERT_EQ(cudaMemset(s.nodes, 0, 8 * sizeof(csk::PhotonNode)), cudaSuccess); // finite
        ASSERT_EQ(cudaMemset(s.stored, 1, 8), cudaSuccess);
        ASSERT_TRUE(o[i].dep.compact(8));
        csk::PhotonDeposits<RgbPhoton> pass(cpu);
        ASSERT_TRUE(o[i].dep.download(pass, 0));
        EXPECT_EQ(pass.count(), 8);
        ASSERT_EQ(cudaMemset(s.stored, 1, 8), cudaSuccess);
        ASSERT_TRUE(o[i].dep.compact(8)); // a store for the Download after the fault
        o[i].queries = csk::GpuQueries(o[i].dep.arrays());
        ASSERT_EQ(o[i].queries.count, 8u);
        o[i].cull = csk::CullMask(gdev[i], 1.0f);
        ASSERT_TRUE(o[i].cull);
        o[i].pairs = csk::GpuPairs(gdev[i], 8);
        ASSERT_TRUE(o[i].pairs);
        if (beams) {
            o[i].beams = csk::BeamDeposits<csk::RgbBeam>(gdev[i], 0, false, 8);
            csk::BeamSlots<csk::RgbBeam> const bs = o[i].beams.slots();
            uint64_t const count = 8;
            auto const append = [&] { // 8 finite beams
                ASSERT_EQ(cudaMemset(bs.headers, 0, 8 * sizeof(csk::beam::Header)), cudaSuccess);
                ASSERT_EQ(cudaMemset(bs.records, 0, 8 * sizeof(csk::RgbBeam)), cudaSuccess);
                ASSERT_EQ(cudaMemset(bs.keys, 0, 8 * sizeof(uint64_t)), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(bs.count, &count, sizeof(count), cudaMemcpyHostToDevice),
                          cudaSuccess);
            };
            append();
            ASSERT_TRUE(o[i].beams.compact());
            csk::BeamDeposits<csk::RgbBeam> beam_pass(cpu);
            ASSERT_TRUE(o[i].beams.download(beam_pass, 0));
            EXPECT_EQ(beam_pass.count(), 8);
            append();
            ASSERT_TRUE(o[i].beams.compact()); // a store for the calls after the fault
        }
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
                CSKError const e = gdev[i].error();
                EXPECT_TRUE(e == CSK_ERROR_DEVICE ||
                            (i == 0 && allocates && e == CSK_ERROR_OUT_OF_MEMORY))
                    << e;
            };
            csk::PhotonDeposits<RgbPhoton> pass(cpu);
            csk::PhotonMap into(cpu); // which a failed download empties
            fails(o[i].pm.download(into));
            fails(o[i].pm.upload(again), true);
            fails(o[i].pm.copy_from(o[1 - i].again), true);
            if (beams)
                fails(o[i].bm.upload(bm_again), true);
            fails(o[i].dep.download(pass, 0));
            fails(o[i].pm.build(o[i].dep.arrays(), csk::Radius::deposited()), true);
            fails(o[i].again.find_pairs(o[i].queries, o[i].pairs, [](uint64_t, uint64_t) {}));
            fails(o[i].dep.compact(8)); // last: it fails the store
            fails(o[i].guide.collect(g));
            fails(o[i].cull.clear());
            if (beams) {
                csk::BeamDeposits<csk::RgbBeam> beam_pass(cpu);
                fails(o[i].beams.compact());
                fails(o[i].beams.download(beam_pass, 0));
                fails(o[i].bm.build(o[i].beams, 0.1f), true);
                fails(o[i].bm.build(o[i].beams.arrays(), 0.1f), true);
                fails(o[i].beams.clear());
            }
            csk::PhotonDeposits<RgbPhoton> one(cpu);
            one.block(0).push({{0.0f, 0.0f, 0.0f}, 0.1f}, {});
            csk::PhotonMapDesc kd;
            kd.knn_device = gdev[i].get();
            csk::PhotonMap knn(cpu, kd);
            EXPECT_TRUE(knn.build(one, csk::Radius::knn()));
            EXPECT_EQ(knn.size(), 1u);
            EXPECT_EQ(cpu.error(), CSK_ERROR_NONE);
        }
        for (Objects& x : o)
            x = {};
        for (csk::Device& d : gdev) {
            EXPECT_EQ(d.stat("memory.bytes"), 0.0);
            d = {};
        }
        EXPECT_EQ(current(), nullptr);
    }).join();
    EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
    EXPECT_GT(r.allocs, 0);
    EXPECT_EQ(r.frees, r.allocs);
}

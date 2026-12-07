// The GPU photon and beam maps (plan-m3 2.3-2.5, GL5): uploads byte-equal to the CPU map, the
// generation skip, refusals, the memory an upload takes, what its builds pass OptiX, one CPU
// map on two GPUs (GL12), builds on the device over deposits there (GL9), and separate objects
// on separate threads (plan-m5 GH3d). The OptiX table is test_gpu_device.cpp's.
#include <optix_stubs.h>
// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <opencaustics/opencaustics_gpu.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "credit.h"
#include "deposit.h"
#include "devices.h"
#include "optix_harness.h"

OC_NAMESPACE_USE
using namespace oc;
using octest::DeviceArray;

namespace {

// An OptiX context on a CUDA device.
struct Optix {
    explicit Optix(int device = 0) {
        EXPECT_EQ(optixInit(), OPTIX_SUCCESS);
        EXPECT_EQ(cudaSetDevice(device), cudaSuccess);
        EXPECT_EQ(optixDeviceContextCreate(nullptr, nullptr, &context), OPTIX_SUCCESS);
    }
    ~Optix() { EXPECT_EQ(optixDeviceContextDestroy(context), OPTIX_SUCCESS); }
    OptixDeviceContext context = nullptr;
};

// The host's allocator, and the warnings its device reports.
struct Hook : Refuser {
    int warnings = 0;
};

void hook_error(void* u, OCError, OCSeverity s, char const*) {
    static_cast<Hook*>(u)->warnings += s == OC_SEVERITY_WARNING;
}

// A GPU device with OptiX (a context on the CUDA device), through the hook if one is given.
oc::gpu::Device gpu_device(OptixDeviceContext optix, Hook* h = nullptr, int device = 0) {
    oc::gpu::DeviceDesc gd;
    gd.cuda_device = device;
    gd.optix_context = optix;
    gd.memory_budget = 0;
    if (h) {
        gd.alloc = Refuser::alloc;
        gd.free = Refuser::free;
        gd.alloc_user = static_cast<Refuser*>(h);
        gd.error = hook_error;
        gd.error_user = h;
    }
    return oc::gpu::Device(gd);
}

// n deposits in the unit cube; a timed map's are Knn's, as v1 takes.
oc::PhotonMap cpu_map(oc::Device const& d, uint32_t n, oc::Radius const& r, bool timed = false) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    oc::PhotonPass<RgbPhoton> pass(d, 0, timed);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            Deposit dep{{u(), u(), u()}, 0.02f + 0.05f * u()};
            dep.host_bits = static_cast<uint16_t>(i);
            b.push(dep, {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}}, {u(), 0.1f});
        }
    }
    oc::PhotonMap m(d);
    EXPECT_TRUE(m.build(pass, r));
    return m;
}

template <class T> std::vector<unsigned char> host_bytes(T const* p, std::size_t n) {
    auto const* b = reinterpret_cast<unsigned char const*>(p);
    return {b, b + n * sizeof(T)};
}

template <class T> std::vector<unsigned char> device_bytes(T const* p, std::size_t n) {
    std::vector<unsigned char> v(n * sizeof(T));
    EXPECT_EQ(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    return v;
}

// n photons' bytes as a GPU map holds them (optix::Photon): each record, then its node.
std::vector<unsigned char> photon_bytes(PhotonNode const* nodes, RgbPhoton const* records,
                                        std::size_t n) {
    static_assert(sizeof(optix::Photon<RgbPhoton>) == sizeof(RgbPhoton) + sizeof(PhotonNode));
    std::vector<unsigned char> v;
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<unsigned char> const r = host_bytes(records + i, 1),
                                         d = host_bytes(nodes + i, 1);
        v.insert(v.end(), r.begin(), r.end());
        v.insert(v.end(), d.begin(), d.end());
    }
    return v;
}

template <class T> std::vector<T> download(T const* p, std::size_t n) {
    std::vector<T> v(n);
    EXPECT_EQ(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return v;
}

oc::gpu::MapDesc with(OCGpuAccel accel, bool compact = true) {
    oc::gpu::MapDesc md;
    md.accel = accel;
    md.compact = compact;
    return md;
}

constexpr OCGpuAccel kAccels[] = {OC_GPU_ACCEL_IAS, OC_GPU_ACCEL_GAS, OC_GPU_ACCEL_NONE};

// What optixAccelBuild is passed through a host table that records it: a build's flags and
// emitted properties, and a GAS's input's geometry flags.
struct Build {
    unsigned build_flags, emitted, geometry_flags;
};
std::vector<Build> builds;

OptixResult record_build(OptixDeviceContext c, CUstream s, OptixAccelBuildOptions const* o,
                         OptixBuildInput const* in, unsigned n, CUdeviceptr temp,
                         std::size_t temp_bytes, CUdeviceptr out, std::size_t out_bytes,
                         OptixTraversableHandle* h, OptixAccelEmitDesc const* emit,
                         unsigned emitted) {
    bool const gas = in->type == OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    builds.push_back({o->buildFlags, emitted, gas ? in->customPrimitiveArray.flags[0] : ~0u});
    return OPTIX_FUNCTION_TABLE_SYMBOL.optixAccelBuild(c, s, o, in, n, temp, temp_bytes, out,
                                                       out_bytes, h, emit, emitted);
}

// n deposits in the unit cube, every slot stored, record.guide naming slot i.
std::vector<Stored> deposits(uint32_t n) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<Stored> w(n);
    for (uint32_t i = 0; i < n; ++i) {
        w[i].d = {{u01(rng), u01(rng), u01(rng)}, 0.02f + 0.05f * u01(rng)};
        w[i].record = {{0.0f, 0.0f, 1.0f}, {u01(rng), u01(rng), u01(rng)}, i};
        w[i].store = 1;
    }
    return w;
}

// n beams in the unit cube; a timed map's widths are its neighbours'.
oc::BeamMap cpu_beams(oc::Device const& d, uint32_t n, bool timed = false) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    oc::BeamPass<RgbBeam> pass(d, 0, timed);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            beam::Header h;
            h.p0 = {u(), u(), u()};
            h.p1 = {u(), u(), u()};
            h.radius = 0.01f + 0.02f * u();
            h.host_bits = static_cast<uint16_t>(i);
            b.push(h, {{u(), u(), u()}, {0.5f, 0.5f, 0.5f}}, {u(), 0.1f});
        }
    }
    oc::BeamMap m(d);
    EXPECT_TRUE(m.build(pass, 0.1f));
    return m;
}

} // namespace

// Plan-m3 GL5: the device holds the CPU map's bytes, in its kd order, with its times, box and
// generation, under every accel, compacted or not: under NONE its arrays, under an IAS or GAS
// its records and nodes interleaved; Knn, Global and Deposited maps, timed or not. Each GPU map
// takes all four in turn, so its photons' memory grows and is reused for fewer.
TEST(GpuPhotonMap, CopiesTheCpuMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::gpu::Device const gd = gpu_device(optix.context);
    ASSERT_TRUE(gd);
    uint32_t const sizes[] = {1000, 1500, 600, 1200};
    oc::gpu::PhotonMap g[6];
    for (int i = 0; i < 6; ++i)
        g[i] = oc::gpu::PhotonMap(gd, with(kAccels[i % 3], i < 3));
    for (int policy = 0; policy < 4; ++policy) {
        oc::Radius const r = policy == 0   ? oc::Radius::knn(8, 0.1f)
                             : policy == 3 ? oc::Radius::deposited()
                                           : oc::Radius::global(0.05f, 2.0f / 3.0f, 0);
        uint32_t const n = sizes[policy];
        oc::PhotonMap const m = cpu_map(dev, n, r, policy == 0);
        PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
        ASSERT_EQ(v.n, n);
        ASSERT_EQ(v.times != nullptr, policy == 0);
        for (int i = 0; i < 6; ++i) {
            OCGpuAccel const accel = kAccels[i % 3];
            ASSERT_TRUE(g[i].upload(m)) << accel;
            EXPECT_EQ(g[i].generation(), m.generation());
            EXPECT_EQ(g[i].handle() != 0, accel != OC_GPU_ACCEL_NONE);
            OCGpuPhotonMapData d{};
            ASSERT_TRUE(ocGpuPhotonMapGetData(g[i].get(), &d));
            for (int a = 0; a < 3; ++a) {
                EXPECT_EQ(d.lo[a], v.lo[a]);
                EXPECT_EQ(d.hi[a], v.hi[a]);
            }
            PhotonMapView<RgbPhoton> const gv = g[i].view<RgbPhoton>();
            optix::Photons<RgbPhoton> const p = g[i].photons<RgbPhoton>();
            if (accel == OC_GPU_ACCEL_NONE) {
                ASSERT_EQ(gv.n, n);
                EXPECT_EQ(device_bytes(gv.nodes, n), host_bytes(v.nodes, n));
                EXPECT_EQ(device_bytes(gv.records, n), host_bytes(v.records, n));
                EXPECT_EQ(p.n, 0u);
            } else {
                ASSERT_EQ(p.n, n);
                EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(v.nodes, v.records, n));
                EXPECT_EQ(p.handle, g[i].handle());
                EXPECT_EQ(gv.n, 0u);
            }
            PhotonTime const* const times = accel == OC_GPU_ACCEL_NONE ? gv.times : p.times;
            if (v.times) {
                EXPECT_EQ(device_bytes(times, n), host_bytes(v.times, n));
            } else {
                EXPECT_EQ(times, nullptr);
            }
            EXPECT_EQ(g[i].photons<SpectralPhoton<4>>().n, 0u); // another record
            EXPECT_EQ(g[i].view<SpectralPhoton<4>>().n, 0u);
        }
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Critic G9: an upload at the map's generation makes no CUDA call, so it finds no host error
// pending; a map built again has another generation and is uploaded again, into the photons'
// memory of the last. Critic G18: Clear forgets the generation and frees it. A cleared CPU map
// empties the GPU map, at its generation, and frees it too.
TEST(GpuPhotonMap, SkipsTheGenerationItHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::gpu::Device const gd = gpu_device(optix.context, &h);
    oc::gpu::PhotonMap g(gd);
    oc::PhotonMap m = cpu_map(dev, 500, oc::Radius::deposited());
    int const before = h.allocs;
    ASSERT_TRUE(g.upload(m));
    int const allocs = h.allocs, fresh = allocs - before;
    uint32_t const first = m.generation();
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(h.allocs, allocs);
    m = cpu_map(dev, 500, oc::Radius::deposited()); // the same deposits, a new map
    ASSERT_NE(m.generation(), first);
    EXPECT_FALSE(g.upload(m)); // it would copy, so it finds the error and does nothing
    EXPECT_EQ(gd.error(), OC_ERROR_DEVICE);
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(g.generation(), first);
    EXPECT_EQ(g.size(), 500u);
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.generation(), m.generation());
    EXPECT_EQ(h.allocs - allocs, fresh - 1); // all but the photons'

    g.clear();
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(gd.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.size(), 500u);
    EXPECT_NE(g.handle(), 0u);

    m.clear();
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), m.generation());
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(g.photons<RgbPhoton>().n, 0u);
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 GL5 and graft 9: the build's temp is freed before the compacted structure is
// allocated, so an upload holds at most its photons, its boxes (over its nodes' copy) and
// max(temp + output, output + compacted) of OptiX's sizes, and afterwards what the device
// charges.
TEST(GpuPhotonMap, PeaksWithinOptixsSizing) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    uint32_t const n = 4096;
    oc::PhotonMap const m = cpu_map(dev, n, oc::Radius::deposited());
    unsigned const flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    CUdeviceptr const aabbs = 256; // not read by the sizing
    OptixBuildInput in{};
    in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    in.customPrimitiveArray.aabbBuffers = &aabbs;
    in.customPrimitiveArray.numPrimitives = n;
    in.customPrimitiveArray.flags = &flags;
    in.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions o{};
    o.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    o.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{};
    ASSERT_EQ(optixAccelComputeMemoryUsage(optix.context, &o, &in, 1, &s), OPTIX_SUCCESS);
    auto const temp = static_cast<int64_t>(s.tempSizeInBytes),
               output = static_cast<int64_t>(s.outputSizeInBytes);
    int64_t const arrays = int64_t{n} * int64_t{sizeof(PhotonNode) + sizeof(RgbPhoton)},
                  boxes = int64_t{n} * int64_t{sizeof(OptixAabb)};
    for (OCGpuAccel accel : {OC_GPU_ACCEL_GAS, OC_GPU_ACCEL_IAS}) {
        Hook h;
        oc::gpu::Device const gd = gpu_device(optix.context, &h);
        oc::gpu::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        EXPECT_EQ(gd.stat("memory.bytes"), static_cast<double>(h.held));
        int64_t const gas = h.held - arrays; // with GAS; with IAS, also the IAS's
        if (accel == OC_GPU_ACCEL_GAS) {
            ASSERT_LT(gas, output) << "not compacted, so this tests nothing";
        }
        int64_t const bound = arrays + boxes + std::max(temp + output + 8, output + gas);
        EXPECT_LE(h.peak, bound) << "temp " << temp << " output " << output << " held " << h.held;
    }
}

// Plan-m3 GL5 and GL11: a refused allocation anywhere leaves the map empty, without a
// generation, with every byte returned and no CUDA error pending, and a retry uploads; but a
// refused compacted buffer keeps the structure uncompacted, as mr-sanders (accel.cpp:43), and
// warns, which each_refusal would reject. Without compaction a build allocates no size word and
// no compacted buffer. Each with every later allocation refused too (plan-m5 GH3e), where a GAS's
// refused compacted buffer warns and then fails an IAS at its instance.
TEST(GpuPhotonMap, ARefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::PhotonMap const m = cpu_map(dev, 2000, oc::Radius::knn(8, 0.1f), true);
    for (int i = 0; i < 12; ++i) {
        OCGpuAccel const accel = kAccels[i % 3];
        bool const compact = i % 6 < 3;
        Hook h;
        h.persistent = i > 5;
        oc::gpu::Device const gd = gpu_device(optix.context, &h);
        oc::gpu::PhotonMap g(gd, with(accel, compact));
        ASSERT_TRUE(g.upload(m));
        int const allocs = h.allocs;
        int refused = 0;
        for (int k = 1; k <= allocs; ++k) {
            g.clear();
            h.refuse = k;
            int const warnings = h.warnings;
            if (g.upload(m)) {
                EXPECT_EQ(h.warnings, warnings + 1) << "allocation " << k;
                EXPECT_EQ(g.size(), m.size());
                EXPECT_NE(g.handle(), 0u);
            } else {
                ++refused;
                std::string message;
                EXPECT_EQ(gd.error(&message), OC_ERROR_OUT_OF_MEMORY) << "allocation " << k;
                EXPECT_NE(message.find("refused"), std::string::npos) << message;
                EXPECT_EQ(g.size(), 0u);
                EXPECT_EQ(g.generation(), 0u);
                EXPECT_EQ(h.held, 0) << "allocation " << k;
                EXPECT_EQ(gd.stat("memory.bytes"), 0.0) << "allocation " << k;
                h.refuse = 0;
                EXPECT_TRUE(g.upload(m)) << "allocation " << k;
                EXPECT_EQ(g.size(), m.size());
            }
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }
        // NONE: nodes, records, times. With an accel the photons, the records' copy, times, the
        // nodes' copy, the IAS's instance, and each build's temp, output and, compacting, its
        // size word
        int const build = compact ? 3 : 2;
        EXPECT_EQ(refused, accel == OC_GPU_ACCEL_NONE  ? 3
                           : accel == OC_GPU_ACCEL_GAS ? 4 + build
                                                       : 5 + 2 * build + (h.persistent && compact))
            << accel << " compact " << compact << " persistent " << h.persistent;
        if (!compact) {
            EXPECT_EQ(refused, allocs);
        }
        g.clear();
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
}

// Plan-m3 graft 12: a PerQuery map's radii are its queries', so it has no boxes; it is copied
// for the kd walk (NONE) and refused with an acceleration structure. Empty, cleared or built so,
// it uploads under any.
TEST(GpuPhotonMap, TakesPerQueryWithoutAccel) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::gpu::Device const gd = gpu_device(optix.context);
    oc::PhotonMap m = cpu_map(dev, 100, oc::Radius::per_query());
    for (OCGpuAccel accel : kAccels) {
        oc::gpu::PhotonMap g(gd, with(accel));
        bool const none = accel == OC_GPU_ACCEL_NONE;
        EXPECT_EQ(g.upload(m), none);
        EXPECT_EQ(gd.error(), none ? OC_ERROR_NONE : OC_ERROR_UNSUPPORTED);
        EXPECT_EQ(g.size(), none ? 100u : 0u);
        EXPECT_EQ(g.generation(), none ? m.generation() : 0u);
    }
    m.clear();
    oc::gpu::PhotonMap g(gd);
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(g.generation(), m.generation());
    ASSERT_TRUE(m.build(oc::PhotonPass<RgbPhoton>(dev), oc::Radius::per_query()));
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(g.generation(), m.generation());
}

// Plan-m3 2.3 and critic G15: what the builds pass OptiX, seen through the host's table, which
// the runtime calls OptiX through. The GAS's input has the desc's geometry flags, a photon map's
// REQUIRE_SINGLE_ANYHIT_CALL by default (optix_programs.h), and both builds allow compaction
// and emit its size only when the desc compacts.
TEST(GpuPhotonMap, BuildsWithTheDescsFlags) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    OptixFunctionTable table = OPTIX_FUNCTION_TABLE_SYMBOL;
    table.optixAccelBuild = record_build;
    oc::gpu::DeviceDesc gd;
    gd.optix_context = optix.context;
    gd.optix_function_table = &table;
    oc::gpu::Device const g(gd);
    ASSERT_TRUE(g);
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::PhotonMap const m = cpu_map(dev, 100, oc::Radius::deposited());
    for (unsigned flags : {OC_GPU_GEOMETRY_FLAGS_DEFAULT, unsigned{OPTIX_GEOMETRY_FLAG_NONE}})
        for (bool compact : {true, false}) {
            oc::gpu::MapDesc md = with(OC_GPU_ACCEL_IAS, compact);
            md.geometry_flags = flags;
            oc::gpu::PhotonMap gm(g, md);
            builds.clear();
            ASSERT_TRUE(gm.upload(m));
            ASSERT_EQ(builds.size(), 2u); // the GAS, then the IAS
            EXPECT_EQ(builds[0].geometry_flags,
                      flags == OC_GPU_GEOMETRY_FLAGS_DEFAULT
                          ? unsigned{OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}
                          : flags);
            for (Build const& b : builds) {
                EXPECT_EQ((b.build_flags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION) != 0, compact);
                EXPECT_EQ(b.emitted, compact ? 1u : 0u);
            }
        }
}

// Plan-m3 2.3 and critic G15: a GPU device's map, an acceleration structure only with OptiX,
// within OptiX's limits on the instance's offset and mask.
TEST(GpuPhotonMap, ChecksItsDeviceAndDesc) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::gpu::Device const with_optix = gpu_device(optix.context);
    oc::gpu::Device const without = gpu_device(nullptr);
    uint32_t bits = 0;
    ASSERT_EQ(optixDeviceContextGetProperty(
                  optix.context, OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK,
                  &bits, sizeof(bits)),
              OPTIX_SUCCESS);
    std::string message;
    EXPECT_FALSE(oc::gpu::PhotonMap(dev));
    EXPECT_EQ(dev.error(&message), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(message.find("CPU device"), std::string::npos) << message;
    for (OCGpuAccel accel : kAccels) {
        bool const none = accel == OC_GPU_ACCEL_NONE;
        EXPECT_EQ(bool(oc::gpu::PhotonMap(without, with(accel))), none);
        EXPECT_EQ(without.error(), none ? OC_ERROR_NONE : OC_ERROR_INVALID_ARGUMENT);
        EXPECT_TRUE(oc::gpu::PhotonMap(with_optix, with(accel)));
        // The instance's fields bind only an IAS.
        oc::gpu::MapDesc md = with(accel);
        md.sbt_offset = UINT32_MAX;
        EXPECT_EQ(bool(oc::gpu::PhotonMap(with_optix, md)), accel != OC_GPU_ACCEL_IAS);
        if (bits < 32) {
            md = with(accel);
            md.visibility_mask = 1u << bits;
            EXPECT_EQ(bool(oc::gpu::PhotonMap(with_optix, md)), accel != OC_GPU_ACCEL_IAS);
        }
    }
    EXPECT_EQ(with_optix.error(&message), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(message.find("limits"), std::string::npos) << message;
    oc::gpu::MapDesc md = with(static_cast<OCGpuAccel>(3));
    EXPECT_FALSE(oc::gpu::PhotonMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    md = with(OC_GPU_ACCEL_IAS);
    md.size = 0;
    EXPECT_FALSE(oc::gpu::PhotonMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewGpuPhotonMap(with_optix.get(), nullptr), nullptr);
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    oc::gpu::PhotonMap g(with_optix);
    EXPECT_FALSE(ocGpuPhotonMapUpload(g.get(), nullptr));
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 GL12: one CPU map uploaded to GPU devices on two CUDA devices, each called with the
// other's context current, which every call leaves current: each copy is the CPU map's bytes on
// its own GPU, and a refusal, the memory held and a clear are each device's own.
TEST(GpuPhotonMap, TwoGpusTakeOneCpuMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    Optix const optix[2] = {Optix(0), Optix(1)};
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::PhotonMap const m = cpu_map(dev, 1000, oc::Radius::knn(8, 0.1f), true);
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    CUcontext primary[2] = {};
    oc::gpu::Device g[2];
    oc::gpu::PhotonMap gm[2];
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        primary[i] = current();
        g[i] = gpu_device(optix[i].context, nullptr, i);
        gm[i] = oc::gpu::PhotonMap(g[i]);
        ASSERT_TRUE(gm[i]);
    }
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cuCtxSetCurrent(primary[1 - i]), CUDA_SUCCESS);
        ASSERT_TRUE(g[i].set_memory_budget(1));
        EXPECT_FALSE(gm[i].upload(m));
        EXPECT_EQ(g[1 - i].error(), OC_ERROR_NONE); // first, as error() clears
        EXPECT_EQ(g[i].error(), OC_ERROR_OUT_OF_MEMORY);
        ASSERT_TRUE(g[i].set_memory_budget(0));
        ASSERT_TRUE(gm[i].upload(m));
        EXPECT_EQ(current(), primary[1 - i]);
        optix::Photons<RgbPhoton> const gv = gm[i].photons<RgbPhoton>();
        ASSERT_EQ(gv.n, v.n);
        cudaPointerAttributes a{};
        ASSERT_EQ(cudaPointerGetAttributes(&a, gv.photons), cudaSuccess);
        EXPECT_EQ(a.device, i);
        EXPECT_EQ(device_bytes(gv.photons, v.n), photon_bytes(v.nodes, v.records, v.n));
        EXPECT_EQ(device_bytes(gv.times, v.n), host_bytes(v.times, v.n));
    }
    double const held = g[1].stat("memory.bytes");
    EXPECT_GT(g[0].stat("memory.bytes"), 0.0);
    EXPECT_GT(held, 0.0);
    ASSERT_EQ(cuCtxSetCurrent(primary[1]), CUDA_SUCCESS);
    gm[0].clear();
    EXPECT_EQ(current(), primary[1]);
    EXPECT_EQ(g[0].stat("memory.bytes"), 0.0);
    EXPECT_EQ(g[1].stat("memory.bytes"), held);
    EXPECT_EQ(gm[1].generation(), m.generation());
    ASSERT_EQ(cuCtxSetCurrent(primary[0]), CUDA_SUCCESS);
    gm[1] = oc::gpu::PhotonMap(); // released
    EXPECT_EQ(current(), primary[0]);
    EXPECT_EQ(g[1].stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 GL9: a build on the device over a host's own arrays copies them, which stay as they
// were, and sets each deposit's radius by the policy, Global's oc::radius::global bit for bit
// (whatever was deposited) or Deposited's own, +inf kept, with the reserved fields zeroed; the
// map keeps the arrays' order and records, has no kd order and a generation of its own, and an
// upload copies again. A NaN or negative Deposited radius or a position that is not finite
// fails it (OC_ERROR_INVALID_ARGUMENT); Knn, PerQuery and timed deposits are refused
// (OC_ERROR_UNSUPPORTED), as are null arrays and a bad radius (OC_ERROR_INVALID_ARGUMENT);
// each leaves the map empty. No deposits build an empty map of a new generation.
TEST(GpuPhotonMap, BuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    oc::gpu::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    float const inf = std::numeric_limits<float>::infinity(),
                nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    for (Stored const& d : deposits(n)) {
        uint32_t const i = d.record.guide;
        nodes[i].pos = d.d.pos;
        nodes[i].radius = i < 3 ? inf : d.d.radius;
        nodes[i].oc_reach = 7.0f; // the host's, never read
        nodes[i].oc_axis = 3;
        nodes[i].host_bits = static_cast<uint16_t>(i);
        records[i] = d.record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    using Arrays = oc::gpu::DepositArrays<RgbPhoton>;
    Arrays const a{dn.get(), dr.get(), nullptr, n};
    oc::PhotonMap const cpu = cpu_map(dev, 10, oc::Radius::deposited());
    float const global = oc::radius::global(0.05f, 2.0f / 3.0f, 5, 2);
    uint32_t last = 0;
    for (bool const deposited : {false, true}) {
        oc::Radius const r =
            deposited ? oc::Radius::deposited() : oc::Radius::global(0.05f, 2.0f / 3.0f, 5);
        std::vector<PhotonNode> want = nodes;
        for (PhotonNode& w : want) {
            if (!deposited)
                w.radius = global;
            w.oc_reach = 0.0f;
            w.oc_axis = 0;
        }
        for (OCGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "deposited " << deposited << " accel " << accel);
            oc::gpu::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.upload(cpu));
            ASSERT_TRUE(g.build(a, r));
            EXPECT_EQ(g.size(), n);
            EXPECT_GT(g.generation(), std::max(last, cpu.generation()));
            last = g.generation();
            EXPECT_EQ(g.handle() != 0, accel != OC_GPU_ACCEL_NONE);
            EXPECT_EQ(g.view<RgbPhoton>().n, 0u); // no kd order
            OCGpuPhotonMapData d{};
            ASSERT_TRUE(ocGpuPhotonMapGetData(g.get(), &d));
            optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
            if (accel == OC_GPU_ACCEL_NONE) {
                EXPECT_EQ(p.n, 0u);
                EXPECT_EQ(device_bytes(d.nodes, n), host_bytes(want.data(), n));
                EXPECT_EQ(device_bytes(static_cast<RgbPhoton const*>(d.records), n),
                          host_bytes(records.data(), n));
            } else {
                ASSERT_EQ(p.n, n);
                EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(want.data(), records.data(), n));
            }
            EXPECT_EQ(d.times, nullptr);
            EXPECT_EQ(device_bytes(dn.get(), n), host_bytes(nodes.data(), n));
            ASSERT_TRUE(g.upload(cpu));
            EXPECT_EQ(g.size(), 10u);
        }
    }

    oc::gpu::PhotonMap g(gd);
    auto const refused = [&](Arrays const& b, oc::Radius const& r, OCError e) {
        ASSERT_TRUE(g.build(a, oc::Radius::deposited()));
        EXPECT_FALSE(g.build(b, r));
        EXPECT_EQ(gd.error(), e);
        EXPECT_EQ(g.size(), 0u);
        EXPECT_EQ(g.generation(), 0u);
        EXPECT_EQ(g.handle(), 0u);
    };
    refused(a, oc::Radius::knn(8, 0.1f), OC_ERROR_UNSUPPORTED);
    refused(a, oc::Radius::per_query(), OC_ERROR_UNSUPPORTED);
    DeviceArray<PhotonTime> const times(n);
    refused({dn.get(), dr.get(), times.get(), n}, oc::Radius::deposited(), OC_ERROR_UNSUPPORTED);
    refused(a, oc::Radius::global(0.0f, 2.0f / 3.0f, 0), OC_ERROR_INVALID_ARGUMENT);
    refused({nullptr, dr.get(), nullptr, n}, oc::Radius::deposited(), OC_ERROR_INVALID_ARGUMENT);
    for (float const bad : {nan, -1.0f, -0.0f}) {
        std::vector<PhotonNode> b = nodes;
        b[n / 2].radius = bad;
        DeviceArray<PhotonNode> const db(b);
        bool const zero = bad == 0.0f; // -0 >= 0: a radius that finds nothing
        if (zero) {
            EXPECT_TRUE(g.build(Arrays{db.get(), dr.get(), nullptr, n}, oc::Radius::deposited()));
        } else {
            refused({db.get(), dr.get(), nullptr, n}, oc::Radius::deposited(),
                    OC_ERROR_INVALID_ARGUMENT);
        }
        EXPECT_TRUE(
            g.build(Arrays{db.get(), dr.get(), nullptr, n}, oc::Radius::global(0.05f, 0.5f, 0)));
    }
    for (float const bad : {nan, inf, -inf}) {
        std::vector<PhotonNode> b = nodes;
        b[n - 1].pos.y = bad;
        DeviceArray<PhotonNode> const db(b);
        refused({db.get(), dr.get(), nullptr, n}, oc::Radius::global(0.05f, 0.5f, 0),
                OC_ERROR_INVALID_ARGUMENT);
    }
    oc::Radius const deposited = oc::Radius::deposited();
    ASSERT_TRUE(g.build(a, deposited));
    EXPECT_FALSE(ocGpuPhotonMapBuild(g.get(), nullptr, &deposited.desc));
    EXPECT_EQ(gd.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(g.size(), 0u);
    ASSERT_TRUE(g.build(Arrays{}, deposited));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_GT(g.generation(), last);
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Critic G17: a build over a store of deposits on the map's device takes its arrays and leaves
// it empty, without arrays until the next Compact allocates them again: a map with an accel
// frees them once its photons hold their copy, a NONE map holds them.
// Refused arguments leave the store as it was: Knn, a timed store, another device's deposits,
// a store that has failed (OC_ERROR_CAPACITY). A NaN Deposited radius fails the build after the
// store is taken, as ocPhotonMapBuild takes its pass.
TEST(GpuPhotonMap, BuildTakesTheStore) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::gpu::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<Stored> w = deposits(n);
    DeviceArray<Stored> const stored(w);
    auto const compact = [&](oc::gpu::Deposits<RgbPhoton>& dep, Stored const* from = nullptr) {
        queue_stores(dep.slots(), from ? from : stored.get(), n, nullptr);
        return dep.compact(n);
    };
    oc::gpu::Deposits<RgbPhoton> dep(gd, n), timed(gd, n, true), small(gd, n, false, n - 1),
        others(other, n);
    ASSERT_TRUE(compact(dep));
    ASSERT_TRUE(compact(timed));
    ASSERT_TRUE(compact(others));
    EXPECT_FALSE(compact(small));
    EXPECT_EQ(gd.error(), OC_ERROR_CAPACITY);
    oc::gpu::PhotonMap g(gd);
    oc::Radius const r = oc::Radius::deposited();
    auto const refused = [&](oc::gpu::Deposits<RgbPhoton>& d, oc::Radius const& rr, OCError e) {
        EXPECT_FALSE(g.build(d, rr));
        EXPECT_EQ(gd.error(), e);
        EXPECT_EQ(g.size(), 0u);
    };
    refused(dep, oc::Radius::knn(8, 0.1f), OC_ERROR_UNSUPPORTED);
    refused(timed, r, OC_ERROR_UNSUPPORTED);
    refused(others, r, OC_ERROR_INVALID_ARGUMENT);
    refused(small, r, OC_ERROR_CAPACITY);
    EXPECT_FALSE(ocGpuPhotonMapBuildDeposits(g.get(), nullptr, &r.desc));
    EXPECT_EQ(gd.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(timed.arrays().count, n);
    EXPECT_EQ(others.arrays().count, n);
    EXPECT_FALSE(small.compact(0)); // failed still
    EXPECT_EQ(gd.error(), OC_ERROR_CAPACITY);
    oc::gpu::DepositArrays<RgbPhoton> const a = dep.arrays();
    ASSERT_EQ(a.count, n);

    std::vector<PhotonNode> const nodes = download(a.nodes, n);
    std::vector<RgbPhoton> const records = download(a.records, n);
    ASSERT_TRUE(g.build(dep, r));
    optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
    EXPECT_EQ(p.n, n);
    EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(nodes.data(), records.data(), n));
    EXPECT_NE(g.handle(), 0u);
    EXPECT_EQ(dep.arrays().count, 0u);
    EXPECT_EQ(dep.arrays().nodes, nullptr);
    ASSERT_TRUE(compact(dep));
    oc::gpu::DepositArrays<RgbPhoton> const again = dep.arrays();
    EXPECT_EQ(again.count, n);
    EXPECT_NE(again.nodes, nullptr);
    EXPECT_EQ(photon_bytes(download(again.nodes, n).data(), download(again.records, n).data(), n),
              device_bytes(p.photons, n));
    // Plan-m3 2.5: with the host's CUDA error pending, either build does nothing, leaving it.
    uint32_t const built = g.generation();
    auto const pending = [&](bool ok) {
        EXPECT_FALSE(ok);
        EXPECT_EQ(gd.error(), OC_ERROR_DEVICE);
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
        EXPECT_EQ(g.size(), n);
        EXPECT_EQ(g.generation(), built);
        EXPECT_EQ(dep.arrays().count, n);
    };
    ASSERT_TRUE(host_error());
    pending(g.build(again, r));
    ASSERT_TRUE(host_error());
    pending(g.build(dep, r));
    oc::gpu::PhotonMap none(gd, with(OC_GPU_ACCEL_NONE));
    oc::gpu::DepositArrays<RgbPhoton> const held = dep.arrays();
    ASSERT_TRUE(none.build(dep, r));
    OCGpuPhotonMapData d{};
    ASSERT_TRUE(ocGpuPhotonMapGetData(none.get(), &d));
    EXPECT_EQ(static_cast<void const*>(d.nodes), static_cast<void const*>(held.nodes));
    EXPECT_EQ(d.records, static_cast<void const*>(held.records));
    EXPECT_EQ(dep.arrays().count, 0u);

    w[n / 2].d.radius = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<Stored> const bad(w);
    ASSERT_TRUE(dep.clear());
    ASSERT_TRUE(compact(dep, bad.get()));
    refused(dep, r, OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(dep.arrays().count, 0u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// OCGpuPhotonMapData's rule under an accel for records of any size or none: each photon is its
// record's bytes, then at the next multiple of 4 B its node, whether built over a store's arrays
// or taking the store.
TEST(GpuPhotonMap, InterleavesRecordsOfAnySizeOrNone) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::gpu::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<PhotonNode> nodes(n);
    for (Stored const& d : deposits(n)) {
        uint32_t const i = d.record.guide;
        nodes[i].pos = d.d.pos;
        nodes[i].radius = d.d.radius;
        nodes[i].host_bits = static_cast<uint16_t>(i);
    }
    std::vector<uint8_t> const stored(n, 1);
    oc::Radius const r = oc::Radius::deposited();
    oc::gpu::PhotonMap g(gd, with(OC_GPU_ACCEL_GAS));
    for (uint32_t const rb : {6u, 0u}) {
        SCOPED_TRACE(testing::Message() << "record_bytes " << rb);
        OCGpuDepositsDesc dd;
        ocGpuDepositsDescInit(&dd);
        dd.slots = n;
        dd.record_bytes = rb;
        oc::Handle<OCGpuDeposits, ocRetainGpuDeposits, ocReleaseGpuDeposits> const dep(
            ocNewGpuDeposits(gd.get(), &dd));
        OCGpuDepositSlots v{};
        ASSERT_TRUE(ocGpuDepositsGetSlots(dep.get(), &v));
        std::vector<unsigned char> records(std::size_t{n} * rb);
        for (std::size_t b = 0; b < records.size(); ++b)
            records[b] = static_cast<unsigned char>(b * 7 + 1);
        ASSERT_EQ(cudaMemcpy(v.nodes, nodes.data(), n * sizeof(PhotonNode), cudaMemcpyHostToDevice),
                  cudaSuccess);
        if (rb) {
            ASSERT_EQ(cudaMemcpy(v.records, records.data(), records.size(), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
        ASSERT_EQ(cudaMemcpy(v.stored, stored.data(), n, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_TRUE(ocGpuDepositsCompact(dep.get(), n));
        OCGpuDepositArrays a{};
        ASSERT_TRUE(ocGpuDepositsGetArrays(dep.get(), &a));
        ASSERT_EQ(a.count, n);
        std::vector<unsigned char> const node_bytes = host_bytes(nodes.data(), n);
        std::size_t const at = (rb + 3) / 4 * 4, pitch = at + sizeof(PhotonNode);
        auto const holds_the_rule = [&] {
            OCGpuPhotonMapData d{};
            ASSERT_TRUE(ocGpuPhotonMapGetData(g.get(), &d));
            ASSERT_EQ(d.count, n);
            EXPECT_EQ(d.record_bytes, rb);
            std::vector<unsigned char> const got =
                device_bytes(static_cast<unsigned char const*>(d.photons), n * pitch);
            for (std::size_t i = 0; i < n; ++i) {
                unsigned char const* const p = got.data() + i * pitch;
                unsigned char const* const rec = records.data() + i * rb;
                unsigned char const* const node = node_bytes.data() + i * sizeof(PhotonNode);
                ASSERT_TRUE(std::equal(rec, rec + rb, p)) << i;
                ASSERT_TRUE(std::equal(node, node + sizeof(PhotonNode), p + at)) << i;
            }
        };
        ASSERT_TRUE(ocGpuPhotonMapBuild(g.get(), &a, &r.desc));
        holds_the_rule();
        ASSERT_TRUE(ocGpuPhotonMapBuildDeposits(g.get(), dep.get(), &r.desc));
        holds_the_rule();
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 GL11 at GL9's sites: each allocation of a build on the device refused in turn
// (without compaction, whose refused buffer only warns: ARefusalLeavesItEmpty) fails it with
// the map empty, and a retry builds. Over arrays, with the store as it was: with an accel the
// photons and the nodes' copy, under NONE the nodes' and the records' copies, then the flag and
// the structures. Over a store: with an accel the photons, with the store as it was, then the
// flag on, with it taken, every byte of it returned. And the Compact after a take, whose store
// arrays a refusal leaves unallocated, the wave in its slots for the retry. Each with every
// later allocation refused too (plan-m5 GH3e).
TEST(GpuPhotonMap, EachBuildRefusalCanBeRetried) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    oc::gpu::Device const gd = gpu_device(optix.context, &h);
    uint32_t const n = 1000;
    DeviceArray<Stored> const stored(deposits(n));
    oc::gpu::Deposits<RgbPhoton> dep(gd, n);
    auto const compact = [&] {
        queue_stores(dep.slots(), stored.get(), n, nullptr);
        return dep.compact(n);
    };
    ASSERT_TRUE(compact());
    double const held = gd.stat("memory.bytes"),
                 store = static_cast<double>(n * (sizeof(PhotonNode) + sizeof(RgbPhoton)));
    oc::Radius const r = oc::Radius::global(0.05f, 2.0f / 3.0f, 0);
    for (int i = 0; i < 6; ++i) {
        OCGpuAccel const accel = kAccels[i % 3];
        h.persistent = i > 2;
        SCOPED_TRACE(testing::Message() << "accel " << accel << " persistent " << h.persistent);
        oc::gpu::PhotonMap g(gd, with(accel, false));
        auto const empty = [&] {
            EXPECT_EQ(g.size(), 0u);
            EXPECT_EQ(g.generation(), 0u);
            EXPECT_EQ(g.handle(), 0u);
        };
        // each structure's temp and output; an IAS's instance and its own
        int const sites = accel == OC_GPU_ACCEL_NONE ? 0 : accel == OC_GPU_ACCEL_GAS ? 2 : 5;
        oc::gpu::DepositArrays<RgbPhoton> const a = dep.arrays();
        EXPECT_EQ(each_refusal(
                      h, gd, [&] { return g.build(a, r); },
                      [&] {
                          empty();
                          EXPECT_EQ(dep.arrays().count, n);
                          EXPECT_EQ(gd.stat("memory.bytes"), held);
                      }),
                  3 + sites);
        g.clear();
        int kept = 0;
        EXPECT_EQ(each_refusal(
                      h, gd,
                      [&] {
                          int const k = std::exchange(h.refuse, 0);
                          bool const ok = dep.clear() && compact();
                          h.refuse = k;
                          return ok && g.build(dep, r);
                      },
                      [&] {
                          empty();
                          bool const taken = dep.arrays().count == 0;
                          kept += !taken;
                          EXPECT_EQ(gd.stat("memory.bytes"), taken ? held - store : held);
                      }),
                  (accel == OC_GPU_ACCEL_NONE ? 1 : 2) + sites);
        EXPECT_EQ(kept, accel == OC_GPU_ACCEL_NONE ? 0 : 1);
        EXPECT_EQ(dep.arrays().nodes, nullptr);
        double const built = gd.stat("memory.bytes");
        EXPECT_EQ(each_refusal(h, gd, compact,
                               [&] {
                                   EXPECT_EQ(dep.arrays().nodes, nullptr);
                                   EXPECT_EQ(gd.stat("memory.bytes"), built);
                               }),
                  2);
        EXPECT_EQ(dep.arrays().count, n);
    }
    dep = {};
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
}

// Plan-m3 GL5: a beam map's arrays are the CPU map's bytes, timed or not, under every accel,
// compacted or not, with its generation; and the builds take a beam map's DISABLE_ANYHIT
// (mr-sanders path_pool.cpp:919) by default, a desc's flags otherwise. Without beams a GPU
// device makes none.
TEST(GpuBeamMap, CopiesTheCpuMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    OptixFunctionTable table = OPTIX_FUNCTION_TABLE_SYMBOL;
    table.optixAccelBuild = record_build;
    oc::gpu::DeviceDesc gdd;
    gdd.optix_context = optix.context;
    gdd.optix_function_table = &table;
    oc::gpu::Device const gd(gdd);
    ASSERT_TRUE(gd);
    if (!dev.supports("beams")) {
        EXPECT_FALSE(oc::gpu::BeamMap(gd));
        EXPECT_EQ(gd.error(), OC_ERROR_UNSUPPORTED);
        GTEST_SKIP() << "no beams";
    }
    for (bool timed : {false, true}) {
        oc::BeamMap const m = cpu_beams(dev, 1000, timed);
        BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
        ASSERT_EQ(v.n, 1000u);
        ASSERT_EQ(v.times != nullptr, timed);
        for (int i = 0; i < 6; ++i) {
            OCGpuAccel const accel = kAccels[i % 3];
            oc::gpu::MapDesc md = with(accel, i < 3);
            if (timed)
                md.geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
            oc::gpu::BeamMap g(gd, md);
            builds.clear();
            ASSERT_TRUE(g.upload(m)) << accel;
            EXPECT_EQ(g.generation(), m.generation());
            EXPECT_EQ(g.size(), v.n);
            EXPECT_EQ(g.handle() != 0, accel != OC_GPU_ACCEL_NONE);
            ASSERT_EQ(builds.size(), accel == OC_GPU_ACCEL_IAS   ? 2u
                                     : accel == OC_GPU_ACCEL_GAS ? 1u
                                                                 : 0u);
            if (!builds.empty()) {
                EXPECT_EQ(builds[0].geometry_flags,
                          timed ? 0u : unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT});
            }
            BeamMapView<RgbBeam> const gv = g.view<RgbBeam>();
            ASSERT_EQ(gv.n, v.n);
            EXPECT_EQ(device_bytes(gv.headers, v.n), host_bytes(v.headers, v.n));
            EXPECT_EQ(device_bytes(gv.records, v.n), host_bytes(v.records, v.n));
            if (timed) {
                EXPECT_EQ(device_bytes(gv.times, v.n), host_bytes(v.times, v.n));
            } else {
                EXPECT_EQ(gv.times, nullptr);
            }
            EXPECT_EQ(g.view<SpectralPhoton<4>>().n, 0u); // another record
        }
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Critic G9 and G18, as GpuPhotonMap.SkipsTheGenerationItHolds: a held generation makes no CUDA
// call, a rebuilt map uploads again, Clear forgets the generation, a cleared map empties it.
TEST(GpuBeamMap, SkipsTheGenerationItHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    oc::Device const dev(oc::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    oc::gpu::Device const gd = gpu_device(optix.context, &h);
    oc::gpu::BeamMap g(gd);
    oc::BeamMap m = cpu_beams(dev, 500);
    ASSERT_TRUE(g.upload(m));
    int const allocs = h.allocs;
    uint32_t const first = m.generation();
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(h.allocs, allocs);
    m = cpu_beams(dev, 500);
    ASSERT_NE(m.generation(), first);
    EXPECT_FALSE(g.upload(m));
    EXPECT_EQ(gd.error(), OC_ERROR_DEVICE);
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(g.generation(), first);
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.generation(), m.generation());
    EXPECT_GT(h.allocs, allocs);

    g.clear();
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(h.held, 0);
    ASSERT_TRUE(g.upload(m));
    EXPECT_NE(g.handle(), 0u);

    m.clear();
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), m.generation());
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Plan-m3 GL5 and GL11, as GpuPhotonMap.ARefusalLeavesItEmpty: each of an upload's allocations
// refused in turn leaves the map empty, every byte returned, and a retry uploads; with every
// later allocation refused too (plan-m5 GH3e).
TEST(GpuBeamMap, ARefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    oc::BeamMap const m = cpu_beams(dev, 2000, true);
    for (int i = 0; i < 12; ++i) {
        OCGpuAccel const accel = kAccels[i % 3];
        bool const compact = i % 6 < 3;
        Hook h;
        h.persistent = i > 5;
        oc::gpu::Device const gd = gpu_device(optix.context, &h);
        oc::gpu::BeamMap g(gd, with(accel, compact));
        ASSERT_TRUE(g.upload(m));
        int const allocs = h.allocs;
        int refused = 0;
        for (int k = 1; k <= allocs; ++k) {
            g.clear();
            h.refuse = k;
            if (!g.upload(m)) {
                ++refused;
                EXPECT_EQ(gd.error(), OC_ERROR_OUT_OF_MEMORY) << "allocation " << k;
                EXPECT_EQ(g.size(), 0u);
                EXPECT_EQ(g.generation(), 0u);
                EXPECT_EQ(h.held, 0) << "allocation " << k;
                EXPECT_EQ(gd.stat("memory.bytes"), 0.0) << "allocation " << k;
                h.refuse = 0;
                EXPECT_TRUE(g.upload(m)) << "allocation " << k;
            }
            EXPECT_EQ(g.size(), m.size());
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }
        // headers, records, times; with an accel the boxes, the IAS's instance, and each
        // build's temp, output and, compacting, its size word (a refused compacted buffer warns)
        int const build = compact ? 3 : 2;
        EXPECT_EQ(refused, accel == OC_GPU_ACCEL_NONE  ? 3
                           : accel == OC_GPU_ACCEL_GAS ? 4 + build
                                                       : 5 + 2 * build + (h.persistent && compact))
            << accel << " compact " << compact << " persistent " << h.persistent;
        g.clear();
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
}

// Plan-m3 2.3 and critic G15: as a photon map's, a GPU device's, with an acceleration structure
// only on one with OptiX.
TEST(GpuBeamMap, ChecksItsDeviceAndDesc) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    oc::Device const dev(oc::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    oc::gpu::Device const with_optix = gpu_device(optix.context);
    oc::gpu::Device const without = gpu_device(nullptr);
    EXPECT_FALSE(oc::gpu::BeamMap(dev));
    EXPECT_EQ(dev.error(), OC_ERROR_INVALID_ARGUMENT);
    for (OCGpuAccel accel : kAccels) {
        bool const none = accel == OC_GPU_ACCEL_NONE;
        EXPECT_EQ(bool(oc::gpu::BeamMap(without, with(accel))), none);
        EXPECT_EQ(without.error(), none ? OC_ERROR_NONE : OC_ERROR_INVALID_ARGUMENT);
    }
    oc::gpu::MapDesc md = with(OC_GPU_ACCEL_IAS);
    md.sbt_offset = UINT32_MAX;
    EXPECT_FALSE(oc::gpu::BeamMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    oc::gpu::BeamMap g(with_optix);
    EXPECT_FALSE(ocGpuBeamMapUpload(g.get(), nullptr));
    EXPECT_EQ(with_optix.error(), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// What plan-m5 GH3d's work gives where it is documented in order: each store
// (opencaustics_gpu.h:257-258), each download, as the CPU map it builds, and the credits' sums.
struct Work {
    std::vector<unsigned char> stores, maps;
    std::vector<uint64_t> sums;
};

// 50 rounds on a GPU device, stream and objects of their own: n deposits stored and compacted, a
// build over the store, its download built on the CPU and uploaded (a new generation, so it
// copies), and credits, weighted by n, collected.
Work work(OptixDeviceContext optix, uint32_t n) {
    Stream s;
    oc::gpu::DeviceDesc gdd;
    gdd.stream = s.s;
    gdd.optix_context = optix;
    gdd.memory_budget = 0;
    oc::gpu::Device const gd(gdd);
    oc::Device const cpu(oc::DeviceDesc::defaults());
    OCEmitter const em{7, 0};
    OCCaster const ca{3, {0.0f, 0.0f, 0.0f}, 0.5f};
    float const prior = 1.0f;
    oc::Guide pairs(cpu);
    EXPECT_TRUE(pairs.build(oc::GuideDesc::pairs(&em, 1, &ca, 1, &prior)));
    uint32_t const cells = pairs.feedback().n;
    std::vector<Credit> c(4 * cells);
    for (uint32_t i = 0; i < c.size(); ++i)
        c[i] = {static_cast<guide::Channel>(i & 1u), i % cells,
                0.25f * static_cast<float>((i + n) % 7)};
    DeviceArray<Stored> const stored(deposits(n));
    DeviceArray<Credit> const credited(c);
    oc::gpu::Deposits<RgbPhoton> dep(gd, n);
    oc::gpu::PhotonMap g(gd);
    oc::gpu::Guide gg(gd);
    EXPECT_TRUE(gg.upload(pairs));
    Work w;
    auto const keep = [](std::vector<unsigned char>& to, std::vector<unsigned char> const& b) {
        to.insert(to.end(), b.begin(), b.end());
    };
    for (int round = 0; round < 50; ++round) {
        queue_stores(dep.slots(), stored.get(), n, s.s);
        EXPECT_TRUE(dep.compact(n));
        oc::gpu::DepositArrays<RgbPhoton> const a = dep.arrays();
        EXPECT_EQ(a.count, n);
        keep(w.stores, device_bytes(a.nodes, a.count));
        keep(w.stores, device_bytes(a.records, a.count));
        EXPECT_TRUE(g.build(a, oc::Radius::global(0.05f, 2.0f / 3.0f, 0)));
        oc::PhotonPass<RgbPhoton> pass(cpu);
        EXPECT_TRUE(dep.download(pass, 0));
        oc::PhotonMap m(cpu);
        EXPECT_TRUE(m.build(pass, oc::Radius::deposited()));
        EXPECT_TRUE(g.upload(m));
        OCPhotonMapData d{};
        EXPECT_TRUE(ocPhotonMapGetData(m.get(), &d));
        keep(w.maps, host_bytes(d.nodes, d.count));
        keep(w.maps, host_bytes(static_cast<RgbPhoton const*>(d.records), d.count));
        queue_credits(gg.feedback(), credited.get(), static_cast<uint32_t>(c.size()), s.s);
        EXPECT_TRUE(gg.collect(pairs));
    }
    guide::FeedbackView const f = pairs.feedback();
    w.sums.assign(f.surface, f.surface + f.n);
    w.sums.insert(w.sums.end(), f.beam, f.beam + f.n);
    EXPECT_EQ(gd.error(), OC_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    return w;
}

} // namespace

// Plan-m5 GH3d (opencaustics_gpu.h:18-19): separate objects may be used from separate threads. Two
// threads, each with a GPU device, stream, OptiX context, objects and inputs of its own on one GPU,
// give what each gives alone where that is documented in order; the inputs differ, so state the
// objects share would show. The structures' bytes are not compared (PLAN.md 7). It finds
// divergence and crashes, not races: TSan builds have no GPU.
TEST(GpuThreads, SeparateObjectsWorkAlike) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix[2];
    Work const want[2] = {work(optix[0].context, 1000), work(optix[1].context, 1001)};
    Work got[2];
    std::thread t[2];
    for (uint32_t i = 0; i < 2; ++i)
        t[i] = std::thread([&, i] { got[i] = work(optix[i].context, 1000 + i); });
    for (std::thread& x : t)
        x.join();
    for (int i = 0; i < 2; ++i) {
        EXPECT_TRUE(got[i].stores == want[i].stores) << i;
        EXPECT_TRUE(got[i].maps == want[i].maps) << i;
        EXPECT_TRUE(got[i].sums == want[i].sums) << i;
    }
}

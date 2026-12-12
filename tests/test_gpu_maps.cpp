// The GPU photon and beam maps: uploads byte-equal to the CPU map, the generation skip, refusals,
// the memory an upload takes, what its builds pass OptiX, one CPU map on two GPUs, builds on the
// device over deposits there and beams, the pairs a find gives, a beam find's too, and separate
// objects on separate threads.
// The OptiX table is test_gpu_device.cpp's.
#include <optix_stubs.h>
// After OptiX's headers, so that GpuDeviceDesc fills in their table.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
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

#include "gpu_credit.h"
#include "gpu_deposit.h"
#include "gpu_devices.h"
#include "gpu_lookup.h"
#include "optix_harness.h"
#include "spectral.h"
#include "support.h"

CSK_NAMESPACE_USE
using namespace csk;
using csktest::DeviceArray;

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

// The host's allocator, and the warnings its device reports: their count and the last.
struct Hook : Refuser {
    int warnings = 0;
    CSKError warned = CSK_ERROR_NONE;
    std::string warning;
};

void hook_error(void* u, CSKError code, CSKSeverity s, char const* message) {
    if (s != CSK_SEVERITY_WARNING)
        return;
    auto& h = *static_cast<Hook*>(u);
    ++h.warnings;
    h.warned = code;
    h.warning = message;
}

// A GPU device with OptiX (a context on the CUDA device), through the hook if one is given.
csk::Device gpu_device(OptixDeviceContext optix, Hook* h = nullptr, int device = 0) {
    csk::GpuDeviceDesc gd;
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
    return csk::Device(gd);
}

// n deposits in the unit cube, or all at one point of it; a timed pass's are Knn's, as v1 takes.
csk::PhotonDeposits<RgbPhoton> deposits(csk::Device const& d, uint32_t n, bool timed = false,
                                        bool apart = true) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    csk::PhotonDeposits<RgbPhoton> pass(d, cpu_desc(timed));
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < n; ++i) {
            Deposit dep{{u(), u(), u()}, 0.02f + 0.05f * u()};
            if (!apart)
                dep.pos = {0.25f, 0.5f, 0.75f};
            dep.host_bits = static_cast<uint16_t>(i);
            b.push(dep, {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}}, {u(), 0.1f});
        }
    }
    return pass;
}

// The map of n such deposits; with `gpu`, its Knn radii found there (knn_device).
csk::PhotonMap cpu_map(csk::Device const& d, uint32_t n, csk::Radius const& r, bool timed = false,
                       csk::Device const& gpu = {}, bool apart = true) {
    csk::PhotonMapDesc md;
    md.knn_device = gpu.get();
    csk::PhotonMap m(d, md);
    EXPECT_TRUE(m.build(deposits(d, n, timed, apart), r));
    return m;
}

template <class T> std::vector<unsigned char> host_bytes(T const* p, std::size_t n) {
    auto const* b = reinterpret_cast<unsigned char const*>(p);
    return {b, b + n * sizeof(T)};
}

// A CPU map's bytes: its nodes, records and times.
std::vector<unsigned char> map_bytes(csk::PhotonMap const& m) {
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    std::vector<unsigned char> b = host_bytes(v.nodes, v.n);
    for (std::vector<unsigned char> const& more :
         {host_bytes(v.records, v.n), host_bytes(v.times, v.times ? v.n : 0)})
        b.insert(b.end(), more.begin(), more.end());
    return b;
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

template <class D = csk::PhotonMapDesc> D with(CSKGpuAccel accel, bool compact = true) {
    D md;
    md.gpu.accel = accel;
    md.gpu.compact = compact;
    return md;
}

constexpr CSKGpuAccel kAccels[] = {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE};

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

// The host bits deposit i carries.
uint16_t bits_of(uint32_t i) {
    return static_cast<uint16_t>(~i);
}

// n deposits in the unit cube, every slot stored, record.guide naming slot i.
std::vector<Stored> deposits(uint32_t n) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<Stored> w(n);
    for (uint32_t i = 0; i < n; ++i) {
        w[i].d = {{u01(rng), u01(rng), u01(rng)}, 0.02f + 0.05f * u01(rng), bits_of(i)};
        w[i].record = {{0.0f, 0.0f, 1.0f}, {u01(rng), u01(rng), u01(rng)}, i};
        w[i].store = 1;
    }
    return w;
}

// The CPU's map of a wave's deposits, with their times if `timed`.
csk::PhotonMap cpu_map(csk::Device const& d, std::vector<Stored> const& w, csk::Radius const& r,
                       bool timed = false) {
    csk::PhotonDeposits<RgbPhoton> pass(d, cpu_desc(timed));
    {
        auto b = pass.block(0);
        for (Stored const& s : w)
            b.push(s.d, s.record, s.t);
    }
    csk::PhotonMap m(d);
    EXPECT_TRUE(m.build(pass, r));
    return m;
}

// A map's radius for each deposit of a wave, which its record's guide names, after checking
// that the map holds every one once as it was stored.
std::vector<float> radii(std::vector<Stored> const& w, PhotonNode const* nodes,
                         RgbPhoton const* records) {
    std::vector<float> r(w.size(), -1.0f);
    uint32_t bad = 0;
    for (std::size_t j = 0; j < w.size(); ++j) {
        uint32_t const i = records[j].guide;
        if (i >= w.size() || r[i] >= 0.0f) {
            ++bad;
            continue;
        }
        bad += std::memcmp(&nodes[j].pos, &w[i].d.pos, sizeof(Vec3f)) != 0 ||
               nodes[j].host_bits != w[i].d.host_bits ||
               std::memcmp(&records[j], &w[i].record, sizeof(RgbPhoton)) != 0;
        r[i] = nodes[j].radius;
    }
    EXPECT_EQ(bad, 0u);
    return r;
}

// Above CUB's scratch for the sorts here, which it does not document: 80 KiB at the largest
// (CUDA 13.4).
constexpr int64_t kCub = 128 << 10;

// photon_map.cpp's tree over nodes: `bad` counts those that break it. A split range's middle
// is its median along the widest axis of its bounds, a range's middle holds reach_range's
// reach if `reached` (under NONE), and the library's fields are zero elsewhere.
struct KdOrder {
    PhotonNode const* p;
    bool reached;
    uint32_t bad = 0;
    float reach(uint32_t lo, uint32_t hi) {
        if (lo >= hi)
            return 0.0f;
        uint32_t const mid = lo + (hi - lo) / 2;
        float r = 0.0f;
        if (hi - lo <= csk::detail::kLeaf) {
            for (uint32_t i = lo; i < hi; ++i) {
                r = std::max(r, p[i].radius);
                bad += p[i].csk_axis != 0 || (i != mid && p[i].csk_reach != 0.0f);
            }
        } else {
            csk::detail::Bounds3f box;
            for (uint32_t i = lo; i < hi; ++i)
                box = csk::detail::expand(box, p[i].pos);
            int const a = p[mid].csk_axis;
            if (a != box.max_extent()) {
                ++bad;
                return 0.0f;
            }
            for (uint32_t i = lo; i < hi; ++i)
                bad += i < mid ? p[i].pos[a] > p[mid].pos[a] : p[i].pos[a] < p[mid].pos[a];
            r = std::max({p[mid].radius, reach(lo, mid), reach(mid + 1, hi)});
        }
        bad += p[mid].csk_reach != (reached ? r : 0.0f);
        return r;
    }
};

// n beams in the unit cube, the same whether timed or not.
csk::BeamMap cpu_beams(csk::Device const& d, uint32_t n, bool timed = false,
                       CSKPixelFootprint const& f = {}) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    csk::BeamDeposits<RgbBeam> pass(d, cpu_desc(timed));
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
    BeamMapDesc bd;
    bd.pixel_footprint = f;
    csk::BeamMap m(d, bd);
    EXPECT_TRUE(m.build(pass));
    return m;
}

// n untimed beams in the unit cube for device appends, keyed in order, csk_reserved set (each
// build zeroes it).
std::vector<Appended> appended_beams(uint32_t n) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    std::vector<Appended> w(n);
    for (uint32_t i = 0; i < n; ++i) {
        w[i].b.p0 = {u(), u(), u()};
        w[i].b.p1 = {u(), u(), u()};
        w[i].b.radius = 0.01f + 0.02f * u();
        w[i].b.csk_reserved = static_cast<uint16_t>(i + 1);
        w[i].b.host_bits = static_cast<uint16_t>(i);
        w[i].record = {{u(), u(), u()}, {0.5f, 0.5f, 0.5f}};
        w[i].key = i;
        w[i].append = 1;
    }
    return w;
}

// The CPU's map of those beams.
csk::BeamMap cpu_beams(csk::Device const& d, std::vector<Appended> const& w) {
    csk::BeamDeposits<RgbBeam> pass(d);
    {
        auto b = pass.block(0);
        for (Appended const& a : w)
            b.push(a.b, a.record);
    }
    csk::BeamMap m(d);
    EXPECT_TRUE(m.build(pass));
    return m;
}

} // namespace

// The device holds the CPU map's bytes, in its kd order, with its times, box and generation, under
// every accel, compacted or not: under NONE its arrays, under an IAS or GAS its records and nodes
// interleaved; Knn, Global and Deposited maps, timed or not. Each GPU map takes all four in turn,
// so its photons' memory grows and is reused for fewer.
TEST(GpuPhotonMap, CopiesTheCpuMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    ASSERT_TRUE(gd);
    uint32_t const sizes[] = {1000, 1500, 600, 1200};
    csk::PhotonMap g[6];
    for (int i = 0; i < 6; ++i)
        g[i] = csk::PhotonMap(gd, with(kAccels[i % 3], i < 3));
    for (int policy = 0; policy < 4; ++policy) {
        csk::Radius const r = policy == 0   ? csk::Radius::knn(8, 0.1f)
                              : policy == 3 ? csk::Radius::deposited()
                                            : csk::Radius::global(0.05f, 2.0f / 3.0f, 0);
        uint32_t const n = sizes[policy];
        csk::PhotonMap const m = cpu_map(dev, n, r, policy == 0);
        PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
        ASSERT_EQ(v.n, n);
        ASSERT_EQ(v.times != nullptr, policy == 0);
        for (int i = 0; i < 6; ++i) {
            CSKGpuAccel const accel = kAccels[i % 3];
            ASSERT_TRUE(g[i].upload(m)) << accel;
            EXPECT_EQ(g[i].generation(), m.generation());
            EXPECT_EQ(g[i].handle() != 0, accel != CSK_GPU_ACCEL_NONE);
            CSKPhotonMapData d{};
            ASSERT_TRUE(cskPhotonMapGetData(g[i].get(), &d));
            for (int a = 0; a < 3; ++a) {
                EXPECT_EQ(d.lo[a], v.lo[a]);
                EXPECT_EQ(d.hi[a], v.hi[a]);
            }
            PhotonMapView<RgbPhoton> const gv = g[i].view<RgbPhoton>();
            optix::Photons<RgbPhoton> const p = g[i].photons<RgbPhoton>();
            if (accel == CSK_GPU_ACCEL_NONE) {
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
            PhotonTime const* const times = accel == CSK_GPU_ACCEL_NONE ? gv.times : p.times;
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

// An upload at the map's generation makes no CUDA call, so it finds no host error pending; a map
// built again has another generation and is uploaded again, into the photons' memory of the last.
// Clear forgets the generation and frees it. A cleared CPU map empties the GPU map, at its
// generation, and frees it too.
TEST(GpuPhotonMap, SkipsTheGenerationItHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context, &h);
    csk::PhotonMap g(gd);
    csk::PhotonMap m = cpu_map(dev, 500, csk::Radius::deposited());
    int const before = h.allocs;
    ASSERT_TRUE(g.upload(m));
    int const allocs = h.allocs, fresh = allocs - before;
    uint32_t const first = m.generation();
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(h.allocs, allocs);
    m = cpu_map(dev, 500, csk::Radius::deposited()); // the same deposits, a new map
    ASSERT_NE(m.generation(), first);
    EXPECT_FALSE(g.upload(m)); // it would copy, so it finds the error and does nothing
    EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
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

// The build's temp is freed before the compacted structure is allocated, so an upload holds at most
// its photons, its boxes (over its nodes' copy) and max(temp + output, output + compacted) of
// OptiX's sizes, and afterwards what the device charges.
TEST(GpuPhotonMap, PeaksWithinOptixsSizing) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    uint32_t const n = 4096;
    csk::PhotonMap const m = cpu_map(dev, n, csk::Radius::deposited());
    unsigned const flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    CUdeviceptr const aabbs = 256; // not read by the sizing
    OptixBuildInput in{};
    in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    in.customPrimitiveArray.aabbBuffers = &aabbs;
    in.customPrimitiveArray.numPrimitives = n;
    in.customPrimitiveArray.flags = &flags;
    in.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions o{};
    // The default's flags, HIGH
    o.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    o.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{};
    ASSERT_EQ(optixAccelComputeMemoryUsage(optix.context, &o, &in, 1, &s), OPTIX_SUCCESS);
    auto const temp = static_cast<int64_t>(s.tempSizeInBytes),
               output = static_cast<int64_t>(s.outputSizeInBytes);
    int64_t const arrays = int64_t{n} * int64_t{sizeof(PhotonNode) + sizeof(RgbPhoton)},
                  boxes = int64_t{n} * int64_t{sizeof(OptixAabb)};
    for (CSKGpuAccel accel : {CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_IAS}) {
        Hook h;
        csk::Device const gd = gpu_device(optix.context, &h);
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        EXPECT_EQ(gd.stat("memory.bytes"), static_cast<double>(h.held));
        int64_t const gas = h.held - arrays; // with GAS; with IAS, also the IAS's
        if (accel == CSK_GPU_ACCEL_GAS) {
            ASSERT_LT(gas, output) << "not compacted, so this tests nothing";
        }
        int64_t const bound = arrays + boxes + std::max(temp + output + 8, output + gas);
        EXPECT_LE(h.peak, bound) << "temp " << temp << " output " << output << " held " << h.held;
    }
}

// A refused allocation anywhere leaves the map empty, without a generation, with every byte
// returned and no CUDA error pending, and a retry uploads; but a refused compacted buffer keeps the
// structure uncompacted, and warns, which each_refusal would reject. Without compaction a build
// allocates no size word and no compacted buffer. Each with every later allocation refused too,
// where a GAS's refused compacted buffer warns and then fails an IAS at its instance.
TEST(GpuPhotonMap, ARefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::PhotonMap const m = cpu_map(dev, 2000, csk::Radius::knn(8, 0.1f), true);
    for (int i = 0; i < 12; ++i) {
        CSKGpuAccel const accel = kAccels[i % 3];
        bool const compact = i % 6 < 3;
        Hook h;
        h.persistent = i > 5;
        csk::Device const gd = gpu_device(optix.context, &h);
        csk::PhotonMap g(gd, with(accel, compact));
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
                EXPECT_EQ(gd.error(&message), CSK_ERROR_OUT_OF_MEMORY) << "allocation " << k;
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
        EXPECT_EQ(refused, accel == CSK_GPU_ACCEL_NONE  ? 3
                           : accel == CSK_GPU_ACCEL_GAS ? 4 + build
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

// knn_device: a GPU device finds the Knn policy's radii, and the map is the CPU
// build's byte for byte, timed or not, capped or not, with fewer deposits than neighbours or
// all at one point, on every CUDA device and a stream of its own. The device takes the stage in
// two allocations, which it frees, up to 64 neighbours; more, no deposits and another policy
// are the CPU's, with no warning. Where the device fails at the stage (either allocation
// refused, a budget too small, a CUDA error of the host's pending, which stays) or the map's
// device refuses the radii's room, the map's device is warned once and the CPU finds them.
TEST(GpuPhotonMap, FindsTheCpuBuildsKnnRadii) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Hook host;
    csk::DeviceDesc dd;
    dd.memory = Refuser::memory;
    dd.memory_user = &host;
    dd.error = hook_error;
    dd.error_user = &host;
    csk::Device const dev(dd);
    for (int device = 0; device < cuda_devices(); ++device) {
        Stream const stream(device);
        Refuser h;
        csk::Device gd = on(device, stream.s, nullptr, &h);
        ASSERT_TRUE(gd);
        // The same map as the CPU's, in `taken` allocations of the device's, after one warning
        // of `warned` if any, with CUDA's error as it was.
        auto const expect_same = [&](uint32_t n, csk::Radius const& r, bool timed, int taken,
                                     CSKError warned = CSK_ERROR_NONE,
                                     cudaError_t pending = cudaSuccess, bool apart = true) {
            int const allocs = h.allocs, warnings = host.warnings;
            csk::PhotonMap const with = cpu_map(dev, n, r, timed, gd, apart);
            EXPECT_EQ(h.allocs - allocs, taken);
            EXPECT_EQ(h.held, 0);
            EXPECT_EQ(host.warnings - warnings, warned != CSK_ERROR_NONE) << host.warning;
            if (warned != CSK_ERROR_NONE) {
                EXPECT_EQ(host.warned, warned) << host.warning;
            }
            EXPECT_EQ(with.size(), n);
            EXPECT_TRUE(map_bytes(with) == map_bytes(cpu_map(dev, n, r, timed, {}, apart)));
            EXPECT_EQ(dev.error(), CSK_ERROR_NONE);
            EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
            EXPECT_EQ(cudaGetLastError(), pending);
        };
        for (uint32_t n : {0u, 1u, 9u, 3000u, 200000u})
            for (uint32_t knn : {1u, 8u, 16u, 64u, 65u})
                for (float cap : {3.40282347e38f, 0.02f})
                    for (bool timed : {false, true}) {
                        SCOPED_TRACE(testing::Message()
                                     << "device " << device << " n " << n << " knn " << knn
                                     << " cap " << cap << " timed " << timed);
                        expect_same(n, csk::Radius::knn(knn, cap), timed, n && knn <= 64 ? 2 : 0);
                    }
        for (uint32_t n : {9u, 3000u}) {
            SCOPED_TRACE(testing::Message() << n << " at one point");
            expect_same(n, csk::Radius::knn(), false, 2, CSK_ERROR_NONE, cudaSuccess, false);
        }
        for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 0),
                                     csk::Radius::deposited(), csk::Radius::per_query()})
            expect_same(3000, r, false, 0);
        for (int k = 1; k <= 2; ++k)
            for (bool persistent : {false, true}) {
                SCOPED_TRACE(testing::Message() << "allocation " << k << " refused");
                h.refuse = k;
                h.persistent = persistent;
                expect_same(3000, csk::Radius::knn(), false, k - 1, CSK_ERROR_OUT_OF_MEMORY);
                EXPECT_NE(host.warning.find("refused"), std::string::npos) << host.warning;
                h.refuse = 0;
            }
        ASSERT_TRUE(gd.set_memory_budget(3000 * sizeof(PhotonNode)));
        expect_same(3000, csk::Radius::knn(), false, 1, CSK_ERROR_OUT_OF_MEMORY);
        ASSERT_TRUE(gd.set_memory_budget(0));
        expect_same(3000, csk::Radius::knn(), false, 2);

        ASSERT_TRUE(host_error());
        expect_same(3000, csk::Radius::knn(), false, 0, CSK_ERROR_DEVICE,
                    cudaErrorMemoryAllocation);
        EXPECT_NE(host.warning.find("pending"), std::string::npos) << host.warning;

        // The map's device refuses the build's k-th reservation: a build without it fails, and
        // one without the radii's room is the CPU's.
        std::vector<unsigned char> const want = map_bytes(cpu_map(dev, 3000, csk::Radius::knn()));
        bool built = false;
        for (int k = 1; !built; ++k) {
            csk::PhotonDeposits<RgbPhoton> const pass = deposits(dev, 3000);
            csk::PhotonMapDesc md;
            md.knn_device = gd.get();
            csk::PhotonMap m(dev, md);
            int const allocs = h.allocs, warnings = host.warnings;
            host.refuse = k;
            built = m.build(pass, csk::Radius::knn());
            ASSERT_EQ(std::exchange(host.refuse, 0), 0) << "no reservation is the radii's";
            EXPECT_EQ(host.warnings - warnings, built) << "reservation " << k;
            EXPECT_EQ(dev.error(), built ? CSK_ERROR_NONE : CSK_ERROR_OUT_OF_MEMORY);
            EXPECT_EQ(h.allocs, allocs) << "reservation " << k;
            if (built) {
                EXPECT_EQ(host.warned, CSK_ERROR_OUT_OF_MEMORY);
                EXPECT_NE(host.warning.find("photon map: radii"), std::string::npos)
                    << host.warning;
                EXPECT_TRUE(map_bytes(m) == want);
            }
        }
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
}

// A CPU map keeps its knn_device alive, and a run's build finds its radii there too.
TEST(GpuPhotonMap, KnnDeviceLivesWithItsMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const dev(csk::DeviceDesc::defaults());
    Refuser h;
    csk::Device gd = on(0, nullptr, nullptr, &h);
    ASSERT_TRUE(gd);
    csk::PhotonMapDesc md;
    md.knn_device = gd.get();
    csk::PhotonMap m(dev, md);
    gd = {};
    std::vector<Stored> const w = deposits(3000);
    csk::PhotonDeposits<RgbPhoton> const pass(dev);
    std::vector<unsigned char> used;
    ASSERT_TRUE(m.run_passes(
        pass, w.size(), csk::Radius::knn(),
        [&](uint64_t first, uint64_t last) {
            auto b = pass.block(static_cast<uint32_t>(first));
            for (uint64_t i = first; i < last; ++i)
                b.push(w[i].d, w[i].record, w[i].t);
        },
        [&](uint64_t, uint64_t) { used = map_bytes(m); }));
    EXPECT_EQ(h.allocs, 2);
    EXPECT_TRUE(used == map_bytes(cpu_map(dev, w, csk::Radius::knn())));
}

// A PerQuery map's radii are its queries', so it uploads under every accel with no structure for
// csk::optix's programs: its finds box the queries.
TEST(GpuPhotonMap, TakesPerQueryUnderEveryAccel) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    csk::PhotonMap const m = cpu_map(dev, 100, csk::Radius::per_query());
    for (CSKGpuAccel accel : kAccels) {
        csk::PhotonMap g(gd, with(accel));
        EXPECT_TRUE(g.upload(m));
        EXPECT_EQ(g.size(), 100u);
        EXPECT_EQ(g.generation(), m.generation());
        EXPECT_EQ(g.handle(), 0u);
        EXPECT_EQ(g.photons<RgbPhoton>().n, 0u);
    }
}

// What the builds pass OptiX, seen through the host's table, which the runtime calls OptiX through.
// The GAS's input has the desc's geometry flags, a photon map's REQUIRE_SINGLE_ANYHIT_CALL by
// default (optix_programs.h); both builds take the preference of the desc's quality,
// PREFER_FAST_TRACE by default, and allow compaction and emit its size only when the desc compacts.
TEST(GpuPhotonMap, BuildsWithTheDescsFlags) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    OptixFunctionTable table = OPTIX_FUNCTION_TABLE_SYMBOL;
    table.optixAccelBuild = record_build;
    csk::GpuDeviceDesc gd;
    gd.optix_context = optix.context;
    gd.optix_function_table = &table;
    csk::Device const g(gd);
    ASSERT_TRUE(g);
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::PhotonMap const m = cpu_map(dev, 100, csk::Radius::deposited());
    unsigned const prefer[] = {OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, OPTIX_BUILD_FLAG_NONE,
                               OPTIX_BUILD_FLAG_PREFER_FAST_TRACE}; // LOW to HIGH
    uint32_t k = 0;
    for (unsigned flags : {CSK_GPU_GEOMETRY_FLAGS_DEFAULT, unsigned{OPTIX_GEOMETRY_FLAG_NONE}})
        for (bool compact : {true, false}) {
            uint32_t const q = k++ % 3;
            csk::PhotonMapDesc md = with(CSK_GPU_ACCEL_IAS, compact);
            md.gpu.geometry_flags = flags;
            if (q != CSK_BUILD_QUALITY_HIGH) // HIGH the default's
                md.build_quality = static_cast<CSKBuildQuality>(q);
            csk::PhotonMap gm(g, md);
            builds.clear();
            ASSERT_TRUE(gm.upload(m));
            ASSERT_EQ(builds.size(), 2u); // the GAS, then the IAS
            EXPECT_EQ(builds[0].geometry_flags,
                      flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT
                          ? unsigned{OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}
                          : flags);
            for (Build const& b : builds) {
                EXPECT_EQ(b.build_flags & ~unsigned{OPTIX_BUILD_FLAG_ALLOW_COMPACTION}, prefer[q]);
                EXPECT_EQ((b.build_flags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION) != 0, compact);
                EXPECT_EQ(b.emitted, compact ? 1u : 0u);
            }
        }
}

// A GPU device's map, an acceleration structure only with OptiX, within OptiX's limits on the
// instance's offset and mask.
TEST(GpuPhotonMap, ChecksItsDeviceAndDesc) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const with_optix = gpu_device(optix.context);
    csk::Device const without = gpu_device(nullptr);
    uint32_t bits = 0;
    ASSERT_EQ(optixDeviceContextGetProperty(
                  optix.context, OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK,
                  &bits, sizeof(bits)),
              OPTIX_SUCCESS);
    std::string message;
    for (CSKGpuAccel accel : kAccels) {
        bool const none = accel == CSK_GPU_ACCEL_NONE;
        EXPECT_EQ(bool(csk::PhotonMap(without, with(accel))), none);
        EXPECT_EQ(without.error(), none ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_TRUE(csk::PhotonMap(with_optix, with(accel)));
        // The instance's fields bind only an IAS.
        csk::PhotonMapDesc md = with(accel);
        md.gpu.sbt_offset = UINT32_MAX;
        EXPECT_EQ(bool(csk::PhotonMap(with_optix, md)), accel != CSK_GPU_ACCEL_IAS);
        if (bits < 32) {
            md = with(accel);
            md.gpu.visibility_mask = 1u << bits;
            EXPECT_EQ(bool(csk::PhotonMap(with_optix, md)), accel != CSK_GPU_ACCEL_IAS);
        }
    }
    EXPECT_EQ(with_optix.error(&message), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(message.find("limits"), std::string::npos) << message;
    csk::PhotonMapDesc md = with(static_cast<CSKGpuAccel>(3));
    EXPECT_FALSE(csk::PhotonMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    md = with(CSK_GPU_ACCEL_IAS);
    md.size = 0;
    EXPECT_FALSE(csk::PhotonMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    // Embree's REFIT refused under any accel.
    md = with(CSK_GPU_ACCEL_NONE);
    md.build_quality = static_cast<CSKBuildQuality>(3);
    EXPECT_FALSE(csk::PhotonMap(with_optix, md));
    EXPECT_EQ(with_optix.error(&message), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(message.find("build_quality"), std::string::npos) << message;
    csk::PhotonMap g(with_optix);
    EXPECT_FALSE(cskPhotonMapUpload(g.get(), nullptr));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// One CPU map uploaded to GPU devices on two CUDA devices, each called with the other's context
// current, which every call leaves current: each copy is the CPU map's bytes on its own GPU, and a
// refusal, the memory held and a clear are each device's own.
TEST(GpuPhotonMap, TwoGpusTakeOneCpuMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    Optix const optix[2] = {Optix(0), Optix(1)};
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::PhotonMap const m = cpu_map(dev, 1000, csk::Radius::knn(8, 0.1f), true);
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    CUcontext primary[2] = {};
    csk::Device g[2];
    csk::PhotonMap gm[2];
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        primary[i] = current();
        g[i] = gpu_device(optix[i].context, nullptr, i);
        gm[i] = csk::PhotonMap(g[i]);
        ASSERT_TRUE(gm[i]);
    }
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cuCtxSetCurrent(primary[1 - i]), CUDA_SUCCESS);
        ASSERT_TRUE(g[i].set_memory_budget(1));
        EXPECT_FALSE(gm[i].upload(m));
        EXPECT_EQ(g[1 - i].error(), CSK_ERROR_NONE); // first, as error() clears
        EXPECT_EQ(g[i].error(), CSK_ERROR_OUT_OF_MEMORY);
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
    gm[1] = csk::PhotonMap(); // released
    EXPECT_EQ(current(), primary[0]);
    EXPECT_EQ(g[1].stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// What a gather over m finds at 64 points, each photon by its record's guide, with its weight.
std::vector<std::pair<uint32_t, float>> gathered(csk::PhotonMap const& m) {
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<std::pair<uint32_t, float>> found;
    for (int k = 0; k < 64; ++k) {
        Query q;
        q.x = {u01(rng), u01(rng), u01(rng)};
        csk::gather(v, q, Kernel::Cone,
                    [&](uint32_t i, float w) { found.emplace_back(v.records[i].guide, w); });
    }
    std::sort(found.begin(), found.end());
    return found;
}

// A GPU map built on the device over the host's arrays of w, with Knn, Global or Deposited radii.
csk::Radius const kPolicies[] = {csk::Radius::knn(8, 0.1f), csk::Radius::global(0.05f, 0.5f, 0),
                                 csk::Radius::deposited()};

} // namespace

// xpu: a download is the CPU map a CPU build of the GPU map's deposits makes for its gathers, under
// every accel and policy: each deposit once with its record and the device's radius, the CPU
// build's, in a kd order with reach, the CPU build's box and the GPU map's generation, so an upload
// of it back and a second download make no CUDA call. A map uploaded with times comes back as the
// CPU map's bytes. A failure (the CPU device's budget) leaves the CPU map empty; an empty GPU map
// downloads as one.
TEST(GpuPhotonMap, DownloadsAsTheCpuBuildsIt) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1500;
    std::vector<Stored> const w = deposits(n);
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    for (uint32_t i = 0; i < n; ++i) {
        nodes[i].pos = w[i].d.pos;
        nodes[i].radius = w[i].d.radius;
        nodes[i].host_bits = w[i].d.host_bits;
        records[i] = w[i].record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    csk::PhotonArrays<RgbPhoton> const a{dn.get(), dr.get(), nullptr, n};
    for (csk::Radius const& r : kPolicies) {
        csk::PhotonMap const want = cpu_map(dev, w, r);
        PhotonMapView<RgbPhoton> const wv = want.view<RgbPhoton>();
        std::vector<float> const want_radii = radii(w, wv.nodes, wv.records);
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "policy " << r.desc.policy << " accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.build(a, r));
            csk::PhotonMap c(dev);
            ASSERT_TRUE(g.download(c));
            EXPECT_EQ(c.generation(), g.generation());
            PhotonMapView<RgbPhoton> const v = c.view<RgbPhoton>();
            ASSERT_EQ(v.n, n);
            EXPECT_EQ(v.times, nullptr);
            EXPECT_EQ(radii(w, v.nodes, v.records), want_radii);
            KdOrder tree{v.nodes, true};
            tree.reach(0, n);
            EXPECT_EQ(tree.bad, 0u);
            for (int k = 0; k < 3; ++k) {
                EXPECT_EQ(v.lo[k], wv.lo[k]);
                EXPECT_EQ(v.hi[k], wv.hi[k]);
            }
            std::vector<std::pair<uint32_t, float>> const found = gathered(c);
            EXPECT_FALSE(found.empty());
            EXPECT_EQ(found, gathered(want));
            if (accel == CSK_GPU_ACCEL_NONE) {
                PhotonMapView<RgbPhoton> const gv = g.view<RgbPhoton>();
                std::vector<unsigned char> b = device_bytes(gv.nodes, n);
                std::vector<unsigned char> const rb = device_bytes(gv.records, n);
                b.insert(b.end(), rb.begin(), rb.end());
                EXPECT_EQ(map_bytes(c), b);
            }
            ASSERT_TRUE(host_error()); // neither call makes one
            EXPECT_TRUE(g.upload(c));
            EXPECT_TRUE(g.download(c));
            EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
        }
    }

    csk::PhotonMap const m = cpu_map(dev, 1000, csk::Radius::knn(8, 0.1f), true);
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "uploaded, accel " << accel);
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        csk::PhotonMap c(dev);
        ASSERT_TRUE(g.download(c));
        EXPECT_EQ(map_bytes(c), map_bytes(m));
        EXPECT_EQ(c.generation(), m.generation());

        csk::Device small(csk::DeviceDesc::defaults());
        csk::PhotonMap d = cpu_map(small, 10, csk::Radius::deposited());
        uint32_t const before = d.generation();
        ASSERT_TRUE(small.set_memory_budget(1));
        EXPECT_FALSE(g.download(d));
        EXPECT_EQ(gd.error(), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_EQ(d.size(), 0u);
        EXPECT_NE(d.generation(), before);
        EXPECT_NE(d.generation(), g.generation());
        ASSERT_TRUE(small.set_memory_budget(0));
        g.clear();
        ASSERT_TRUE(g.download(c));
        EXPECT_EQ(c.size(), 0u);
        EXPECT_EQ(c.generation(), 0u);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// xpu: a copy from another GPU map, of another device, holds what the other map would download,
// under every accel on either side and every policy, at its generation, with the download's
// box; between accels it makes no kd order the build made none of (its box empty); a second
// copy makes no CUDA call.
// A PerQuery map copies to and from an accel's, which holds no structure, as it downloads; a
// failure on the other device (its budget) leaves both maps as they were.
TEST(GpuPhotonMap, CopiesAnotherGpusMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const here = gpu_device(optix.context);
    csk::Device there = gpu_device(optix.context);
    uint32_t const n = 1200;
    std::vector<Stored> const w = deposits(n);
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    for (uint32_t i = 0; i < n; ++i) {
        nodes[i].pos = w[i].d.pos;
        nodes[i].radius = w[i].d.radius;
        nodes[i].host_bits = w[i].d.host_bits;
        records[i] = w[i].record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    csk::PhotonArrays<RgbPhoton> const a{dn.get(), dr.get(), nullptr, n};
    for (csk::Radius const& r : kPolicies)
        for (CSKGpuAccel from_accel : kAccels) {
            csk::PhotonMap from(there, with(from_accel));
            ASSERT_TRUE(from.build(a, r));
            csk::PhotonMap want(dev);
            ASSERT_TRUE(from.download(want));
            CSKPhotonMapData wd{};
            ASSERT_TRUE(cskPhotonMapGetData(want.get(), &wd));
            for (CSKGpuAccel accel : kAccels) {
                SCOPED_TRACE(testing::Message() << "policy " << r.desc.policy << " from "
                                                << from_accel << " to " << accel);
                csk::PhotonMap g(here, with(accel));
                ASSERT_TRUE(g.copy_from(from));
                EXPECT_EQ(g.generation(), from.generation());
                EXPECT_EQ(g.size(), n);
                EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
                bool const unordered = r.desc.policy != CSK_RADIUS_KNN &&
                                       from_accel != CSK_GPU_ACCEL_NONE &&
                                       accel != CSK_GPU_ACCEL_NONE;
                CSKPhotonMapData d{};
                ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
                EXPECT_EQ(d.lo[0] > d.hi[0], unordered);
                if (!unordered) {
                    EXPECT_TRUE(std::equal(wd.lo, wd.lo + 3, d.lo));
                    EXPECT_TRUE(std::equal(wd.hi, wd.hi + 3, d.hi));
                }
                csk::PhotonMap c(dev);
                ASSERT_TRUE(g.download(c));
                EXPECT_EQ(map_bytes(c), map_bytes(want));
                CSKPhotonMapData cd{};
                ASSERT_TRUE(cskPhotonMapGetData(c.get(), &cd));
                EXPECT_TRUE(std::equal(wd.lo, wd.lo + 3, cd.lo));
                EXPECT_TRUE(std::equal(wd.hi, wd.hi + 3, cd.hi));
                ASSERT_TRUE(host_error());
                EXPECT_TRUE(g.copy_from(from));
                EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
            }
        }

    csk::PhotonMap per_query(there, with(CSK_GPU_ACCEL_NONE)), knn(there, with(CSK_GPU_ACCEL_GAS)),
        global(there, with(CSK_GPU_ACCEL_GAS)), g(here, with(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(per_query.build(a, csk::Radius::per_query()));
    ASSERT_TRUE(knn.build(a, csk::Radius::knn(8, 0.1f)));
    ASSERT_TRUE(global.build(a, kPolicies[1]));
    ASSERT_TRUE(g.copy_from(per_query));
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(g.handle(), 0u);
    csk::PhotonMap back(there, with(CSK_GPU_ACCEL_NONE)), want(dev), got(dev);
    ASSERT_TRUE(back.copy_from(g));
    ASSERT_TRUE(per_query.download(want));
    ASSERT_TRUE(back.download(got));
    EXPECT_EQ(map_bytes(got), map_bytes(want));
    ASSERT_TRUE(g.copy_from(knn));
    ASSERT_TRUE(there.set_memory_budget(static_cast<int64_t>(there.stat("memory.bytes")) + 1));
    EXPECT_FALSE(g.copy_from(global)); // its layout's
    EXPECT_EQ(here.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(g.generation(), knn.generation());
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(global.size(), n);
    ASSERT_TRUE(there.set_memory_budget(0));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// xpu across two GPUs: a map built on each is copied to the other, its photons on the other's
// device, and both download alike.
TEST(GpuPhotonMap, TwoGpusCopyEachOthersMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    Optix const optix[2] = {Optix(0), Optix(1)};
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::PhotonMap const m = cpu_map(dev, 1000, csk::Radius::knn(8, 0.1f), true);
    csk::Device g[2];
    csk::PhotonMap built[2], copied[2];
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        g[i] = gpu_device(optix[i].context, nullptr, i);
        built[i] = csk::PhotonMap(g[i], with(i ? CSK_GPU_ACCEL_NONE : CSK_GPU_ACCEL_GAS));
        copied[i] = csk::PhotonMap(g[i], with(i ? CSK_GPU_ACCEL_GAS : CSK_GPU_ACCEL_NONE));
        ASSERT_TRUE(built[i].upload(m));
    }
    for (int i = 0; i < 2; ++i) {
        ASSERT_TRUE(copied[i].copy_from(built[1 - i]));
        EXPECT_EQ(copied[i].generation(), m.generation());
        cudaPointerAttributes at{};
        void const* p = i ? static_cast<void const*>(copied[i].photons<RgbPhoton>().photons)
                          : static_cast<void const*>(copied[i].view<RgbPhoton>().nodes);
        ASSERT_EQ(cudaPointerGetAttributes(&at, p), cudaSuccess);
        EXPECT_EQ(at.device, i);
        csk::PhotonMap c(dev);
        ASSERT_TRUE(copied[i].download(c));
        EXPECT_EQ(map_bytes(c), map_bytes(m));
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A build on the device over a host's own arrays copies them, which stay as they were, and sets
// each deposit's radius by the policy, Global's csk::radius::global bit for bit (whatever was
// deposited) or Deposited's own, +inf kept, with the reserved fields zeroed; under an accel the map
// keeps the arrays' order and records, with no kd order, under NONE it is the kd walk's
// (GpuKdOrder.IsTheCpuBuildsOnTheDevice); it has a generation of its own, and an upload copies
// again. A NaN or negative Deposited radius or a position that is not finite fails it
// (CSK_ERROR_INVALID_ARGUMENT), as does a time that is not finite; timed deposits but for Knn, Knn
// of more than 64 neighbours and, under an accel, PerQuery are refused (CSK_ERROR_UNSUPPORTED), as
// are null arrays and a bad radius (CSK_ERROR_INVALID_ARGUMENT) and, for a kd order, more than
// INT_MAX deposits (CSK_ERROR_CAPACITY); each leaves the map empty. No deposits build an empty map
// of a new generation.
TEST(GpuPhotonMap, BuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    float const inf = std::numeric_limits<float>::infinity(),
                nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    for (Stored const& d : deposits(n)) {
        uint32_t const i = d.record.guide;
        nodes[i].pos = d.d.pos;
        nodes[i].radius = i < 3 ? inf : d.d.radius;
        nodes[i].csk_reach = 7.0f; // the host's, never read
        nodes[i].csk_axis = 3;
        nodes[i].host_bits = static_cast<uint16_t>(i);
        records[i] = d.record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    using Arrays = csk::PhotonArrays<RgbPhoton>;
    Arrays const a{dn.get(), dr.get(), nullptr, n};
    csk::PhotonMap const cpu = cpu_map(dev, 10, csk::Radius::deposited());
    float const global = csk::radius::global(0.05f, 2.0f / 3.0f, 5, 2);
    uint32_t last = 0;
    for (bool const deposited : {false, true}) {
        csk::Radius const r =
            deposited ? csk::Radius::deposited() : csk::Radius::global(0.05f, 2.0f / 3.0f, 5);
        std::vector<PhotonNode> want = nodes;
        for (PhotonNode& w : want) {
            if (!deposited)
                w.radius = global;
            w.csk_reach = 0.0f;
            w.csk_axis = 0;
        }
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "deposited " << deposited << " accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.upload(cpu));
            ASSERT_TRUE(g.build(a, r));
            EXPECT_EQ(g.size(), n);
            EXPECT_GT(g.generation(), std::max(last, cpu.generation()));
            last = g.generation();
            EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
            CSKPhotonMapData d{};
            ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
            optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
            if (accel == CSK_GPU_ACCEL_NONE) {
                EXPECT_EQ(p.n, 0u);
                EXPECT_EQ(g.view<RgbPhoton>().n, n);
            } else {
                ASSERT_EQ(p.n, n);
                EXPECT_EQ(g.view<RgbPhoton>().n, 0u);
                EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(want.data(), records.data(), n));
            }
            EXPECT_EQ(d.times, nullptr);
            EXPECT_EQ(device_bytes(dn.get(), n), host_bytes(nodes.data(), n));
            ASSERT_TRUE(g.upload(cpu));
            EXPECT_EQ(g.size(), 10u);
        }
    }

    csk::PhotonMap g(gd);
    auto const refused = [&](Arrays const& b, csk::Radius const& r, CSKError e,
                             char const* why = "") {
        ASSERT_TRUE(g.build(a, csk::Radius::deposited()));
        EXPECT_FALSE(g.build(b, r));
        std::string message;
        EXPECT_EQ(gd.error(&message), e);
        EXPECT_NE(message.find(why), std::string::npos) << message;
        EXPECT_EQ(g.size(), 0u);
        EXPECT_EQ(g.generation(), 0u);
        EXPECT_EQ(g.handle(), 0u);
    };
    refused(a, csk::Radius::knn(65, 0.1f), CSK_ERROR_UNSUPPORTED);
    ASSERT_TRUE(g.build(a, csk::Radius::per_query()));
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(g.handle(), 0u);
    std::vector<PhotonTime> t(n);
    DeviceArray<PhotonTime> const times(t);
    refused({dn.get(), dr.get(), times.get(), n}, csk::Radius::deposited(), CSK_ERROR_UNSUPPORTED,
            "Knn policy only");
    for (int k = 0; k < 4; ++k) {
        std::vector<PhotonTime> b = t;
        (k % 2 ? b[n / 3].t : b[n / 3].h) = k < 2 ? nan : inf;
        DeviceArray<PhotonTime> const db(b);
        refused({dn.get(), dr.get(), db.get(), n}, csk::Radius::knn(8, 0.1f),
                CSK_ERROR_INVALID_ARGUMENT, "time");
    }
    refused(a, csk::Radius::global(0.0f, 2.0f / 3.0f, 0), CSK_ERROR_INVALID_ARGUMENT);
    refused({nullptr, dr.get(), nullptr, n}, csk::Radius::deposited(), CSK_ERROR_INVALID_ARGUMENT);
    // more than the kd order's sort counts, refused before the arrays are read
    Arrays const huge{dn.get(), dr.get(), nullptr, 0x80000000u};
    refused(huge, csk::Radius::knn(8, 0.1f), CSK_ERROR_CAPACITY, "INT_MAX");
    csk::PhotonMap none(gd, with(CSK_GPU_ACCEL_NONE));
    EXPECT_FALSE(none.build(huge, csk::Radius::deposited()));
    std::string message;
    EXPECT_EQ(gd.error(&message), CSK_ERROR_CAPACITY);
    EXPECT_NE(message.find("INT_MAX"), std::string::npos) << message;
    for (float const bad : {nan, -1.0f, -0.0f}) {
        std::vector<PhotonNode> b = nodes;
        b[n / 2].radius = bad;
        DeviceArray<PhotonNode> const db(b);
        bool const zero = bad == 0.0f; // -0 >= 0: a radius that finds nothing
        if (zero) {
            EXPECT_TRUE(g.build(Arrays{db.get(), dr.get(), nullptr, n}, csk::Radius::deposited()));
        } else {
            refused({db.get(), dr.get(), nullptr, n}, csk::Radius::deposited(),
                    CSK_ERROR_INVALID_ARGUMENT);
        }
        EXPECT_TRUE(
            g.build(Arrays{db.get(), dr.get(), nullptr, n}, csk::Radius::global(0.05f, 0.5f, 0)));
    }
    for (float const bad : {nan, inf, -inf}) {
        std::vector<PhotonNode> b = nodes;
        b[n - 1].pos.y = bad;
        DeviceArray<PhotonNode> const db(b);
        refused({db.get(), dr.get(), nullptr, n}, csk::Radius::global(0.05f, 0.5f, 0),
                CSK_ERROR_INVALID_ARGUMENT);
    }
    csk::Radius const deposited = csk::Radius::deposited();
    ASSERT_TRUE(g.build(a, deposited));
    EXPECT_FALSE(cskPhotonMapBuildArrays(g.get(), nullptr, &deposited.desc));
    EXPECT_EQ(gd.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(g.size(), 0u);
    ASSERT_TRUE(g.build(Arrays{}, deposited));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_GT(g.generation(), last);
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Deposits in the unit cube, on a lattice of 4^3 points (ties within a range), or at one point.
enum class Spread { Apart, Lattice, Point };

// A build on the device, under `accel`, of n deposits so spread, which leaves them in kd
// order: every deposit once with its record, in photon_map.cpp's tree, with the box and,
// deposit by deposit, the radii of the CPU's build of the same deposits, Knn's bit for bit; the
// arrays stay as they were. Under NONE the device then holds the map's two arrays alone, and
// meanwhile no more than causticskit.h says.
void expect_kd_order(csk::Device const& dev, csk::Device const& gd, Refuser& h, CSKGpuAccel accel,
                     uint32_t n, Spread spread, csk::Radius const& r) {
    SCOPED_TRACE(testing::Message()
                 << "n " << n << " spread " << static_cast<int>(spread) << " policy "
                 << r.desc.policy << " knn " << r.desc.knn << " accel " << accel);
    std::vector<Stored> w = deposits(n);
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    for (uint32_t i = 0; i < n; ++i) {
        Vec3f& x = w[i].d.pos;
        if (spread == Spread::Point)
            x = {0.25f, 0.5f, 0.75f};
        if (spread == Spread::Lattice)
            for (int a = 0; a < 3; ++a)
                x[a] = std::floor(x[a] * 4.0f) / 4.0f;
        w[i].d.host_bits = static_cast<uint16_t>(i);
        nodes[i].pos = w[i].d.pos;
        nodes[i].radius = w[i].d.radius;
        nodes[i].csk_reach = 7.0f; // the host's, never read
        nodes[i].csk_axis = 3;
        nodes[i].host_bits = w[i].d.host_bits;
        records[i] = w[i].record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    csk::PhotonMap g(gd, with(accel));
    int64_t const before = h.held, map = n * (sizeof(PhotonNode) + sizeof(RgbPhoton));
    h.peak = before;
    ASSERT_TRUE(g.build(csk::PhotonArrays<RgbPhoton>{dn.get(), dr.get(), nullptr, n}, r));
    CSKPhotonMapData d{};
    ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
    ASSERT_EQ(d.count, n);
    std::vector<PhotonNode> got(n);
    std::vector<RgbPhoton> recs(n);
    if (accel == CSK_GPU_ACCEL_NONE) {
        EXPECT_EQ(g.view<RgbPhoton>().n, n);
        EXPECT_EQ(h.held - before, map);
        // the map, the nodes' copy, the order's 31 B a deposit, CUB's scratch
        EXPECT_LE(h.peak - before, map + int64_t{n} * (int64_t{sizeof(PhotonNode)} + 31) + kCub);
        got = download(reinterpret_cast<PhotonNode const*>(d.nodes), n);
        recs = download(static_cast<RgbPhoton const*>(d.records), n);
    } else {
        optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
        ASSERT_EQ(p.n, n);
        EXPECT_EQ(g.handle() != 0, n != 0);
        std::vector<optix::Photon<RgbPhoton>> const ph = download(p.photons, n);
        for (uint32_t i = 0; i < n; ++i) {
            got[i] = ph[i].node;
            recs[i] = ph[i].record;
        }
    }
    csk::PhotonMap const cpu = cpu_map(dev, w, r);
    PhotonMapView<RgbPhoton> const v = cpu.view<RgbPhoton>();
    ASSERT_EQ(v.n, n);
    std::vector<float> const mine = radii(w, got.data(), recs.data());
    EXPECT_EQ(host_bytes(mine.data(), n), host_bytes(radii(w, v.nodes, v.records).data(), n));
    KdOrder kd{got.data(), accel == CSK_GPU_ACCEL_NONE};
    kd.reach(0, n);
    EXPECT_EQ(kd.bad, 0u);
    for (int k = 0; k < 3; ++k) {
        EXPECT_EQ(d.lo[k], v.lo[k]);
        EXPECT_EQ(d.hi[k], v.hi[k]);
    }
    EXPECT_EQ(device_bytes(dn.get(), n), host_bytes(nodes.data(), n));
    if (accel == CSK_GPU_ACCEL_NONE && n) { // over a store, which the device holds already
        csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n));
        DeviceArray<Stored> const st(w);
        queue_stores(dep.slots(), st.get(), n, nullptr);
        ASSERT_TRUE(dep.compact(n));
        int64_t const held = h.held;
        h.peak = held;
        ASSERT_TRUE(g.build(dep, r));
        EXPECT_EQ(g.view<RgbPhoton>().n, n);
        EXPECT_EQ(h.held, held);
        EXPECT_LE(h.peak - held, int64_t{n} * (int64_t{sizeof(PhotonNode)} + 31) + kCub);
    }
}

// A build on the device under NONE is the kd walk's map (expect_kd_order), whatever the
// policy, PerQuery's too: 0 to 200,000 deposits, trees whose leaves lie at one depth or two,
// apart, on a lattice and at one point, on every CUDA device
// and a stream of its own. No OptiX, so that compute-sanitizer runs it (docs/testing.md).
TEST(GpuKdOrder, IsTheCpuBuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    uint32_t constexpr L = csk::detail::kLeaf;
    csk::Device const dev(csk::DeviceDesc::defaults());
    for (int device = 0; device < cuda_devices(); ++device) {
        Stream const stream(device);
        Refuser h;
        {
            csk::Device const gd = on(stream, nullptr, &h);
            ASSERT_TRUE(gd);
            for (uint32_t const n :
                 {0u, 1u, L, L + 1, 2 * L + 1, 2 * L + 2, 4 * L + 5, 3000u, 150000u, 200000u})
                for (Spread const s : {Spread::Apart, Spread::Lattice, Spread::Point})
                    for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 5),
                                                 csk::Radius::deposited(), csk::Radius::per_query(),
                                                 csk::Radius::knn(8), csk::Radius::knn(64, 0.02f)})
                        if (s == Spread::Apart || n == 9 || n == 3000)
                            expect_kd_order(dev, gd, h, CSK_GPU_ACCEL_NONE, n, s, r);
        }
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Knn's radii on the device under an accel: the photons are in kd order (expect_kd_order),
// and the structure is built over their boxes.
TEST(GpuPhotonMap, BuildsKnnRadiiOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    {
        csk::Device const gd = gpu_device(optix.context, &h);
        ASSERT_TRUE(gd);
        for (uint32_t const n :
             {0u, 1u, csk::detail::kLeaf + 1, 2 * csk::detail::kLeaf + 2, 3000u, 200000u})
            for (CSKGpuAccel const accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS})
                for (csk::Radius const& r : {csk::Radius::knn(8), csk::Radius::knn(64, 0.02f)})
                    expect_kd_order(dev, gd, h, accel, n, Spread::Apart, r);
        expect_kd_order(dev, gd, h, CSK_GPU_ACCEL_IAS, 3000, Spread::Point, csk::Radius::knn());
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Which deposits of a timed wave are timed: all, two in three, the first few, or none.
enum class Timed { All, Most, Few, None };

// Each deposit's radius and time in a map, by the deposit its record's guide names (radii's).
std::vector<unsigned char> widths(std::vector<Stored> const& w, PhotonNode const* nodes,
                                  RgbPhoton const* records, PhotonTime const* times) {
    (void)radii(w, nodes, records);
    std::vector<PhotonTime> t(w.size());
    std::vector<float> r(w.size());
    for (std::size_t j = 0; j < w.size(); ++j) {
        t[records[j].guide] = times[j];
        r[records[j].guide] = nodes[j].radius;
    }
    std::vector<unsigned char> b = host_bytes(t.data(), t.size());
    std::vector<unsigned char> const rb = host_bytes(r.data(), r.size());
    b.insert(b.end(), rb.begin(), rb.end());
    return b;
}

// Knn's time widths on the device, under each accel and over a store: each deposit's radius
// and time are the CPU build's bit for bit (no tie among its neighbours changes them), from 1
// to 200,000 deposits, as many timed as cube roots take M past 2 Np, too few for a width, or
// none; the times are the map's own, beside its nodes. Under NONE the device holds no more
// than causticskit.h says meanwhile.
TEST(GpuPhotonMap, BuildsTimeWidthsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    {
        csk::Device const gd = gpu_device(optix.context, &h);
        ASSERT_TRUE(gd);
        for (uint32_t const n : {1u, 17u, 3000u, 200000u})
            for (Timed const timed : {Timed::Most, Timed::Few, Timed::None})
                for (csk::Radius const& r : {csk::Radius::knn(8), csk::Radius::knn(16, 0.05f)})
                    for (CSKGpuAccel const accel : kAccels) {
                        SCOPED_TRACE(testing::Message()
                                     << "n " << n << " timed " << static_cast<int>(timed) << " knn "
                                     << r.desc.knn << " accel " << accel);
                        std::vector<Stored> w = deposits(n);
                        std::mt19937 rng(n + 1);
                        std::uniform_real_distribution<float> u(0.0f, 1.0f);
                        uint32_t n_timed = 0;
                        for (uint32_t i = 0; i < n; ++i) {
                            bool const t =
                                timed == Timed::Most ? i % 3 != 0 : timed == Timed::Few && i < 5;
                            w[i].t = {u(rng), t ? 0.0f : 1.0f};
                            n_timed += t;
                        }
                        std::vector<PhotonNode> nodes(n);
                        std::vector<RgbPhoton> records(n);
                        std::vector<PhotonTime> times(n);
                        for (uint32_t i = 0; i < n; ++i) {
                            nodes[i].pos = w[i].d.pos;
                            nodes[i].radius = w[i].d.radius;
                            nodes[i].host_bits = w[i].d.host_bits;
                            records[i] = w[i].record;
                            times[i] = w[i].t;
                        }
                        DeviceArray<PhotonNode> const dn(nodes);
                        DeviceArray<RgbPhoton> const dr(records);
                        DeviceArray<PhotonTime> const dt(times);
                        csk::PhotonMap g(gd, with(accel));
                        int64_t const before = h.held;
                        h.peak = before;
                        ASSERT_TRUE(g.build(
                            csk::PhotonArrays<RgbPhoton>{dn.get(), dr.get(), dt.get(), n}, r));
                        CSKPhotonMapData d{};
                        ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
                        ASSERT_NE(d.times, nullptr);
                        std::vector<PhotonNode> got(n);
                        std::vector<RgbPhoton> recs(n);
                        if (accel == CSK_GPU_ACCEL_NONE) {
                            got = download(reinterpret_cast<PhotonNode const*>(d.nodes), n);
                            recs = download(static_cast<RgbPhoton const*>(d.records), n);
                            // the map; then the copies and scratch of the order or the widths
                            int64_t const map = n * (sizeof(PhotonNode) + sizeof(RgbPhoton) +
                                                     sizeof(PhotonTime)),
                                          N = std::max<int64_t>(2 * r.desc.knn,
                                                                static_cast<int64_t>(
                                                                    std::cbrt(double(n_timed)))) +
                                              1,
                                          heaps = (n + 255) / 256 * 256 * (N + r.desc.knn + 1) * 8;
                            EXPECT_EQ(h.held - before, map);
                            EXPECT_LE(h.peak - before,
                                      map + std::max(n * int64_t{24 + 31} + kCub,
                                                     n_timed ? n * int64_t{8 + 1} + heaps : 0));
                        } else {
                            uint32_t j = 0;
                            for (auto const& ph : download(g.photons<RgbPhoton>().photons, n)) {
                                got[j] = ph.node;
                                recs[j++] = ph.record;
                            }
                        }
                        csk::PhotonMap const cpu = cpu_map(dev, w, r, true);
                        PhotonMapView<RgbPhoton> const v = cpu.view<RgbPhoton>();
                        ASSERT_EQ(v.n, n);
                        EXPECT_EQ(
                            widths(
                                w, got.data(), recs.data(),
                                download(reinterpret_cast<PhotonTime const*>(d.times), n).data()),
                            widths(w, v.nodes, v.records, v.times));
                        if (accel == CSK_GPU_ACCEL_NONE && n == 3000) { // over a store
                            csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n, true));
                            DeviceArray<Stored> const st(w);
                            queue_stores(dep.slots(), st.get(), n, nullptr);
                            ASSERT_TRUE(dep.compact(n));
                            ASSERT_TRUE(g.build(dep, r));
                            ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
                            EXPECT_EQ(
                                widths(w,
                                       download(reinterpret_cast<PhotonNode const*>(d.nodes), n)
                                           .data(),
                                       download(static_cast<RgbPhoton const*>(d.records), n).data(),
                                       download(reinterpret_cast<PhotonTime const*>(d.times), n)
                                           .data()),
                                widths(w, v.nodes, v.records, v.times));
                        }
                    }
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A build over a store of deposits on the map's device copies them and empties the store,
// which keeps its arrays for the next Compact: the map holds the deposits in the store's order
// or, under NONE and for Knn's radii, in kd order. Refused arguments leave the store as it was:
// Knn of more than 64 neighbours, a timed store but for Knn, another device's deposits; so does a
// failed build, of a NaN Deposited radius. A failed store fails the build with its error
// (CSK_ERROR_CAPACITY), which empties it.
TEST(GpuPhotonMap, BuildEmptiesTheStore) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<Stored> w = deposits(n);
    DeviceArray<Stored> const stored(w);
    auto const compact = [&](csk::PhotonDeposits<RgbPhoton>& dep, Stored const* from = nullptr) {
        queue_stores(dep.slots(), from ? from : stored.get(), n, nullptr);
        return dep.compact(n);
    };
    csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n)), timed(gd, gpu_desc(n, true)),
        small(gd, gpu_desc(n, false, n - 1)), others(other, gpu_desc(n));
    ASSERT_TRUE(compact(dep));
    ASSERT_TRUE(compact(timed));
    ASSERT_TRUE(compact(others));
    EXPECT_FALSE(compact(small));
    EXPECT_EQ(gd.error(), CSK_ERROR_CAPACITY);
    csk::PhotonMap g(gd);
    csk::Radius const r = csk::Radius::deposited();
    auto const refused = [&](csk::PhotonDeposits<RgbPhoton>& d, csk::Radius const& rr, CSKError e) {
        EXPECT_FALSE(g.build(d, rr));
        EXPECT_EQ(gd.error(), e);
        EXPECT_EQ(g.size(), 0u);
    };
    refused(dep, csk::Radius::knn(65, 0.1f), CSK_ERROR_UNSUPPORTED);
    refused(timed, r, CSK_ERROR_UNSUPPORTED);
    refused(others, r, CSK_ERROR_INVALID_ARGUMENT);
    refused(small, r, CSK_ERROR_CAPACITY);
    EXPECT_FALSE(cskPhotonMapBuild(g.get(), nullptr, &r.desc));
    EXPECT_EQ(gd.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(timed.arrays().count, n);
    EXPECT_EQ(others.arrays().count, n);
    EXPECT_FALSE(small.failed());
    EXPECT_EQ(small.count(), 0);
    csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
    ASSERT_EQ(a.count, n);

    std::vector<PhotonNode> const nodes = download(a.nodes, n);
    std::vector<RgbPhoton> const records = download(a.records, n);
    ASSERT_TRUE(g.build(dep, r));
    optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
    EXPECT_EQ(p.n, n);
    EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(nodes.data(), records.data(), n));
    EXPECT_NE(g.handle(), 0u);
    EXPECT_EQ(dep.arrays().count, 0u);
    ASSERT_TRUE(compact(dep));
    csk::PhotonArrays<RgbPhoton> const again = dep.arrays();
    EXPECT_EQ(again.count, n);
    EXPECT_EQ(again.nodes, a.nodes);
    EXPECT_EQ(again.records, a.records);
    EXPECT_EQ(photon_bytes(download(again.nodes, n).data(), download(again.records, n).data(), n),
              device_bytes(p.photons, n));
    // With the host's CUDA error pending, either build does nothing, leaving it.
    uint32_t const built = g.generation();
    auto const pending = [&](bool ok) {
        EXPECT_FALSE(ok);
        EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
        EXPECT_EQ(g.size(), n);
        EXPECT_EQ(g.generation(), built);
        EXPECT_EQ(dep.arrays().count, n);
    };
    ASSERT_TRUE(host_error());
    pending(g.build(again, r));
    ASSERT_TRUE(host_error());
    pending(g.build(dep, r));
    // In kd order: a NONE map's arrays, and with Knn's radii the photons.
    auto const in_kd_order = [&](std::vector<PhotonNode> const& got,
                                 std::vector<RgbPhoton> const& recs, bool reached) {
        (void)radii(w, got.data(), recs.data());
        KdOrder kd{got.data(), reached};
        kd.reach(0, n);
        EXPECT_EQ(kd.bad, 0u);
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(dep.arrays().nodes, a.nodes);
    };
    csk::PhotonMap none(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(none.build(dep, r));
    CSKPhotonMapData d{};
    ASSERT_TRUE(cskPhotonMapGetData(none.get(), &d));
    ASSERT_EQ(d.count, n);
    in_kd_order(download(reinterpret_cast<PhotonNode const*>(d.nodes), n),
                download(static_cast<RgbPhoton const*>(d.records), n), true);
    ASSERT_TRUE(compact(dep));
    ASSERT_TRUE(g.build(dep, csk::Radius::knn(8, 0.1f)));
    std::vector<PhotonNode> kn(n);
    std::vector<RgbPhoton> kr(n);
    uint32_t at = 0;
    for (optix::Photon<RgbPhoton> const& ph : download(g.photons<RgbPhoton>().photons, n)) {
        kn[at] = ph.node;
        kr[at++] = ph.record;
    }
    in_kd_order(kn, kr, false);

    w[n / 2].d.radius = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<Stored> const bad(w);
    ASSERT_TRUE(dep.clear());
    ASSERT_TRUE(compact(dep, bad.get()));
    std::vector<unsigned char> const kept = device_bytes(a.nodes, n);
    refused(dep, r, CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(dep.arrays().count, n);
    EXPECT_EQ(device_bytes(a.nodes, n), kept);
    ASSERT_TRUE(g.build(dep, csk::Radius::global(0.05f, 0.5f, 0)));
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// CSKPhotonMapData's rule for records of any size or none, built over a store's arrays (the
// records copied to an odd address) or over the store: under an accel each photon is its
// record's bytes, then at the next multiple of 4 B its node, in their order or, for Knn's radii,
// in kd order; under NONE the nodes and the packed records are two arrays in kd order.
TEST(GpuPhotonMap, HoldsRecordsOfAnySizeOrNone) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<PhotonNode> nodes(n);
    for (Stored const& d : deposits(n)) {
        uint32_t const i = d.record.guide;
        nodes[i].pos = d.d.pos;
        nodes[i].radius = d.d.radius;
        nodes[i].host_bits = static_cast<uint16_t>(i);
    }
    std::vector<uint8_t> const stored(n, 1);
    for (CSKGpuAccel const accel : {CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE})
        for (auto const& c :
             {std::pair{6u, false}, {0u, false}, {8u, false}, {6u, true}, {0u, true}}) {
            bool const none = accel == CSK_GPU_ACCEL_NONE;
            uint32_t const rb = c.first;
            bool const kd = c.second || none;
            csk::Radius const r = c.second ? csk::Radius::knn(8) : csk::Radius::deposited();
            SCOPED_TRACE(testing::Message()
                         << "accel " << accel << " record_bytes " << rb << " knn " << c.second);
            csk::PhotonMap g(gd, with(accel));
            CSKDepositsDesc dd;
            cskDepositsDescInit(&dd);
            dd.slots = n;
            dd.record_bytes = rb;
            csk::Handle<CSKPhotonDeposits, cskRetainPhotonDeposits, cskReleasePhotonDeposits> const
                dep(cskNewPhotonDeposits(gd.get(), &dd));
            CSKGpuPhotonSlots v{};
            ASSERT_TRUE(cskPhotonDepositsGetSlots(dep.get(), &v));
            std::vector<unsigned char> records(std::size_t{n} * rb);
            for (std::size_t b = 0; b < records.size(); ++b)
                records[b] = static_cast<unsigned char>(b * 7 + 1);
            ASSERT_EQ(
                cudaMemcpy(v.nodes, nodes.data(), n * sizeof(PhotonNode), cudaMemcpyHostToDevice),
                cudaSuccess);
            if (rb) {
                ASSERT_EQ(
                    cudaMemcpy(v.records, records.data(), records.size(), cudaMemcpyHostToDevice),
                    cudaSuccess);
            }
            ASSERT_EQ(cudaMemcpy(v.stored, stored.data(), n, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_TRUE(cskPhotonDepositsCompact(dep.get(), n));
            CSKGpuPhotonArrays a{};
            ASSERT_TRUE(cskPhotonDepositsGetArrays(dep.get(), &a));
            ASSERT_EQ(a.count, n);
            DeviceArray<unsigned char> const odd(records.size() + 1);
            ASSERT_EQ(
                cudaMemcpy(odd.get() + 1, records.data(), records.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
            a.records = rb ? odd.get() + 1 : nullptr;
            std::vector<unsigned char> const node_bytes = host_bytes(nodes.data(), n);
            std::size_t const at = none ? 0 : (rb + 3) / 4 * 4,
                              rp = none ? rb : at + sizeof(PhotonNode),
                              np = none ? sizeof(PhotonNode) : rp;
            auto const holds_the_rule = [&] {
                CSKPhotonMapData d{};
                ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
                ASSERT_EQ(d.count, n);
                EXPECT_EQ(d.record_bytes, rb);
                auto const* const rows =
                    static_cast<unsigned char const*>(none ? d.records : d.photons);
                std::vector<unsigned char> const
                    got_records = device_bytes(rows, n * rp),
                    got_nodes =
                        none ? device_bytes(reinterpret_cast<unsigned char const*>(d.nodes), n * np)
                             : got_records;
                for (std::size_t j = 0; j < n; ++j) {
                    unsigned char const* const p = got_nodes.data() + j * np + at;
                    PhotonNode photon;
                    std::memcpy(&photon, p, sizeof(photon));
                    std::size_t const i = kd ? photon.host_bits : j; // the deposit it holds
                    ASSERT_LT(i, n);
                    unsigned char const* const rec = records.data() + i * rb;
                    unsigned char const* const node = node_bytes.data() + i * sizeof(PhotonNode);
                    ASSERT_TRUE(std::equal(rec, rec + rb, got_records.data() + j * rp)) << j;
                    // a kd order's node has the library's radius, reach and axis
                    ASSERT_TRUE(
                        std::equal(node, node + (kd ? sizeof(Vec3f) : sizeof(PhotonNode)), p))
                        << j;
                }
            };
            ASSERT_TRUE(cskPhotonMapBuildArrays(g.get(), &a, &r.desc));
            holds_the_rule();
            ASSERT_TRUE(cskPhotonMapBuild(g.get(), dep.get(), &r.desc));
            holds_the_rule();
        }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Each allocation of a build on the device refused in turn (without compaction, whose refused
// buffer only warns: ARefusalLeavesItEmpty) fails it with the map empty, the store as it was and
// every other byte returned, and a retry builds: with an accel the photons, then the flag, a kd
// order's scratch, nodes and, under NONE, records, the nodes' copy, and the structures; over arrays
// and over a store alike. Each with every later allocation refused too, for Global's radii and
// Knn's.
TEST(GpuPhotonMap, EachBuildRefusalCanBeRetried) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h);
    uint32_t const n = 1000;
    DeviceArray<Stored> const stored(deposits(n));
    csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n));
    auto const compact = [&] {
        queue_stores(dep.slots(), stored.get(), n, nullptr);
        return dep.compact(n);
    };
    ASSERT_TRUE(compact());
    double const held = gd.stat("memory.bytes");
    for (int i = 0; i < 12; ++i) {
        CSKGpuAccel const accel = kAccels[i % 3];
        bool const none = accel == CSK_GPU_ACCEL_NONE, knn = i >= 6;
        csk::Radius const r =
            knn ? csk::Radius::knn(8, 0.1f) : csk::Radius::global(0.05f, 2.0f / 3.0f, 0);
        int const order = none ? 3 : knn ? 2 : 0; // a kd order's allocations
        h.persistent = i / 3 % 2;
        SCOPED_TRACE(testing::Message()
                     << "accel " << accel << " persistent " << h.persistent << " knn " << knn);
        csk::PhotonMap g(gd, with(accel, false));
        auto const empty = [&] {
            EXPECT_EQ(g.size(), 0u);
            EXPECT_EQ(g.generation(), 0u);
            EXPECT_EQ(g.handle(), 0u);
        };
        // each structure's temp and output; an IAS's instance and its own
        int const sites = accel == CSK_GPU_ACCEL_NONE ? 0 : accel == CSK_GPU_ACCEL_GAS ? 2 : 5;
        csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
        for (bool const over_store : {false, true}) {
            EXPECT_EQ(each_refusal(
                          h, gd, [&] { return over_store ? g.build(dep, r) : g.build(a, r); },
                          [&] {
                              empty();
                              EXPECT_EQ(dep.arrays().count, n);
                              EXPECT_EQ(gd.stat("memory.bytes"), held);
                          }),
                      (none ? 2 : 3) + order + sites);
            g.clear();
        }
        EXPECT_EQ(dep.arrays().count, 0u);
        ASSERT_TRUE(compact());
        EXPECT_EQ(dep.arrays().count, n);
    }
    // A timed store's Knn build adds its times' copy, then the widths' heaps and flags and the
    // map's times.
    std::vector<Stored> tw = deposits(n);
    for (uint32_t i = 0; i < n; ++i)
        tw[i].t = {static_cast<float>(i) / n, 0.0f};
    DeviceArray<Stored> const timed_stored(tw);
    csk::PhotonDeposits<RgbPhoton> timed(gd, gpu_desc(n, true));
    for (CSKGpuAccel const accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "timed, accel " << accel);
        bool const none = accel == CSK_GPU_ACCEL_NONE;
        queue_stores(timed.slots(), timed_stored.get(), n, nullptr);
        ASSERT_TRUE(timed.compact(n));
        csk::PhotonMap g(gd, with(accel, false));
        int const sites = none ? 0 : accel == CSK_GPU_ACCEL_GAS ? 2 : 5;
        EXPECT_EQ(each_refusal(
                      h, gd, [&] { return g.build(timed, csk::Radius::knn(8, 0.1f)); },
                      [&] {
                          EXPECT_EQ(g.size(), 0u);
                          EXPECT_EQ(timed.arrays().count, n);
                      }),
                  (none ? 2 : 3) + (none ? 3 : 2) + 4 + sites);
        EXPECT_EQ(timed.arrays().count, 0u);
    }
    dep = {};
    timed = {};
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
}

namespace {

using PairList = std::vector<std::pair<uint32_t, uint32_t>>;
using Batches = std::vector<std::pair<uint64_t, uint64_t>>;

// The (query, deposit) pairs the CPU's csk::gather visits at qs, each deposit by its record's
// guide, sorted.
PairList gathered_pairs(csk::PhotonMap const& m, std::vector<Query> const& qs) {
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    PairList p;
    for (uint32_t i = 0; i < qs.size(); ++i)
        csk::gather(v, qs[i], Kernel::Uniform,
                    [&](uint32_t d, float) { p.emplace_back(i, v.records[d].guide); });
    std::sort(p.begin(), p.end());
    return p;
}

struct Found {
    bool ok;
    PairList pairs;
    Batches batches;
};

// A find's pairs, each second word as key names it, sorted, after checking that each batch's
// name its queries and the map's n items; and its batches. As a host's kernel would, use reads
// each batch's pairs in work queued on the device's stream (the default one), here a copy read
// after the find.
template <class Find, class Key>
Found collect(uint32_t nq, uint32_t n, csk::GpuPairs const& p, Find&& find, Key&& key) {
    DeviceArray<uint32_t> const all(2 * std::size_t{nq} * n); // a query visits an item once
    std::vector<std::size_t> ends;                            // each batch's, in all
    Found f{};
    f.ok = find([&](uint64_t first, uint64_t last) {
        f.batches.emplace_back(first, last);
        csk::PairsView const v = p.view();
        std::size_t const at = ends.empty() ? 0 : ends.back();
        if (at + v.count > std::size_t{nq} * n) {
            ADD_FAILURE() << "more pairs than queries times items";
            ends.push_back(at);
            return;
        }
        EXPECT_EQ(cudaMemcpyAsync(all.get() + 2 * at, v.pairs, 2 * sizeof(uint32_t) * v.count,
                                  cudaMemcpyDeviceToDevice, nullptr),
                  cudaSuccess);
        ends.push_back(at + v.count);
    });
    std::vector<uint32_t> const h = download(all.get(), 2 * (ends.empty() ? 0 : ends.back()));
    for (std::size_t b = 0, k = 0; b < ends.size(); ++b)
        for (; k < ends[b]; ++k) {
            uint32_t const i = h[2 * k], d = h[2 * k + 1];
            if (i < f.batches[b].first || i >= f.batches[b].second || d >= n) {
                ADD_FAILURE() << i << ' ' << d;
                continue;
            }
            f.pairs.emplace_back(i, key(d));
        }
    std::sort(f.pairs.begin(), f.pairs.end());
    return f;
}

// A photon find's, each deposit named by its record's guide, whose host bits records<R>() reads.
Found find(csk::PhotonMap& g, csk::GpuQueries const& q, csk::GpuPairs& p) {
    uint32_t const n = g.size();
    csk::Records<RgbPhoton> const r = g.records<RgbPhoton>();
    std::vector<unsigned char> const records =
        n ? download(r.base, std::size_t{n} * r.stride) : std::vector<unsigned char>{};
    std::vector<unsigned char> const nodes =
        n ? download(r.nodes, std::size_t{n - 1} * r.node_stride + sizeof(PhotonNode))
          : std::vector<unsigned char>{};
    csk::Records<RgbPhoton> const host{records.data(), nodes.data(), r.stride, r.node_stride};
    return collect(
        q.count, n, p, [&](auto&& use) { return g.find_pairs(q, p, use); },
        [&](uint32_t d) {
            EXPECT_EQ(host.host_bits(d), bits_of(host[d].guide)) << d;
            return host[d].guide;
        });
}

// A beam find's, each beam by its index.
Found find(csk::BeamMap& g, csk::GpuBeamQueries const& q, csk::GpuPairs& p) {
    return collect(
        q.count, g.size(), p, [&](auto&& use) { return g.find_pairs(q, p, use); },
        [](uint32_t b) { return b; });
}

// A query as a host may keep one, its fields strided.
struct QueryRecord {
    Vec3f x;
    float r, time;
    uint32_t host;
};

csk::GpuQueries strided(QueryRecord const* q, uint32_t n, bool timed) {
    csk::GpuQueries s;
    s.x = &q->x.x;
    s.r = &q->r;
    s.x_stride = s.r_stride = sizeof(QueryRecord);
    if (timed) {
        s.time = &q->time;
        s.time_stride = sizeof(QueryRecord);
    }
    s.count = n;
    return s;
}

// n queries in the unit cube, radii that clip some deposits' and times.
std::vector<QueryRecord> query_records(uint32_t n) {
    std::mt19937 rng(n + 1);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<QueryRecord> q(n);
    for (QueryRecord& r : q)
        r = {{u01(rng), u01(rng), u01(rng)}, 0.01f + 0.06f * u01(rng), u01(rng), 0};
    return q;
}

std::vector<Vec3f> positions(std::vector<QueryRecord> const& q) {
    std::vector<Vec3f> x;
    for (QueryRecord const& r : q)
        x.push_back(r.x);
    return x;
}

} // namespace

// A find's pairs are those the CPU's gather visits, each once, under every accel: a Deposited map
// at packed points; a Global map at strided points whose radii clip some deposits'; a timed Knn map
// at strided points with times; a PerQuery map, whose query balls an accel boxes. Five queries'
// radii are 0, -1, NaN, inf and 1e30, which clip nothing and find nothing in the PerQuery map, and
// a sixth is at x = NaN. A buffer of one pair grows and the batch is searched again, and a second
// find fills it as it is.
TEST(GpuPairs, AreTheCpuGathersVisits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 4000, nq = 500;
    std::vector<Stored> w = deposits(n);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (Stored& s : w)
        s.t = {u01(rng), 1.0f};
    std::vector<QueryRecord> qr = query_records(nq);
    float const odd[] = {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity(), 1e30f};
    for (uint32_t i = 0; i < std::size(odd); ++i)
        qr[i].r = odd[i];
    qr[std::size(odd)].x.x = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<QueryRecord> const dq(qr);
    DeviceArray<Vec3f> const dx(positions(qr));
    struct Case {
        csk::Radius r;
        bool clipped, timed;
    };
    for (Case const& c : {Case{csk::Radius::deposited(), false, false},
                          Case{csk::Radius::global(0.05f, 0.5f, 0), true, false},
                          Case{csk::Radius::knn(8, 0.1f), true, true},
                          Case{csk::Radius::per_query(), true, false}}) {
        csk::PhotonMap const m = cpu_map(dev, w, c.r, c.timed);
        std::vector<Query> qs(nq);
        for (uint32_t i = 0; i < nq; ++i)
            qs[i] = {qr[i].x, 0.0f, c.clipped ? qr[i].r : 0.0f, c.timed ? qr[i].time : -1.0f};
        PairList const want = gathered_pairs(m, qs);
        ASSERT_GT(want.size(), nq / 2);
        if (c.r.desc.policy == CSK_RADIUS_PER_QUERY) {
            EXPECT_GT(want.front().first, std::size(odd)) << "the odd queries find nothing";
        }
        csk::GpuQueries q;
        if (c.clipped) {
            q = strided(dq.get(), nq, c.timed);
        } else {
            q.x = &dx.get()->x;
            q.count = nq;
        }
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "policy " << c.r.desc.policy << " accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.upload(m));
            csk::GpuPairs p(gd, 1);
            for (int k = 0; k < 2; ++k) {
                Found const f = find(g, q, p);
                ASSERT_TRUE(f.ok);
                EXPECT_EQ(f.batches, (Batches{{0, nq}}));
                EXPECT_EQ(f.pairs, want);
                EXPECT_EQ(p.view().count, want.size());
            }
        }
    }
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A store's deposits serve as queries (GpuQueries(PhotonArrays)), each clipped at its radius, here
// over the map built from them on the device, where each finds itself; and records gives a store's
// deposits by index.
TEST(GpuPairs, TakeAStoresDepositsAsQueries) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1500;
    std::vector<Stored> const w = deposits(n);
    std::vector<PhotonNode> nodes(n);
    std::vector<RgbPhoton> records(n);
    std::vector<Query> qs(n);
    for (uint32_t i = 0; i < n; ++i) {
        nodes[i].pos = qs[i].x = w[i].d.pos;
        nodes[i].radius = w[i].d.radius;
        nodes[i].host_bits = w[i].d.host_bits;
        records[i] = w[i].record;
    }
    DeviceArray<PhotonNode> const dn(nodes);
    DeviceArray<RgbPhoton> const dr(records);
    csk::PhotonArrays<RgbPhoton> const a{dn.get(), dr.get(), nullptr, n};
    csk::PhotonMap const m = cpu_map(dev, w, csk::Radius::deposited());
    PairList const unclipped = gathered_pairs(m, qs);
    for (uint32_t i = 0; i < n; ++i)
        qs[i].r = w[i].d.radius;
    PairList const want = gathered_pairs(m, qs);
    EXPECT_LT(want.size(), unclipped.size());
    for (uint32_t i = 0; i < n; ++i)
        ASSERT_TRUE(std::binary_search(want.begin(), want.end(), std::make_pair(i, i))) << i;
    csk::Records<RgbPhoton> const r = csk::records(a);
    EXPECT_EQ(r.base, reinterpret_cast<unsigned char const*>(dr.get()));
    EXPECT_EQ(r.nodes, reinterpret_cast<unsigned char const*>(dn.get()));
    EXPECT_EQ(r.stride, sizeof(RgbPhoton));
    EXPECT_EQ(r.node_stride, sizeof(PhotonNode));
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.build(a, csk::Radius::deposited()));
        csk::GpuPairs p(gd);
        Found const f = find(g, csk::GpuQueries(a), p);
        ASSERT_TRUE(f.ok);
        EXPECT_EQ(f.pairs, want);
    }
}

// Where the device refuses a buffer for a batch's pairs, its first half is searched, once warned,
// and later finds keep the half (run_passes); where it refuses only the doubled buffer, the exact
// one serves. The pipeline's own allocations, refused, fail the find, which a retry makes. Each
// pipeline is made by a find of no queries, before the refusals counted.
TEST(GpuPairs, HalveTheBatchForARefusedBuffer) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h);
    uint32_t const nq = 400;
    csk::PhotonMap const m = cpu_map(dev, deposits(2000), csk::Radius::deposited());
    std::vector<QueryRecord> const qr = query_records(nq);
    std::vector<Query> qs(nq);
    for (uint32_t i = 0; i < nq; ++i)
        qs[i].x = qr[i].x;
    PairList const want = gathered_pairs(m, qs);
    // The second half has more pairs: its search grows the buffer the first half's use read.
    auto const half = std::lower_bound(want.begin(), want.end(), std::pair{nq / 2, 0u});
    EXPECT_GT(want.end() - half, half - want.begin());
    DeviceArray<Vec3f> const dx(positions(qr));
    csk::GpuQueries q, none;
    q.x = none.x = &dx.get()->x;
    q.count = nq;
    Batches const halves{{0, nq / 2}, {nq / 2, nq}};
    csk::PhotonMap walk(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(walk.upload(m));
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        int const warnings = h.warnings;
        csk::GpuPairs p(gd, 1);
        ASSERT_TRUE(find(g, none, p).ok);
        h.refuse = 1;
        Found f = find(g, q, p);
        EXPECT_EQ(h.refuse, 0);
        ASSERT_TRUE(f.ok);
        EXPECT_EQ(h.warnings, warnings + 1);
        EXPECT_EQ(h.warned, CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_EQ(f.batches, halves);
        EXPECT_EQ(f.pairs, want);
        f = find(g, q, p);
        EXPECT_EQ(f.batches, halves);
        EXPECT_EQ(f.pairs, want);

        csk::GpuPairs exact(gd, static_cast<uint32_t>(want.size() / 2 + 1));
        ASSERT_TRUE(find(g, none, exact).ok);
        h.refuse = 1;
        f = find(g, q, exact);
        EXPECT_EQ(h.refuse, 0);
        EXPECT_EQ(h.warnings, warnings + 1);
        EXPECT_EQ(f.batches, (Batches{{0, nq}}));
        EXPECT_EQ(f.pairs, want);

        bool const optix_map = accel != CSK_GPU_ACCEL_NONE;
        // Pairs holding the walk's batch, which a refused find leaves without one.
        csk::GpuPairs held;
        EXPECT_EQ(each_refusal(
                      h, gd,
                      [&] {
                          held = csk::GpuPairs(gd, static_cast<uint32_t>(want.size()));
                          return held && find(walk, q, held).ok && find(g, q, held).ok;
                      },
                      [&] { EXPECT_EQ(held.view().count, 0u); }),
                  optix_map ? 4 : 2); // the count, the buffer, the pipeline's records and params
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A PerQuery map's find under an accel builds one uncompacted GAS of a batch's query balls: a
// refused allocation of its boxes, its build or, after it, the pairs' buffer halves the batch.
TEST(GpuPairs, PerQueryHalvesTheBatchForARefusedBuild) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h);
    uint32_t const nq = 400;
    csk::PhotonMap const m = cpu_map(dev, deposits(2000), csk::Radius::per_query());
    std::vector<QueryRecord> const qr = query_records(nq);
    std::vector<Query> qs(nq);
    for (uint32_t i = 0; i < nq; ++i)
        qs[i] = {qr[i].x, 0.0f, qr[i].r};
    PairList const want = gathered_pairs(m, qs);
    ASSERT_FALSE(want.empty());
    DeviceArray<QueryRecord> const dq(qr);
    csk::GpuQueries const q = strided(dq.get(), nq, false);
    csk::GpuQueries none = q;
    none.count = 0;
    for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS}) {
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        for (int k = 1; k <= 4; ++k) { // the boxes, the build's temp, its output, the buffer
            SCOPED_TRACE(testing::Message() << "accel " << accel << " allocation " << k);
            csk::GpuPairs p(gd, 1);
            ASSERT_TRUE(find(g, none, p).ok); // its pipeline
            int const warnings = h.warnings;
            h.refuse = k;
            Found const f = find(g, q, p);
            EXPECT_EQ(h.refuse, 0);
            ASSERT_TRUE(f.ok);
            EXPECT_EQ(h.warnings, warnings + 1);
            EXPECT_EQ(h.warned, CSK_ERROR_OUT_OF_MEMORY);
            EXPECT_EQ(f.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
            EXPECT_EQ(f.pairs, want);
        }
        csk::GpuPairs big(gd, static_cast<uint32_t>(want.size()));
        ASSERT_TRUE(find(g, none, big).ok);
        int const allocs = h.allocs;
        ASSERT_TRUE(find(g, q, big).ok);
        EXPECT_EQ(h.allocs - allocs, 3); // the boxes, the build's temp and its output
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Refused before use runs, changing nothing: null pairs, function or positions, misaligned queries,
// a short desc, the pairs of another device, and an OptiX map whose geometry flags skip its any-hit
// or may call it twice. An empty map's batches have no pairs, so use sees none; no queries, no
// batch.
TEST(GpuPairs, RefuseWhatTheyCannotFind) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    csk::PhotonMap const m = cpu_map(dev, deposits(500), csk::Radius::deposited());
    DeviceArray<QueryRecord> const dq(query_records(100));
    csk::GpuQueries const q = strided(dq.get(), 100, true);
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(g.upload(m));
    csk::GpuPairs p(gd);
    ASSERT_TRUE(find(g, q, p).ok);
    uint32_t const count = p.view().count;
    ASSERT_GT(count, 0u);
    int used = 0;
    auto const use = [](void* u, uint64_t, uint64_t) { ++*static_cast<int*>(u); };
    auto const refused = [&](csk::PhotonMap const& map, CSKGpuQueries const* qs, CSKGpuPairs pairs,
                             CSKRangeFunction f, CSKError code) {
        EXPECT_FALSE(cskPhotonMapFindPairs(map.get(), qs, pairs, f, &used));
        EXPECT_EQ(gd.error(), code);
        EXPECT_EQ(p.view().count, count);
    };
    refused(g, &q, nullptr, use, CSK_ERROR_INVALID_ARGUMENT);
    refused(g, &q, p.get(), nullptr, CSK_ERROR_INVALID_ARGUMENT);
    refused(g, nullptr, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    csk::GpuPairs const elsewhere(other);
    refused(g, &q, elsewhere.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    for (int k = 0; k < 5; ++k) {
        csk::GpuQueries bad = q;
        if (k == 0)
            bad.x = nullptr;
        else if (k == 1)
            bad.r = reinterpret_cast<float const*>(reinterpret_cast<char const*>(bad.r) + 2);
        else if (k == 2)
            bad.time_stride = 6;
        else if (k == 3)
            bad.x_stride = 13;
        else
            bad.size = sizeof(CSKGpuQueries) - 1;
        SCOPED_TRACE(testing::Message() << "queries " << k);
        refused(g, &bad, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    }
    for (unsigned flags : {unsigned{OPTIX_GEOMETRY_FLAG_NONE},
                           unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT |
                                    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}}) {
        csk::PhotonMapDesc md = with(CSK_GPU_ACCEL_IAS);
        md.gpu.geometry_flags = flags;
        csk::PhotonMap f(gd, md);
        ASSERT_TRUE(f.upload(m));
        refused(f, &q, p.get(), use, CSK_ERROR_UNSUPPORTED);
    }
    EXPECT_EQ(used, 0);

    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMap empty(gd, with(accel));
        Found const f = find(empty, q, p);
        EXPECT_TRUE(f.ok);
        EXPECT_TRUE(f.batches.empty()); // no pairs, no use
        EXPECT_TRUE(f.pairs.empty());
    }
    csk::GpuQueries none = q;
    none.count = 0;
    Found const f = find(g, none, p);
    EXPECT_TRUE(f.ok);
    EXPECT_TRUE(f.batches.empty());
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A beam map's arrays are the CPU map's bytes, timed or not, under every accel, compacted or not,
// with its generation; and the builds take REQUIRE_SINGLE_ANYHIT_CALL by default, a desc's flags
// otherwise. Without beams a GPU device makes none.
TEST(GpuBeamMap, CopiesTheCpuMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    OptixFunctionTable table = OPTIX_FUNCTION_TABLE_SYMBOL;
    table.optixAccelBuild = record_build;
    csk::GpuDeviceDesc gdd;
    gdd.optix_context = optix.context;
    gdd.optix_function_table = &table;
    csk::Device const gd(gdd);
    ASSERT_TRUE(gd);
    if (!dev.supports("beams")) {
        EXPECT_FALSE(csk::BeamMap(gd));
        EXPECT_EQ(gd.error(), CSK_ERROR_UNSUPPORTED);
        GTEST_SKIP() << "no beams";
    }
    for (bool timed : {false, true}) {
        csk::BeamMap const m = cpu_beams(dev, 1000, timed);
        BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
        ASSERT_EQ(v.n, 1000u);
        ASSERT_EQ(v.times != nullptr, timed);
        for (int i = 0; i < 6; ++i) {
            CSKGpuAccel const accel = kAccels[i % 3];
            csk::BeamMapDesc md = with<csk::BeamMapDesc>(accel, i < 3);
            if (timed)
                md.gpu.geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
            csk::BeamMap g(gd, md);
            builds.clear();
            ASSERT_TRUE(g.upload(m)) << accel;
            EXPECT_EQ(g.generation(), m.generation());
            EXPECT_EQ(g.size(), v.n);
            EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
            ASSERT_EQ(builds.size(), accel == CSK_GPU_ACCEL_IAS   ? 2u
                                     : accel == CSK_GPU_ACCEL_GAS ? 1u
                                                                  : 0u);
            if (!builds.empty()) {
                EXPECT_EQ(builds[0].geometry_flags,
                          timed ? 0u : unsigned{OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL});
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

// As GpuPhotonMap.SkipsTheGenerationItHolds: a held generation makes no CUDA call, a rebuilt map
// uploads again, Clear forgets the generation, a cleared map empties it.
TEST(GpuBeamMap, SkipsTheGenerationItHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context, &h);
    csk::BeamMap g(gd);
    csk::BeamMap m = cpu_beams(dev, 500);
    ASSERT_TRUE(g.upload(m));
    int const allocs = h.allocs;
    uint32_t const first = m.generation();
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(g.upload(m));
    EXPECT_EQ(h.allocs, allocs);
    m = cpu_beams(dev, 500);
    ASSERT_NE(m.generation(), first);
    EXPECT_FALSE(g.upload(m));
    EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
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

// As GpuPhotonMap.ARefusalLeavesItEmpty: each of an upload's allocations refused in turn leaves the
// map empty, every byte returned, and a retry uploads; with every later allocation refused too.
TEST(GpuBeamMap, ARefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::BeamMap const m = cpu_beams(dev, 2000, true);
    for (int i = 0; i < 12; ++i) {
        CSKGpuAccel const accel = kAccels[i % 3];
        bool const compact = i % 6 < 3;
        Hook h;
        h.persistent = i > 5;
        csk::Device const gd = gpu_device(optix.context, &h);
        csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel, compact));
        ASSERT_TRUE(g.upload(m));
        int const allocs = h.allocs;
        int refused = 0;
        for (int k = 1; k <= allocs; ++k) {
            g.clear();
            h.refuse = k;
            if (!g.upload(m)) {
                ++refused;
                EXPECT_EQ(gd.error(), CSK_ERROR_OUT_OF_MEMORY) << "allocation " << k;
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
        // headers, records, times; the cut's counts, offsets and scratch, the pieces and their
        // boxes; NONE's centres, kd order, tree and pieces in that order, or the IAS's instance,
        // and each build's temp, output and, compacting, its size word (a refused compacted
        // buffer warns)
        int const build = compact ? 3 : 2;
        EXPECT_EQ(refused, accel == CSK_GPU_ACCEL_NONE  ? 12
                           : accel == CSK_GPU_ACCEL_GAS ? 8 + build
                                                        : 9 + 2 * build + (h.persistent && compact))
            << accel << " compact " << compact << " persistent " << h.persistent;
        g.clear();
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
}

// A map built on the device over the host's arrays or a store's beams holds the CPU build's arrays
// of the same beams, in their order and csk_reserved zeroed, under every accel, compacted or not,
// with a generation of its own and the default flags; over a store it empties it, which keeps its
// memory. Refused, leaving the map empty and the store as it was: another device's store, none,
// and a beam cskBeamMapBuild refuses; with the host's CUDA error pending a build does nothing.
TEST(GpuBeamMap, BuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    OptixFunctionTable table = OPTIX_FUNCTION_TABLE_SYMBOL;
    table.optixAccelBuild = record_build;
    csk::GpuDeviceDesc gdd;
    gdd.optix_context = optix.context;
    gdd.optix_function_table = &table;
    csk::Device const gd(gdd), other = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<Appended> w = appended_beams(n);
    DeviceArray<Appended> const stored(w);
    auto const compact = [&](csk::BeamDeposits<RgbBeam>& dep, Appended const* from) {
        queue_appends(dep.slots(), from, n, nullptr);
        return dep.compact();
    };
    csk::BeamMap const cpu = cpu_beams(dev, w);
    BeamMapView<RgbBeam> const v = cpu.view<RgbBeam>();
    ASSERT_EQ(v.n, n);
    csk::BeamDeposits<RgbBeam> dep(gd, gpu_desc(n));
    ASSERT_TRUE(compact(dep, stored.get()));
    csk::BeamArrays<RgbBeam> const a = dep.arrays();
    uint32_t last = 0;
    for (int i = 0; i < 6; ++i) {
        CSKGpuAccel const accel = kAccels[i % 3];
        csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel, i < 3));
        for (bool const over_store : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "accel " << accel << " over the store " << over_store);
            builds.clear();
            ASSERT_TRUE(over_store ? g.build(dep) : g.build(a));
            EXPECT_NE(g.generation(), 0u);
            EXPECT_NE(g.generation(), last);
            last = g.generation();
            EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
            ASSERT_EQ(builds.size(), accel == CSK_GPU_ACCEL_IAS   ? 2u
                                     : accel == CSK_GPU_ACCEL_GAS ? 1u
                                                                  : 0u);
            if (!builds.empty()) {
                EXPECT_EQ(builds[0].geometry_flags,
                          unsigned{OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL});
            }
            BeamMapView<RgbBeam> const gv = g.view<RgbBeam>();
            ASSERT_EQ(gv.n, n);
            EXPECT_EQ(device_bytes(gv.headers, n), host_bytes(v.headers, n));
            EXPECT_EQ(device_bytes(gv.records, n), host_bytes(v.records, n));
            EXPECT_EQ(gv.times, nullptr);
            EXPECT_EQ(gv.pieces != nullptr, accel != CSK_GPU_ACCEL_NONE);
            EXPECT_EQ(dep.arrays().count, over_store ? 0u : n);
        }
        ASSERT_TRUE(compact(dep, stored.get()));
        EXPECT_EQ(dep.arrays().headers, a.headers);
    }

    csk::BeamMap g(gd);
    ASSERT_TRUE(g.build(a));
    auto const refused = [&](bool ok, CSKError e) {
        EXPECT_FALSE(ok);
        EXPECT_EQ(gd.error(), e);
        EXPECT_EQ(g.size(), 0u);
        EXPECT_EQ(g.generation(), 0u);
    };
    csk::BeamDeposits<RgbBeam> others(other, gpu_desc(n));
    ASSERT_TRUE(compact(others, stored.get()));
    refused(g.build(others), CSK_ERROR_INVALID_ARGUMENT);
    refused(cskBeamMapBuild(g.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
    refused(cskBeamMapBuildArrays(g.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
    CSKGpuBeamArrays c{};
    ASSERT_TRUE(cskBeamDepositsGetArrays(dep.get(), &c));
    CSKGpuBeamArrays no_headers = c, small = c;
    no_headers.headers = nullptr;
    small.size = sizeof(small) - 1;
    refused(cskBeamMapBuildArrays(g.get(), &no_headers), CSK_ERROR_INVALID_ARGUMENT);
    refused(cskBeamMapBuildArrays(g.get(), &small), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(dep.arrays().count, n);
    EXPECT_EQ(others.arrays().count, n);
    // cskBeamMapBuild's refusals: a radius or cone_slope < 0 or NaN, an end +- its width past
    // 1.844e18, its own or the footprint's.
    for (int k = 0; k < 5; ++k) {
        std::vector<Appended> b = w;
        if (k == 0)
            b[n / 2].b.radius = -1.0f;
        else if (k == 1)
            b[n / 3].b.radius = std::numeric_limits<float>::quiet_NaN();
        else if (k == 2)
            b[n / 4].b.cone_slope = -1.0f;
        else if (k == 3)
            b[n / 5].b.cone_slope = std::numeric_limits<float>::quiet_NaN();
        else
            b[n - 1].b.p1.y = 2e18f;
        DeviceArray<Appended> const bad(b);
        ASSERT_TRUE(dep.clear());
        ASSERT_TRUE(compact(dep, bad.get()));
        refused(g.build(dep), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(dep.arrays().count, n);
    }
    ASSERT_TRUE(dep.clear());
    ASSERT_TRUE(compact(dep, stored.get()));
    { // and by the map's pixel footprint alone
        csk::BeamMapDesc md;
        md.pixel_footprint = {{0.0f, 0.0f, 0.0f}, 1e30f};
        csk::BeamMap wide(gd, md);
        EXPECT_FALSE(wide.build(a));
        EXPECT_EQ(gd.error(), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(wide.size(), 0u);
    }
    ASSERT_TRUE(g.build(a));
    uint32_t const built = g.generation();
    for (bool const over_store : {false, true}) {
        ASSERT_TRUE(host_error());
        EXPECT_FALSE(over_store ? g.build(dep) : g.build(a));
        EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
        EXPECT_EQ(g.size(), n);
        EXPECT_EQ(g.generation(), built);
        EXPECT_EQ(dep.arrays().count, n);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// n beams for device appends (appended_beams'), timed as `timed` says by photon (h 0.5, else 1;
// Few: photons 2 and 4), each photon three beams sharing its time: of every 40 photons one
// takes its predecessor's time, one 0 and one the float below 1. One beam in 97 has its ends at
// one point, and the last tenth lie 1000 along x.
std::vector<Appended> timed_beams(uint32_t n, Timed timed) {
    std::vector<Appended> w = appended_beams(n);
    std::mt19937 rng(n + 2);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float t = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t const photon = i / 3, kind = photon % 40;
        if (i % 3 == 0)
            t = kind == 1 ? t : kind == 2 ? 0.0f : kind == 3 ? std::nextafter(1.0f, 0.0f) : u(rng);
        bool const on = timed == Timed::All || (timed == Timed::Most && photon % 3 != 0) ||
                        (timed == Timed::Few && (photon == 2 || photon == 4));
        w[i].t = {t, on ? 0.5f : 1.0f};
        if (i % 97 == 5)
            w[i].b.p1 = w[i].b.p0;
        if (i >= n - n / 10) {
            w[i].b.p0.x += 1000.0f;
            w[i].b.p1.x += 1000.0f;
        }
    }
    return w;
}

} // namespace

// A device build keeps each beam's header, record and time as cskBeamMapBuild does, the times as
// the host gave them: from 1 to 40,000 beams, all, most, a few or none timed, under each accel and
// over a store. Under NONE the device's peak meanwhile is at most the map plus the larger of the
// check's flag and the pieces' tree and scratch. A time that is not finite is refused
// (INVALID_ARGUMENT), the map left empty.
TEST(GpuBeamMap, KeepsTheHostsTimes) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook h;
    {
        csk::Device const gd = gpu_device(optix.context, &h);
        ASSERT_TRUE(gd);
        struct Case {
            uint32_t n;
            Timed timed;
        };
        for (Case const c :
             {Case{1, Timed::All}, Case{17, Timed::Most}, Case{3375, Timed::All},
              Case{3375, Timed::Few}, Case{3375, Timed::None}, Case{40000, Timed::Most}}) {
            uint32_t const n = c.n;
            std::vector<Appended> const w = timed_beams(n, c.timed);
            std::vector<beam::Header> headers;
            std::vector<RgbBeam> records;
            std::vector<PhotonTime> times;
            csk::BeamDeposits<RgbBeam> pass(dev, cpu_desc(true));
            {
                auto b = pass.block(0);
                for (Appended const& a : w) {
                    b.push(a.b, a.record, a.t);
                    headers.push_back(a.b);
                    records.push_back(a.record);
                    times.push_back(a.t);
                }
            }
            csk::BeamMap cpu(dev);
            ASSERT_TRUE(cpu.build(pass));
            BeamMapView<RgbBeam> const v = cpu.view<RgbBeam>();
            ASSERT_EQ(v.n, n);
            ASSERT_EQ(std::memcmp(v.times, times.data(), n * sizeof(PhotonTime)), 0);
            auto const same = [&](BeamMapView<RgbBeam> const& gv) {
                EXPECT_EQ(device_bytes(gv.headers, n), host_bytes(v.headers, n));
                EXPECT_EQ(device_bytes(gv.records, n), host_bytes(v.records, n));
                ASSERT_NE(gv.times, nullptr);
                EXPECT_EQ(device_bytes(gv.times, n), host_bytes(v.times, n));
            };
            DeviceArray<beam::Header> const dh(headers);
            DeviceArray<RgbBeam> const dr(records);
            DeviceArray<PhotonTime> const dt(times);
            csk::BeamArrays<RgbBeam> const a{dh.get(), dr.get(), dt.get(), n};
            for (CSKGpuAccel const accel : kAccels) {
                SCOPED_TRACE(testing::Message() << "n " << n << " timed "
                                                << static_cast<int>(c.timed) << " accel " << accel);
                csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel));
                int64_t const before = h.held;
                h.peak = before;
                ASSERT_TRUE(g.build(a));
                same(g.view<RgbBeam>());
                if (accel != CSK_GPU_ACCEL_NONE)
                    continue;
                // the map and its pieces' tree (piece_tree: a piece 48 B, its box 24 B, at least
                // one a beam); then the check's flag; then the cut pieces and their boxes, centres
                // and kd order
                int64_t const map = n * int64_t{sizeof(beam::Header) + sizeof(RgbBeam) +
                                                sizeof(PhotonTime)},
                              tree = h.held - before - map, pieces = tree / 72;
                EXPECT_EQ(tree % 72, 0);
                EXPECT_GE(pieces, n);
                EXPECT_LE(
                    h.peak - before,
                    map + std::max(int64_t{4},
                                   tree + pieces * (72 + int64_t{sizeof(PhotonNode)} + 31) + kCub));
                if (n != 3375 || c.timed != Timed::All)
                    continue;
                csk::BeamDeposits<RgbBeam> store(gd, gpu_desc(n, true));
                DeviceArray<Appended> const st(w);
                queue_appends(store.slots(), st.get(), n, nullptr);
                ASSERT_TRUE(store.compact());
                ASSERT_TRUE(g.build(store));
                same(g.view<RgbBeam>());
            }
        }
        uint32_t const n = 1000;
        std::vector<Appended> const w = timed_beams(n, Timed::All);
        std::vector<beam::Header> headers;
        std::vector<RgbBeam> records;
        for (Appended const& a : w) {
            headers.push_back(a.b);
            records.push_back(a.record);
        }
        DeviceArray<beam::Header> const dh(headers);
        DeviceArray<RgbBeam> const dr(records);
        csk::BeamMap g(gd);
        for (int k = 0; k < 3; ++k) {
            std::vector<PhotonTime> times(n, PhotonTime{0.5f, 0.5f});
            if (k == 0)
                times[n / 2].t = std::numeric_limits<float>::quiet_NaN();
            else if (k == 1)
                times[n / 3].h = std::numeric_limits<float>::infinity();
            DeviceArray<PhotonTime> const dt(times);
            bool const ok = g.build(csk::BeamArrays<RgbBeam>{dh.get(), dr.get(), dt.get(), n});
            EXPECT_EQ(ok, k == 2);
            if (k < 2) {
                EXPECT_EQ(gd.error(), CSK_ERROR_INVALID_ARGUMENT);
            }
            EXPECT_EQ(g.size(), k == 2 ? n : 0u);
        }
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuPhotonMap.EachBuildRefusalCanBeRetried: each of a device beam build's allocations refused
// in turn leaves the map empty, the store as it was and every other byte returned, and a retry
// builds: the flag, the beams and records, a timed store's times, then with an accel the boxes and
// the structures; over arrays and over a store alike, with every later allocation refused too.
TEST(GpuBeamMap, EachBuildRefusalCanBeRetried) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h);
    uint32_t const n = 1000;
    DeviceArray<Appended> const stored(timed_beams(n, Timed::Most));
    for (bool const timed : {false, true}) {
        csk::BeamDeposits<RgbBeam> dep(gd, gpu_desc(n, timed));
        auto const compact = [&] {
            queue_appends(dep.slots(), stored.get(), n, nullptr);
            return dep.compact();
        };
        ASSERT_TRUE(compact());
        double const held = gd.stat("memory.bytes");
        for (int i = 0; i < 6; ++i) {
            CSKGpuAccel const accel = kAccels[i % 3];
            h.persistent = i >= 3;
            SCOPED_TRACE(testing::Message() << "timed " << timed << " accel " << accel
                                            << " persistent " << h.persistent);
            csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel, false));
            // the cut's counts, offsets and scratch, the pieces and their boxes; NONE's
            // centres, kd order, tree and pieces in that order, or each structure's temp and
            // output; an IAS's instance and its own
            int const sites = (accel == CSK_GPU_ACCEL_NONE  ? 9
                               : accel == CSK_GPU_ACCEL_GAS ? 7
                                                            : 10) +
                              (timed ? 1 : 0);
            csk::BeamArrays<RgbBeam> const a = dep.arrays();
            for (bool const over_store : {false, true}) {
                EXPECT_EQ(each_refusal(
                              h, gd, [&] { return over_store ? g.build(dep) : g.build(a); },
                              [&] {
                                  EXPECT_EQ(g.size(), 0u);
                                  EXPECT_EQ(g.generation(), 0u);
                                  EXPECT_EQ(g.handle(), 0u);
                                  EXPECT_EQ(dep.arrays().count, n);
                                  EXPECT_EQ(gd.stat("memory.bytes"), held);
                              }),
                          3 + sites);
                g.clear();
            }
            EXPECT_EQ(dep.arrays().count, 0u);
            ASSERT_TRUE(compact());
        }
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
}

// As a photon map's, a GPU device's, with an acceleration structure only on one with OptiX; the
// copies' other map of the right kind.
TEST(GpuBeamMap, ChecksItsDeviceAndDesc) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const with_optix = gpu_device(optix.context);
    csk::Device const without = gpu_device(nullptr);
    for (CSKGpuAccel accel : kAccels) {
        bool const none = accel == CSK_GPU_ACCEL_NONE;
        EXPECT_EQ(bool(csk::BeamMap(without, with<csk::BeamMapDesc>(accel))), none);
        EXPECT_EQ(without.error(), none ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT);
    }
    csk::BeamMapDesc md = with<csk::BeamMapDesc>(CSK_GPU_ACCEL_IAS);
    md.gpu.sbt_offset = UINT32_MAX;
    EXPECT_FALSE(csk::BeamMap(with_optix, md));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    // a finite eye and an angle >= 0
    for (int k = 0; k < 3; ++k) {
        csk::BeamMapDesc d;
        if (k == 0)
            d.pixel_footprint.angle = -1.0f;
        else if (k == 1)
            d.pixel_footprint.angle = std::numeric_limits<float>::infinity();
        else
            d.pixel_footprint.eye[1] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(csk::BeamMap(with_optix, d)) << k;
        EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    csk::BeamMap g(with_optix);
    EXPECT_FALSE(cskBeamMapUpload(g.get(), nullptr));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    // Download takes a CPU map and CopyFrom a GPU one; a CPU map's calls are refused first.
    csk::BeamMap const cpu(dev);
    for (CSKBeamMap other : {static_cast<CSKBeamMap>(nullptr), g.get(), cpu.get()}) {
        EXPECT_EQ(cskBeamMapDownload(g.get(), other), other == cpu.get());
        EXPECT_EQ(with_optix.error(),
                  other == cpu.get() ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(cskBeamMapCopyFrom(g.get(), other), other == g.get());
        EXPECT_EQ(with_optix.error(),
                  other == g.get() ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_FALSE(cskBeamMapDownload(cpu.get(), nullptr));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_FALSE(cskBeamMapCopyFrom(cpu.get(), g.get()));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// A window as a host may keep one, beside a word of its own.
struct BeamQueryRecord {
    beam::Query q;
    uint32_t host;
};

// n windows from the unit cube, one in eight reaching infinity, with widths and times drawn and
// half the pixels' footprints unknown.
std::vector<BeamQueryRecord> beam_query_records(uint32_t n) {
    std::mt19937 rng(n + 2);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    std::vector<BeamQueryRecord> q(n);
    for (uint32_t i = 0; i < n; ++i) {
        beam::Query& w = q[i].q;
        w.origin = {u(), u(), u()};
        Vec3f const d{u() - 0.5f, u() - 0.5f, u() - 0.5f};
        w.dir = d / length(d);
        w.t_near = 0.1f * u();
        w.t_far = i % 8 ? 0.2f + u() : std::numeric_limits<float>::infinity();
        w.u_width = u();
        w.w_pixel = i % 2 ? 0.005f * u() : 0.0f;
        w.time = u();
    }
    return q;
}

// The (query, beam) pairs the CPU's gather visits at qs, sorted.
PairList gathered_beam_pairs(csk::BeamMap const& m, std::vector<BeamQueryRecord> const& qs) {
    PairList p;
    for (uint32_t i = 0; i < qs.size(); ++i)
        m.gather(qs[i].q, [&](uint32_t b, beam::Hit const&, float) { p.emplace_back(i, b); });
    std::sort(p.begin(), p.end());
    return p;
}

csk::GpuBeamQueries beam_queries(void const* q, uint32_t stride, uint32_t n) {
    csk::GpuBeamQueries b;
    b.queries = static_cast<CSKBeamQuery const*>(q);
    b.stride = stride;
    b.count = n;
    return b;
}

} // namespace

// A beam find's pairs are those the CPU's gather visits, each once, under the IAS, the GAS and
// NONE's walk, on a device without OptiX too:
// untimed beams at packed windows; timed beams, and beams under a pixel footprint, at strided
// ones. BeamMapView::visit gives each pair the CPU visit's hit and time weight. Windows the gather
// refuses find none, one of them through beams with a NaN end, and so does one that ends before
// it starts. A buffer of one pair grows and the batch is searched again, and a second find fills
// it as it is; where the device refuses the buffer, the batch's halves are searched. A refused
// find on pairs that hold a photon batch leaves them without one.
TEST(GpuBeamPairs, AreTheCpuGathersVisits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h), bare = gpu_device(nullptr);
    uint32_t const n = 2000, nq = 400;
    std::vector<BeamQueryRecord> qr = beam_query_records(nq);
    float const nan = std::numeric_limits<float>::quiet_NaN();
    beam::Query through; // the cube's axis, every width whole
    through.origin = {0.5f, 0.5f, -0.5f};
    through.dir = {0.0f, 0.0f, 1.0f};
    through.t_far = std::numeric_limits<float>::infinity();
    through.u_width = 1.0f;
    qr[1].q = qr[2].q = through;
    qr[1].q.t_near = -1.0f;
    qr[2].q.t_far = nan;
    qr[3].q.origin.x = 2e18f;
    qr[4].q.dir.y = nan;
    qr[5].q.t_near = qr[5].q.t_far + 1.0f;
    std::vector<beam::Query> packed;
    for (BeamQueryRecord const& r : qr)
        packed.push_back(r.q);
    DeviceArray<BeamQueryRecord> const dq(qr);
    DeviceArray<beam::Query> const dp(packed);
    csk::PhotonMap walk(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(walk.upload(cpu_map(dev, deposits(500), csk::Radius::deposited())));
    DeviceArray<Vec3f> const px(positions(query_records(100)));
    csk::GpuQueries pq;
    pq.x = &px.get()->x;
    pq.count = 100;
    struct Case {
        bool timed;
        CSKPixelFootprint f;
    };
    struct Visit {
        beam::Hit h;
        float kt;
    };
    PairList plain;
    for (Case const& c :
         {Case{false, {}}, Case{true, {}}, Case{false, {{0.5f, 0.5f, -2.0f}, 0.01f}}}) {
        csk::BeamMap const m = cpu_beams(dev, n, c.timed, c.f);
        BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
        PairList want;
        std::vector<Visit> visits;
        for (uint32_t i = 0; i < nq; ++i)
            m.gather(qr[i].q, [&](uint32_t b, beam::Hit const& hit, float kt) {
                want.emplace_back(i, b);
                visits.push_back({hit, kt});
            });
        for (std::size_t k = 0; k < want.size(); ++k) {
            beam::Hit hit;
            float const kt = v.visit(want[k].second, qr[want[k].first].q, hit);
            ASSERT_EQ(std::memcmp(&hit, &visits[k].h, sizeof(hit)), 0) << k;
            ASSERT_EQ(kt, visits[k].kt) << k;
        }
        std::sort(want.begin(), want.end());
        EXPECT_GT(want.size(), nq);
        bool const packed_queries = !c.timed && c.f.angle == 0.0f;
        if (packed_queries)
            plain = want;
        else
            EXPECT_NE(want, plain); // the times and the footprint matter
        for (uint32_t i = 1; i <= 4; ++i)
            EXPECT_FALSE(m.gather(qr[i].q, [](uint32_t, beam::Hit const&, float) {})) << i;
        EXPECT_FALSE(gathered_beam_pairs(m, {{through, 0}}).empty());
        csk::GpuBeamQueries const q = packed_queries
                                          ? beam_queries(dp.get(), 0, nq)
                                          : beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), nq);
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "timed " << c.timed << " footprint " << c.f.angle
                                            << " accel " << accel);
            csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel));
            ASSERT_TRUE(g.upload(m));
            csk::GpuPairs p(gd, 1);
            for (int k = 0; k < 2; ++k) {
                Found const f = find(g, q, p);
                ASSERT_TRUE(f.ok);
                EXPECT_EQ(f.batches, (Batches{{0, nq}}));
                EXPECT_EQ(f.pairs, want);
            }
            csk::GpuPairs halved(gd, 1);
            csk::GpuBeamQueries none = q;
            none.count = 0;
            // the pipeline (but under NONE), before the refusal
            ASSERT_TRUE(find(g, none, halved).ok);
            int const warnings = h.warnings;
            h.refuse = 1;
            Found const f = find(g, q, halved);
            EXPECT_EQ(h.refuse, 0);
            EXPECT_EQ(h.warnings, warnings + 1);
            EXPECT_EQ(f.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
            EXPECT_EQ(f.pairs, want);

            csk::GpuPairs held;
            EXPECT_EQ(each_refusal(
                          h, gd,
                          [&] {
                              held = csk::GpuPairs(gd, 1u << 16);
                              return held && find(walk, pq, held).ok && held.view().count &&
                                     find(g, q, held).ok;
                          },
                          [&] { EXPECT_EQ(held.view().count, 0u); }),
                      // the count, the buffer and, but under NONE, the pipeline's records and
                      // params
                      accel == CSK_GPU_ACCEL_NONE ? 2 : 4);
            if (accel == CSK_GPU_ACCEL_NONE) {
                csk::BeamMap b(bare, with<csk::BeamMapDesc>(accel));
                ASSERT_TRUE(b.upload(m));
                csk::GpuPairs bp(bare, 1);
                Found const found = find(b, q, bp);
                ASSERT_TRUE(found.ok);
                EXPECT_EQ(found.pairs, want);
            }
        }
    }
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuPairs.RefuseWhatTheyCannotFind: null pairs, function or windows, a misaligned window, a
// stride not a multiple of 4 or below a window's, a short desc, the pairs of another device, and
// a map whose geometry flags skip its any-hit or may call it twice. An empty map's batches have no
// pairs; no windows, no batch.
TEST(GpuBeamPairs, RefuseWhatTheyCannotFind) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    csk::BeamMap const m = cpu_beams(dev, 500);
    DeviceArray<BeamQueryRecord> const dq(beam_query_records(100));
    csk::GpuBeamQueries const q = beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), 100);
    csk::BeamMap g(gd, with<csk::BeamMapDesc>(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(g.upload(m));
    csk::GpuPairs p(gd);
    ASSERT_TRUE(find(g, q, p).ok);
    uint32_t const count = p.view().count;
    ASSERT_GT(count, 0u);
    int used = 0;
    auto const use = [](void* u, uint64_t, uint64_t) { ++*static_cast<int*>(u); };
    auto const refused = [&](csk::BeamMap const& map, CSKGpuBeamQueries const* qs,
                             CSKGpuPairs pairs, CSKRangeFunction f, CSKError code) {
        EXPECT_FALSE(cskBeamMapFindPairs(map.get(), qs, pairs, f, &used));
        EXPECT_EQ(gd.error(), code);
        EXPECT_EQ(p.view().count, count);
    };
    refused(g, &q, nullptr, use, CSK_ERROR_INVALID_ARGUMENT);
    refused(g, &q, p.get(), nullptr, CSK_ERROR_INVALID_ARGUMENT);
    refused(g, nullptr, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    csk::GpuPairs const elsewhere(other);
    refused(g, &q, elsewhere.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    for (int k = 0; k < 5; ++k) {
        csk::GpuBeamQueries bad = q;
        if (k == 0)
            bad.queries = nullptr;
        else if (k == 1)
            bad.queries = reinterpret_cast<CSKBeamQuery const*>(
                reinterpret_cast<char const*>(bad.queries) + 2);
        else if (k == 2)
            bad.stride = sizeof(BeamQueryRecord) + 2;
        else if (k == 3)
            bad.stride = sizeof(CSKBeamQuery) - 4;
        else
            bad.size = sizeof(CSKGpuBeamQueries) - 1;
        SCOPED_TRACE(testing::Message() << "queries " << k);
        refused(g, &bad, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    }
    for (unsigned flags : {unsigned{OPTIX_GEOMETRY_FLAG_NONE},
                           unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT |
                                    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}}) {
        csk::BeamMapDesc md = with<csk::BeamMapDesc>(CSK_GPU_ACCEL_IAS);
        md.gpu.geometry_flags = flags;
        csk::BeamMap f(gd, md);
        ASSERT_TRUE(f.upload(m));
        refused(f, &q, p.get(), use, CSK_ERROR_UNSUPPORTED);
    }
    EXPECT_EQ(used, 0);

    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::BeamMap empty(gd, with<csk::BeamMapDesc>(accel));
        Found const f = find(empty, q, p);
        EXPECT_TRUE(f.ok);
        EXPECT_TRUE(f.batches.empty()); // no pairs, no use
        EXPECT_TRUE(f.pairs.empty());
    }
    csk::GpuBeamQueries none_q = q;
    none_q.count = 0;
    Found const f = find(g, none_q, p);
    EXPECT_TRUE(f.ok);
    EXPECT_TRUE(f.batches.empty());
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// Every visit a CPU gather of m makes at qs: the window's index, the beam's, and the bits of the
// hit and of the time weight; sorted, as the order is the tree's.
using BeamVisit = std::array<uint32_t, 11>;
std::vector<BeamVisit> visits(csk::BeamMap const& m, std::vector<BeamQueryRecord> const& qs) {
    static_assert(sizeof(beam::Hit) == 8 * sizeof(float));
    std::vector<BeamVisit> v;
    for (uint32_t i = 0; i < qs.size(); ++i)
        EXPECT_TRUE(m.gather(qs[i].q, [&](uint32_t b, beam::Hit const& h, float kt) {
            BeamVisit x{i, b};
            std::memcpy(&x[2], &h, sizeof(h));
            std::memcpy(&x[10], &kt, sizeof(kt));
            v.push_back(x);
        }));
    std::sort(v.begin(), v.end());
    return v;
}

// A beam map's headers, records and times, in host memory or, for a GPU map, the device's.
std::vector<unsigned char> beam_bytes(csk::BeamMap const& m, bool gpu = false) {
    BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
    auto const bytes = [&](auto const* p, std::size_t n) {
        return !n ? std::vector<unsigned char>{} : gpu ? device_bytes(p, n) : host_bytes(p, n);
    };
    std::vector<unsigned char> b = bytes(v.headers, v.n);
    for (std::vector<unsigned char> const& more :
         {bytes(v.records, v.n), bytes(v.times, v.times ? v.n : 0)})
        b.insert(b.end(), more.begin(), more.end());
    return b;
}

// Its pixel footprint: the eye, then the angle.
std::array<float, 4> footprint_of(csk::BeamMap const& m) {
    CSKBeamMapData d{};
    EXPECT_TRUE(cskBeamMapGetData(m.get(), &d));
    CSKPixelFootprint const& f = d.pixel_footprint;
    return {f.eye[0], f.eye[1], f.eye[2], f.angle};
}

constexpr CSKPixelFootprint kFootprint{{0.5f, 0.5f, -2.0f}, 0.01f};

template <class T> std::vector<T> field(std::vector<Appended> const& w, T Appended::* f) {
    std::vector<T> v;
    for (Appended const& a : w)
        v.push_back(a.*f);
    return v;
}

// A wave's beams as a host's arrays in device memory, with their times if timed.
struct BeamArraysOnDevice {
    BeamArraysOnDevice(std::vector<Appended> const& w, bool t)
        : headers(field(w, &Appended::b)), records(field(w, &Appended::record)),
          times(field(w, &Appended::t)), n(static_cast<uint32_t>(w.size())), timed(t) {}
    csk::BeamArrays<RgbBeam> arrays() const {
        return {headers.get(), records.get(), timed ? times.get() : nullptr, n};
    }
    DeviceArray<beam::Header> const headers;
    DeviceArray<RgbBeam> const records;
    DeviceArray<PhotonTime> const times;
    uint32_t const n;
    bool const timed;
};

// The CPU's map of w in its order, timed or not, under footprint f.
csk::BeamMap cpu_beams(csk::Device const& d, std::vector<Appended> const& w, bool timed,
                       CSKPixelFootprint const& f) {
    csk::BeamDeposits<RgbBeam> pass(d, cpu_desc(timed));
    {
        auto b = pass.block(0);
        for (Appended const& a : w) {
            if (timed)
                b.push(a.b, a.record, a.t);
            else
                b.push(a.b, a.record);
        }
    }
    BeamMapDesc bd;
    bd.pixel_footprint = f;
    csk::BeamMap m(d, bd);
    EXPECT_TRUE(m.build(pass));
    return m;
}

} // namespace

// xpu: a download is the CPU build of the GPU map's beams: their headers, records and times byte
// for byte and the CPU's own pieces and BVH, so its gathers visit what the CPU build's do, bit for
// bit, at the GPU map's generation and pixel footprint, which a CPU map of another keeps until its
// next build; for maps uploaded, built over arrays or over a store, timed or not, under every
// accel, without the GPU device's memory, each adding its beams to the CPU device's stats. An
// upload of it back and a second download make no CUDA call. A failure (the CPU device's budget)
// leaves the CPU map empty, its bytes returned; an empty GPU map downloads as one.
TEST(GpuBeamMap, DownloadsAsTheCpuBuildsIt) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1500;
    std::vector<BeamQueryRecord> const qs = beam_query_records(400);
    auto const check = [&](csk::BeamMap& g, csk::BeamMap const& want) {
        csk::BeamMap c(dev); // of no footprint
        double const held = gd.stat("memory.bytes"), beams = dev.stat("beam_map.beams");
        ASSERT_TRUE(g.download(c));
        EXPECT_EQ(gd.stat("memory.bytes"), held);
        EXPECT_EQ(dev.stat("beam_map.beams") - beams, double(want.size()));
        EXPECT_EQ(c.generation(), g.generation());
        EXPECT_EQ(c.size(), want.size());
        EXPECT_EQ(beam_bytes(c), beam_bytes(want));
        EXPECT_EQ(footprint_of(c), footprint_of(want));
        std::vector<BeamVisit> const found = visits(c, qs);
        EXPECT_GT(found.size(), qs.size());
        EXPECT_EQ(found, visits(want, qs));
        ASSERT_TRUE(host_error()); // neither call makes one
        EXPECT_TRUE(g.upload(c));
        EXPECT_TRUE(g.download(c));
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
        EXPECT_EQ(dev.stat("beam_map.beams") - beams, double(want.size()));
    };
    for (int k = 0; k < 3; ++k) {
        csk::BeamMap const m = cpu_beams(dev, n, k == 1, k == 2 ? kFootprint : CSKPixelFootprint{});
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "uploaded " << k << ", accel " << accel);
            csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel));
            ASSERT_TRUE(g.upload(m));
            check(g, m);
        }
    }
    std::vector<Appended> const w = timed_beams(n, Timed::Most);
    DeviceArray<Appended> const stored(w);
    for (bool const timed : {false, true}) {
        CSKPixelFootprint const f = timed ? kFootprint : CSKPixelFootprint{};
        csk::BeamMap const want = cpu_beams(dev, w, timed, f);
        BeamArraysOnDevice const a(w, timed);
        csk::BeamDeposits<RgbBeam> store(gd, gpu_desc(n, timed));
        for (CSKGpuAccel accel : kAccels) {
            csk::BeamMapDesc md = with<csk::BeamMapDesc>(accel);
            md.pixel_footprint = f;
            csk::BeamMap g(gd, md);
            for (bool const over_store : {false, true}) {
                SCOPED_TRACE(testing::Message() << "built, timed " << timed << ", accel " << accel
                                                << ", over the store " << over_store);
                if (over_store) {
                    queue_appends(store.slots(), stored.get(), n, nullptr);
                    ASSERT_TRUE(store.compact());
                }
                ASSERT_TRUE(over_store ? g.build(store) : g.build(a.arrays()));
                check(g, want);
            }
            g.clear(); // back to the desc's footprint
            EXPECT_EQ(footprint_of(g), footprint_of(want));
        }
    }

    csk::BeamMap g(gd);
    ASSERT_TRUE(g.upload(cpu_beams(dev, 1000, true, kFootprint)));
    csk::BeamMap c = cpu_beams(dev, 10);
    ASSERT_TRUE(g.download(c));
    EXPECT_EQ(footprint_of(c), footprint_of(g));
    csk::BeamDeposits<RgbBeam> const none(dev);
    ASSERT_TRUE(c.build(none));
    EXPECT_EQ(footprint_of(c), (std::array<float, 4>{}));

    csk::Device small(csk::DeviceDesc::defaults());
    csk::BeamMap d = cpu_beams(small, 10);
    uint32_t const before = d.generation();
    ASSERT_TRUE(small.set_memory_budget(1));
    EXPECT_FALSE(g.download(d));
    EXPECT_EQ(gd.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(d.size(), 0u);
    EXPECT_NE(d.generation(), before);
    EXPECT_NE(d.generation(), g.generation());
    EXPECT_EQ(small.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(small.set_memory_budget(0));
    ASSERT_TRUE(g.download(d));
    EXPECT_EQ(d.size(), 1000u);
    g.clear();
    ASSERT_TRUE(g.download(d));
    EXPECT_EQ(d.size(), 0u);
    EXPECT_EQ(d.generation(), 0u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A download's reservations on the CPU map's device, each refused in turn and then every later
// one too: the arrays, the pieces and the BVH, which Embree's threads reserve in no fixed order
// (Beams.RefusalAnywhere). Each leaves the CPU map empty at a generation not the GPU map's, every
// byte returned, and the GPU map as it was, the error on its device. Done, the CPU device holds
// the CPU map, the GPU device what it held.
TEST(GpuBeamMap, EachDownloadRefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    if (!csk::Device(csk::DeviceDesc::defaults()).supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    BeamArraysOnDevice const a(timed_beams(n, Timed::Most), true);
    csk::BeamMap g(gd);
    ASSERT_TRUE(g.build(a.arrays()));
    uint32_t const generation = g.generation();
    double const held = gd.stat("memory.bytes");
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(persistent ? "persistent" : "transient");
        csktest::Reservations res(persistent);
        csk::DeviceDesc dd;
        csk::Device const d(res.on(dd));
        csk::BeamMap c(d);
        int const sites = csktest::each_reservation_refusal(
            d.get(), res, [&] { return g.download(c); },
            [&](bool ok) {
                EXPECT_EQ(c.size(), ok ? n : 0u);
                EXPECT_EQ(c.generation() == generation, ok);
                EXPECT_EQ(g.size(), n);
                EXPECT_EQ(g.generation(), generation);
                EXPECT_EQ(gd.stat("memory.bytes"), held);
                c.clear();
            },
            gd.get());
        EXPECT_GT(sites, 5);
        for (char const* site :
             {"beam map: beams", "beam map: records", "beam map: times", "beam pieces", "beam BVH"})
            EXPECT_TRUE(res.reached(site)) << site;
        EXPECT_EQ(c.size(), n);
        EXPECT_EQ(d.stat("memory.bytes"), static_cast<double>(res.net.load()));
        EXPECT_GT(d.stat("memory.bytes"),
                  n * double(sizeof(beam::Header) + sizeof(RgbBeam) + sizeof(PhotonTime)));
        EXPECT_EQ(gd.stat("memory.bytes"), held);
    }
}

// xpu: a copy from another GPU map, of another device, holds its beams, records and times byte for
// byte at its generation and pixel footprint, under every accel on either side, from maps built on
// the device (timed, under a footprint) or uploaded; its finds are the other's and it downloads as
// the other does. A second copy makes no CUDA call. Its memory is its own device's: the copy asks
// the other's for none, so it succeeds at the other's budget, while its own budget's refusal leaves
// it empty and the other as it was. A copy of an empty map empties it, at generation 0.
TEST(GpuBeamMap, CopiesAnotherGpusMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device here = gpu_device(optix.context), there = gpu_device(optix.context);
    uint32_t const n = 1200, nq = 400;
    std::vector<BeamQueryRecord> const qr = beam_query_records(nq);
    DeviceArray<BeamQueryRecord> const dq(qr);
    csk::GpuBeamQueries const q = beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), nq);
    BeamArraysOnDevice const a(timed_beams(n, Timed::Most), true);
    csk::BeamMap const m = cpu_beams(dev, n);
    for (bool const built : {true, false})
        for (CSKGpuAccel from_accel : kAccels) {
            csk::BeamMapDesc fd = with<csk::BeamMapDesc>(from_accel);
            if (built)
                fd.pixel_footprint = kFootprint;
            csk::BeamMap from(there, fd);
            ASSERT_TRUE(built ? from.build(a.arrays()) : from.upload(m));
            csk::BeamMap want(dev);
            ASSERT_TRUE(from.download(want));
            csk::GpuPairs fp(there);
            Found const wf = find(from, q, fp);
            ASSERT_TRUE(wf.ok);
            EXPECT_GT(wf.pairs.size(), nq);
            for (CSKGpuAccel accel : kAccels) {
                SCOPED_TRACE(testing::Message()
                             << "built " << built << ", from " << from_accel << " to " << accel);
                csk::BeamMap g(here, with<csk::BeamMapDesc>(accel));
                double const held = there.stat("memory.bytes");
                ASSERT_TRUE(g.copy_from(from));
                EXPECT_EQ(there.stat("memory.bytes"), held);
                EXPECT_EQ(g.generation(), from.generation());
                EXPECT_EQ(g.size(), n);
                EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
                EXPECT_EQ(beam_bytes(g, true), beam_bytes(from, true));
                EXPECT_EQ(footprint_of(g), footprint_of(from));
                csk::GpuPairs p(here);
                Found const f = find(g, q, p);
                ASSERT_TRUE(f.ok);
                EXPECT_EQ(f.pairs, wf.pairs);
                csk::BeamMap c(dev);
                ASSERT_TRUE(g.download(c));
                EXPECT_EQ(beam_bytes(c), beam_bytes(want));
                EXPECT_EQ(visits(c, qr), visits(want, qr));
                ASSERT_TRUE(host_error());
                EXPECT_TRUE(g.copy_from(from));
                EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
            }
        }

    csk::BeamMap from(there), other(there), g(here);
    ASSERT_TRUE(from.build(a.arrays()));
    ASSERT_TRUE(other.upload(m));
    std::vector<unsigned char> const bytes = beam_bytes(from, true);
    ASSERT_TRUE(there.set_memory_budget(static_cast<int64_t>(there.stat("memory.bytes")) + 1));
    ASSERT_TRUE(g.copy_from(from));
    EXPECT_EQ(g.generation(), from.generation());
    ASSERT_TRUE(there.set_memory_budget(0));
    ASSERT_TRUE(g.copy_from(other));
    ASSERT_TRUE(here.set_memory_budget(1));
    EXPECT_FALSE(g.copy_from(from));
    EXPECT_EQ(here.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(here.stat("memory.bytes"), 0.0);
    EXPECT_EQ(from.size(), n);
    EXPECT_EQ(beam_bytes(from, true), bytes);
    ASSERT_TRUE(here.set_memory_budget(0));
    ASSERT_TRUE(g.copy_from(from));
    EXPECT_EQ(beam_bytes(g, true), bytes);
    csk::BeamMap const empty(there);
    ASSERT_TRUE(g.copy_from(empty));
    EXPECT_EQ(g.size(), 0u);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(g.handle(), 0u);
    EXPECT_EQ(here.stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuBeamMap.ARefusalLeavesItEmpty, for a copy: each of its allocations refused in turn leaves
// it empty without a generation, every byte returned, and the other map as it was, and a retry
// copies; with every later allocation refused too. The other device, refusing every allocation
// meanwhile, is asked for none.
TEST(GpuBeamMap, EachCopyRefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    if (!csk::Device(csk::DeviceDesc::defaults()).supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook h, th;
    csk::Device const here = gpu_device(optix.context, &h), there = gpu_device(optix.context, &th);
    uint32_t const n = 1000;
    BeamArraysOnDevice const a(timed_beams(n, Timed::Most), true);
    for (int i = 0; i < 6; ++i) {
        CSKGpuAccel const accel = kAccels[i % 3];
        h.persistent = i >= 3;
        SCOPED_TRACE(testing::Message() << "accel " << accel << " persistent " << h.persistent);
        csk::BeamMap from(there, with<csk::BeamMapDesc>(kAccels[(i + 1) % 3]));
        ASSERT_TRUE(from.build(a.arrays()));
        std::vector<unsigned char> const bytes = beam_bytes(from, true);
        csk::BeamMap g(here, with<csk::BeamMapDesc>(accel, false));
        th.refuse = 1;
        th.persistent = true;
        // the headers, records and times; the cut's counts, offsets and scratch, the pieces and
        // their boxes; then NONE's centres, kd order, tree and pieces, or each structure's temp
        // and output and an IAS's instance
        EXPECT_EQ(each_refusal(
                      h, here, [&] { return g.copy_from(from); },
                      [&] {
                          EXPECT_EQ(g.size(), 0u);
                          EXPECT_EQ(g.generation(), 0u);
                          EXPECT_EQ(g.handle(), 0u);
                          EXPECT_EQ(h.held, 0);
                          EXPECT_EQ(here.stat("memory.bytes"), 0.0);
                          EXPECT_EQ(from.size(), n);
                          EXPECT_EQ(beam_bytes(from, true), bytes);
                      }),
                  accel == CSK_GPU_ACCEL_NONE  ? 12
                  : accel == CSK_GPU_ACCEL_GAS ? 10
                                               : 13);
        EXPECT_EQ(th.refuse, 1);
        th.refuse = 0;
        EXPECT_EQ(g.generation(), from.generation());
        EXPECT_EQ(beam_bytes(g, true), bytes);
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
}

// xpu across two GPUs: a beam map built on each is copied to the other, its beams on the other's
// device, where it finds the CPU gather's pairs, and both download as the CPU map.
TEST(GpuBeamMap, TwoGpusCopyEachOthersMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    Optix const optix[2] = {Optix(0), Optix(1)};
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    uint32_t const nq = 200;
    csk::BeamMap const m = cpu_beams(dev, 1000, true);
    std::vector<BeamQueryRecord> const qr = beam_query_records(nq);
    PairList const want = gathered_beam_pairs(m, qr);
    csk::Device g[2];
    csk::BeamMap built[2], copied[2];
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess);
        g[i] = gpu_device(optix[i].context, nullptr, i);
        built[i] =
            csk::BeamMap(g[i], with<csk::BeamMapDesc>(i ? CSK_GPU_ACCEL_NONE : CSK_GPU_ACCEL_GAS));
        copied[i] =
            csk::BeamMap(g[i], with<csk::BeamMapDesc>(i ? CSK_GPU_ACCEL_GAS : CSK_GPU_ACCEL_NONE));
        ASSERT_TRUE(built[i].upload(m));
    }
    for (int i = 0; i < 2; ++i) {
        ASSERT_TRUE(copied[i].copy_from(built[1 - i]));
        EXPECT_EQ(copied[i].generation(), m.generation());
        cudaPointerAttributes at{};
        ASSERT_EQ(cudaPointerGetAttributes(&at, copied[i].view<RgbBeam>().headers), cudaSuccess);
        EXPECT_EQ(at.device, i);
        ASSERT_EQ(cudaSetDevice(i), cudaSuccess); // the queries' and the found pairs' device
        DeviceArray<BeamQueryRecord> const dq(qr);
        csk::GpuPairs p(g[i]);
        Found const f = find(copied[i], beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), nq), p);
        ASSERT_TRUE(f.ok);
        EXPECT_EQ(f.pairs, want);
        csk::BeamMap c(dev);
        ASSERT_TRUE(copied[i].download(c));
        EXPECT_EQ(beam_bytes(c), beam_bytes(m));
        EXPECT_EQ(visits(c, qr), visits(m, qr));
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// RgbPhoton's flux under Rec. 709's luminance, and csk::detail::Energy's sum of it.
constexpr CSKRecordEnergy kFluxEnergy{offsetof(RgbPhoton, flux), 3, {0.2126f, 0.7152f, 0.0722f}};
float flux_energy(RgbPhoton const& r) {
    float e = 0.0f;
    for (int c = 0; c < 3; ++c)
        e += kFluxEnergy.coeffs[c] * r.flux[c];
    return e;
}

// A pick's outputs where a host keeps them, side by side.
struct PickOut {
    uint32_t index;
    float scale;
    bool operator==(PickOut const& o) const { return index == o.index && scale == o.scale; }
};

// The CPU's picks of the first `live` queries, the deposits each could pick, and their credits
// (csk::guide::credit) by brute force: each deposit within its own radius.
struct CpuPicks {
    std::vector<Picked> picks;
    std::vector<std::vector<uint32_t>> could;
    std::vector<uint64_t> credits;
};
CpuPicks cpu_picks(csk::PhotonMap const& m, std::vector<Query> const& qs,
                   std::vector<float> const& credit, uint32_t live, Kernel k, uint32_t cells) {
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    CpuPicks c;
    c.credits.assign(cells, 0);
    guide::FeedbackView const fb{c.credits.data(), nullptr, cells};
    for (uint32_t i = 0; i < live; ++i) {
        c.picks.push_back(pick(v, qs[i], k, [&](uint32_t d) { return flux_energy(v[d]); }));
        for (uint32_t d = 0; d < v.n; ++d) {
            float const own = v.nodes[d].radius, d2 = length_squared(v.nodes[d].pos - qs[i].x);
            float const t = time_kernel(v.times ? v.times + d : nullptr, qs[i].time);
            if (d2 < own * own)
                guide::credit(fb, guide::Channel::Surface, v[d].guide,
                              credit[i] * (kernel(k, flux_energy(v[d]), d2, own) * t));
        }
        std::vector<uint32_t> could;
        gather(v, qs[i], k, [&](uint32_t d, float w) {
            if (w > 0.0f)
                could.push_back(d);
        });
        c.could.push_back(could);
    }
    return c;
}

// A Pairs guide of 4 x 16 x 16 cells, more than the deposits' ids.
csk::Guide pairs_guide(csk::Device const& d) {
    std::vector<CSKEmitter> const em{{7, 0}, {9, 0}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 0.5f}, {4, {2.0f, 1.0f, 0.0f}, 0.25f}};
    std::vector<float> const w{1.0f, 2.0f, 3.0f, 4.0f};
    csk::Guide g(d);
    EXPECT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 2, w.data())));
    return g;
}

} // namespace

// A pick is csk::pick's under every accel [CK20 6.1], and so are its credits [CK20 5], of each
// deposit within its own radius: a Knn map at clipped queries under the Uniform kernel, and a
// timed one with times under the Cone. The kd walk picks the CPU's deposit and scale; OptiX,
// whose any-hit order is its own, a deposit the CPU's could pick, its scale times its energy the
// CPU's sum. Queries from the device's count on keep their outputs, and credit nothing; nor
// does a pick without credit weights or a guide. Released on a thread without a context, a map
// with the pick's pipeline leaves it none.
TEST(GpuPicks, AreTheCpuPicks) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000, nq = 500, live = 400;
    std::vector<Stored> w = deposits(n);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (Stored& s : w)
        s.t = {u01(rng), 1.0f};
    std::vector<QueryRecord> const qr = query_records(nq);
    std::vector<float> u(nq), credit(nq);
    for (uint32_t i = 0; i < nq; ++i) {
        u[i] = u01(rng);
        // past 2^32 in fixed point, and clamped, to saturate cells (round_fixed)
        credit[i] = u01(rng) * (i % 4 == 0 ? 0x1p32f : i % 4 == 1 ? 0x1p8f : 0x1p-8f);
    }
    DeviceArray<QueryRecord> const dq(qr);
    DeviceArray<float> const du(u), dc(credit);
    DeviceArray<uint32_t> const dcount(std::vector<uint32_t>{live});
    csk::Guide const cpu_guide = pairs_guide(dev);
    csk::Guide gg(gd);
    ASSERT_TRUE(gg.upload(cpu_guide, CSK_GPU_GUIDE_FEEDBACK));
    uint32_t const cells = gg.feedback().n;
    ASSERT_GE(cells, n);
    csk::PhotonMap last; // the last with the pick's pipeline
    for (bool timed : {false, true}) {
        Kernel const k = timed ? Kernel::Cone : Kernel::Uniform;
        csk::PhotonMap const m = cpu_map(dev, w, csk::Radius::knn(8, 0.1f), timed);
        PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
        std::vector<Query> qs(nq);
        for (uint32_t i = 0; i < nq; ++i)
            qs[i] = {qr[i].x, u[i], qr[i].r, timed ? qr[i].time : -1.0f};
        CpuPicks const want = cpu_picks(m, qs, credit, live, k, cells);
        std::size_t big = 0, full = 0; // cells past 2^32, and saturated ones
        for (uint64_t const c : want.credits) {
            big += c > 0xffffffffu && c < ~uint64_t{0};
            full += c == ~uint64_t{0};
        }
        EXPECT_GT(big, 10u);
        EXPECT_GT(full, 0u);
        std::size_t picked = 0;
        for (Picked const& p : want.picks)
            picked += bool(p);
        EXPECT_GE(picked, 100u); // a clipped query holds 0.3 deposits on average
        csk::GpuPickDesc d;
        d.kernel = timed ? CSK_KERNEL_CONE : CSK_KERNEL_UNIFORM;
        d.energy = kFluxEnergy;
        d.u = du.get();
        d.guide_offset = offsetof(RgbPhoton, guide);
        d.count = dcount.get();
        PickOut const untouched{0xDEADBEEFu, -1.0f};
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "timed " << timed << " accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.upload(m));
            if (accel != CSK_GPU_ACCEL_NONE)
                last = g;
            // Credited; without credit weights; with them but no guide.
            for (int mode = 0; mode < 3; ++mode) {
                SCOPED_TRACE(testing::Message() << "mode " << mode);
                DeviceArray<PickOut> const out(std::vector<PickOut>(nq, untouched));
                d.index = &out.get()->index;
                d.scale = &out.get()->scale;
                d.index_stride = d.scale_stride = sizeof(PickOut);
                d.credit = mode == 1 ? nullptr : dc.get();
                ASSERT_TRUE(g.pick(strided(dq.get(), nq, timed), d, mode == 2 ? nullptr : &gg));
                std::vector<PickOut> const got = download(out.get(), nq);
                for (uint32_t i = 0; i < nq; ++i) {
                    if (i >= live) {
                        EXPECT_EQ(got[i], untouched) << i;
                        continue;
                    }
                    Picked const& p = want.picks[i];
                    if (accel == CSK_GPU_ACCEL_NONE || !p) {
                        EXPECT_EQ(got[i], (PickOut{p.index, p.scale})) << i;
                        continue;
                    }
                    std::vector<uint32_t> const& could = want.could[i];
                    ASSERT_NE(std::find(could.begin(), could.end(), got[i].index), could.end())
                        << i;
                    float const sum = p.scale * flux_energy(v[p.index]);
                    EXPECT_NEAR(got[i].scale * flux_energy(v[got[i].index]), sum, 1e-5f * sum) << i;
                }
                EXPECT_EQ(download(gg.feedback().surface, cells),
                          mode ? std::vector<uint64_t>(cells, 0) : want.credits);
                ASSERT_TRUE(gg.discard());
            }
        }
    }
    std::thread([&] {
        last = {};
        EXPECT_EQ(current(), nullptr);
    }).join();
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Refused, changing nothing: null queries or desc; a guide of another device; a short desc, an
// unknown kernel, energy channels not 1 to 4, null or misaligned arrays; energy or a credited
// guide cell beyond the record or between its floats; an OptiX map whose geometry flags skip
// its any-hit or may call it twice, and a PerQuery one, which has no structure. An empty map picks
// none, under every accel; no queries, nothing.
TEST(GpuPicks, RefuseWhatTheyCannotPick) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    csk::PhotonMap const m = cpu_map(dev, deposits(500), csk::Radius::deposited());
    uint32_t const nq = 100;
    DeviceArray<QueryRecord> const dq(query_records(nq));
    csk::GpuQueries const q = strided(dq.get(), nq, false);
    DeviceArray<float> const du(std::vector<float>(nq, 0.5f));
    PickOut const untouched{0xDEADBEEFu, -1.0f};
    DeviceArray<PickOut> const out(std::vector<PickOut>(nq, untouched));
    csk::GpuPickDesc d;
    d.energy = kFluxEnergy;
    d.u = du.get();
    d.index = &out.get()->index;
    d.scale = &out.get()->scale;
    d.index_stride = d.scale_stride = sizeof(PickOut);
    d.credit = du.get();
    d.guide_offset = offsetof(RgbPhoton, guide);
    csk::Guide const cpu_guide = pairs_guide(dev);
    csk::Guide gg(gd), elsewhere_guide(other);
    ASSERT_TRUE(gg.upload(cpu_guide, CSK_GPU_GUIDE_FEEDBACK));
    ASSERT_TRUE(elsewhere_guide.upload(cpu_guide, CSK_GPU_GUIDE_FEEDBACK));
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(g.upload(m));
    auto const refused = [&](csk::PhotonMap const& map, CSKGpuQueries const* qs,
                             CSKGpuPickDesc const* desc, CSKGuide guide, CSKError code) {
        EXPECT_FALSE(cskPhotonMapPick(map.get(), qs, desc, guide));
        EXPECT_EQ(gd.error(), code);
        EXPECT_EQ(download(out.get(), nq), std::vector<PickOut>(nq, untouched));
    };
    refused(g, nullptr, &d, gg.get(), CSK_ERROR_INVALID_ARGUMENT);
    refused(g, &q, nullptr, gg.get(), CSK_ERROR_INVALID_ARGUMENT);
    refused(g, &q, &d, elsewhere_guide.get(), CSK_ERROR_INVALID_ARGUMENT);
    refused(g, &q, &d, cpu_guide.get(), CSK_ERROR_INVALID_ARGUMENT);
    for (int k = 0; k < 11; ++k) {
        csk::GpuPickDesc bad = d;
        if (k == 0)
            bad.size = sizeof(CSKGpuPickDesc) - 1;
        else if (k == 1)
            std::memset(&bad.kernel, 7, 1); // as a C host may pass it
        else if (k == 2)
            bad.energy.channels = 0;
        else if (k == 3)
            bad.energy.channels = 5;
        else if (k == 4)
            bad.u = nullptr;
        else if (k == 5)
            bad.index = nullptr;
        else if (k == 6)
            bad.scale = reinterpret_cast<float*>(reinterpret_cast<char*>(bad.scale) + 2);
        else if (k == 7)
            bad.u_stride = 6;
        else if (k == 8)
            bad.energy.offset = sizeof(RgbPhoton) - 8; // its last two floats and one past
        else if (k == 9)
            bad.energy.offset = 2;
        else
            bad.guide_offset = sizeof(RgbPhoton);
        SCOPED_TRACE(testing::Message() << "desc " << k);
        refused(g, &q, &bad, gg.get(), CSK_ERROR_INVALID_ARGUMENT);
    }
    for (unsigned flags : {unsigned{OPTIX_GEOMETRY_FLAG_NONE},
                           unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT |
                                    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}}) {
        csk::PhotonMapDesc md = with(CSK_GPU_ACCEL_IAS);
        md.gpu.geometry_flags = flags;
        csk::PhotonMap f(gd, md);
        ASSERT_TRUE(f.upload(m));
        refused(f, &q, &d, gg.get(), CSK_ERROR_UNSUPPORTED);
    }
    csk::PhotonMap per_query(gd, with(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(per_query.upload(cpu_map(dev, deposits(500), csk::Radius::per_query())));
    refused(per_query, &q, &d, gg.get(), CSK_ERROR_UNSUPPORTED);

    csk::GpuQueries none = q;
    none.count = 0;
    EXPECT_TRUE(g.pick(none, d, &gg));
    EXPECT_EQ(download(out.get(), nq), std::vector<PickOut>(nq, untouched));
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMap empty(gd, with(accel));
        EXPECT_TRUE(empty.pick(q, d, &gg));
        EXPECT_EQ(download(out.get(), nq), std::vector<PickOut>(nq, PickOut{kNone, 0.0f}));
    }
    std::vector<uint64_t> const credits = download(gg.feedback().surface, gg.feedback().n);
    EXPECT_EQ(credits, std::vector<uint64_t>(credits.size(), 0));
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A PerQuery map's lookups at an r that is not finite and > 0 (0, -1, NaN, inf) return at once on
// the device too: in a kernel over its NONE view, csk::gather and csk::pick with seen call no
// accept or weight and find nothing, and so do a find and a pick; at a finite r > 0 the kernel's
// calls are the CPU's, and seen's none. A pick that credits a guide is refused
// (CSK_ERROR_UNSUPPORTED), changing nothing, as the deposits have no radius of their own, in an
// empty PerQuery map too; with credit weights but no guide it credits nothing, and runs.
TEST(GpuPicks, PerQueryNeedsAFiniteRadius) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const nq = 200;
    csk::PhotonMap const m = cpu_map(dev, deposits(2000), csk::Radius::per_query());
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(g.upload(m));
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>(), gv = g.view<RgbPhoton>();
    ASSERT_TRUE(v.per_query && gv.per_query);
    csk::PhotonMap empty(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(empty.upload(cpu_map(dev, 0u, csk::Radius::per_query())));
    DeviceArray<float> const du(std::vector<float>(nq, 0.5f));
    csk::Guide const cpu_guide = pairs_guide(dev);
    csk::Guide gg(gd);
    ASSERT_TRUE(gg.upload(cpu_guide, CSK_GPU_GUIDE_FEEDBACK));
    csk::GpuPairs p(gd);
    for (float const r : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), 0.1f}) {
        SCOPED_TRACE(testing::Message() << "r " << r);
        std::vector<QueryRecord> qr = query_records(nq);
        std::vector<Query> qs(nq);
        LookupCalls want{};
        for (uint32_t i = 0; i < nq; ++i) {
            qr[i].r = r;
            qs[i] = {qr[i].x, 0.5f, r, -1.0f};
            auto const accept = [&](uint32_t) {
                ++want.accept;
                return true;
            };
            gather(v, qs[i], Kernel::Uniform, [&](uint32_t, float) { ++want.found; }, accept);
            want.picked += bool(pick(
                v, qs[i], Kernel::Uniform,
                [&](uint32_t) {
                    ++want.weight;
                    return 1.0f;
                },
                accept, [&](uint32_t, float) { ++want.seen; }));
        }
        if (r == 0.1f) { // about 8 deposits a query
            EXPECT_GT(want.found, nq);
            EXPECT_GT(want.picked, nq / 2);
        } else {
            EXPECT_EQ(want.accept + want.weight + want.found + want.picked, 0u);
        }
        EXPECT_EQ(want.seen, 0u);
        DeviceArray<Query> const dqs(qs);
        DeviceArray<LookupCalls> const calls(1);
        queue_counted_lookups(gv, dqs.get(), nq, calls.get(), nullptr);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        LookupCalls const got = download(calls.get(), 1)[0];
        EXPECT_EQ(got.accept, want.accept);
        EXPECT_EQ(got.weight, want.weight);
        EXPECT_EQ(got.seen, 0u);
        EXPECT_EQ(got.found, want.found);
        EXPECT_EQ(got.picked, want.picked);

        DeviceArray<QueryRecord> const dq(qr);
        csk::GpuQueries const q = strided(dq.get(), nq, false);
        Found const f = find(g, q, p);
        ASSERT_TRUE(f.ok);
        EXPECT_EQ(f.pairs.size(), want.found);
        DeviceArray<PickOut> const out(nq);
        csk::GpuPickDesc d;
        d.energy = kFluxEnergy;
        d.u = du.get();
        d.index = &out.get()->index;
        d.scale = &out.get()->scale;
        d.index_stride = d.scale_stride = sizeof(PickOut);
        ASSERT_TRUE(g.pick(q, d));
        std::vector<PickOut> const picks = download(out.get(), nq);
        EXPECT_EQ(
            static_cast<unsigned>(std::count_if(picks.begin(), picks.end(),
                                                [](PickOut const& k) { return k.index != kNone; })),
            want.picked);
        ASSERT_EQ(cudaMemset(out.get(), 0x7F, nq * sizeof(PickOut)), cudaSuccess); // no NaN
        std::vector<PickOut> const unset = download(out.get(), nq);
        d.credit = du.get();
        d.guide_offset = offsetof(RgbPhoton, guide);
        EXPECT_FALSE(g.pick(q, d, &gg));
        EXPECT_EQ(gd.error(), CSK_ERROR_UNSUPPORTED);
        EXPECT_FALSE(empty.pick(q, d, &gg));
        EXPECT_EQ(gd.error(), CSK_ERROR_UNSUPPORTED);
        EXPECT_EQ(download(out.get(), nq), unset);
        ASSERT_TRUE(g.pick(q, d));
        EXPECT_EQ(download(out.get(), nq), picks);
    }
    std::vector<uint64_t> const credits = download(gg.feedback().surface, gg.feedback().n);
    EXPECT_EQ(credits, std::vector<uint64_t>(credits.size(), 0));
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Two threads pick in one fresh GAS map, each with its own count and an output array a round, so
// a launch given the other's params leaves a round unwritten or writes past its count.
TEST(GpuPicks, OverlapInOneMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(g.upload(cpu_map(dev, deposits(500), csk::Radius::deposited())));
    uint32_t const nq = 100, rounds = 100;
    DeviceArray<QueryRecord> const dq(query_records(nq));
    DeviceArray<float> const du(std::vector<float>(nq, 0.5f));
    PickOut const untouched{0xDEADBEEFu, -1.0f};
    auto const run = [&](uint32_t n) {
        DeviceArray<PickOut> const out(std::vector<PickOut>(rounds * nq, untouched));
        csk::GpuPickDesc d;
        d.energy = kFluxEnergy;
        d.u = du.get();
        d.index_stride = d.scale_stride = sizeof(PickOut);
        for (uint32_t r = 0; r < rounds; ++r) {
            d.index = &out.get()[r * nq].index;
            d.scale = &out.get()[r * nq].scale;
            EXPECT_TRUE(g.pick(strided(dq.get(), n, false), d));
        }
        std::vector<PickOut> const got = download(out.get(), rounds * nq);
        uint32_t wrong = 0;
        for (uint32_t i = 0; i < rounds * nq; ++i)
            wrong += (got[i].index == untouched.index) != (i % nq >= n);
        EXPECT_EQ(wrong, 0u) << n;
    };
    std::thread a(run, 60u);
    run(nq);
    a.join();
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
}

// SpectralLookups (spectral.h) in a plain CUDA kernel over a NONE map, the kd walk's gathers, picks
// and credits and gather_ray's: Spectrum<3> records give Vec3f's bits, and Spectrum<4> ones in
// their first three samples where the fourth weighs nothing. All but gather_ray's sums are the
// CPU's bitwise (gpu_spectral.cu compiles without fused multiply-adds); those, through HgMedium's
// expf, which on the device is not the host's, to 1e-5.
TEST(GpuSpectral, LookupsInAKernelGiveRgbsBits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    SpectralInputs const in(2000, 1000);
    uint32_t const nq = static_cast<uint32_t>(in.queries.size()),
                   n = static_cast<uint32_t>(in.deposits.size());
    DeviceArray<Query> const dq(in.queries);
    DeviceArray<RayQuery> const dr(in.rays);
    // The CPU's outputs and the kernel's over records R.
    auto const run = [&](auto record) {
        using R = decltype(record);
        using S = decltype(R::flux);
        csk::PhotonMap const m = spectral_map<R>(dev, in);
        csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_NONE));
        EXPECT_TRUE(g.upload(m));
        DeviceArray<S> const gathered(nq), along(nq);
        DeviceArray<Picked> const picked(2 * nq);
        DeviceArray<uint64_t> const credits(n);
        queue_lookups(SpectralLookups<R>{g.view<R>(),
                                         spectral_luminance<S>(),
                                         spectral_medium<S>(),
                                         {credits.get(), nullptr, n},
                                         dq.get(),
                                         dr.get(),
                                         gathered.get(),
                                         picked.get(),
                                         along.get()},
                      nq, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::pair{host_lookups(m.view<R>(), in),
                         SpectralOutputs(gathered.download(), picked.download(), along.download(),
                                         credits.download())};
    };
    auto const [cpu, rgb] = run(RgbPhoton{});
    EXPECT_EQ(rgb.gathered, cpu.gathered);
    EXPECT_EQ(rgb.picked, cpu.picked);
    EXPECT_EQ(rgb.credits, cpu.credits);
    ASSERT_EQ(rgb.along.size(), cpu.along.size());
    for (std::size_t i = 0; i < rgb.along.size(); ++i) {
        float a, b;
        std::memcpy(&a, &rgb.along[i], sizeof a);
        std::memcpy(&b, &cpu.along[i], sizeof b);
        EXPECT_NEAR(a, b, 1e-5f * b) << i;
    }
    for (auto const& [c, g] : {run(SpectralPassPhoton<3>{}), run(SpectralPassPhoton<4>{})}) {
        EXPECT_TRUE(c == cpu);
        EXPECT_TRUE(g == rgb);
    }
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// cskPhotonMapPick's energy (CSKRecordEnergy) reads a Spectrum's samples as a Vec3f's channels:
// over SpectralPassPhoton<3> records, and <4> with the fourth weighing nothing, the kd walk gives
// RgbPhoton's picks bitwise and every accel its credits; OptiX's any-hit order is its own, so its
// picks agree in scale x energy, to 1e-5. Over SpectralPhoton<4>, its four samples weighed alike,
// the kd walk picks as the CPU does under FluxLuminance's.
TEST(GpuSpectral, PicksTakeSpectralRecords) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    SpectralInputs const in(1000, 500);
    uint32_t const nq = static_cast<uint32_t>(in.queries.size());
    std::vector<QueryRecord> qr;
    std::vector<float> u, credit;
    for (Query const& q : in.queries) {
        qr.push_back({q.x, q.r, q.time, 0});
        u.push_back(q.u);
        credit.push_back(0.5f + q.u);
    }
    DeviceArray<QueryRecord> const dq(qr);
    DeviceArray<float> const du(u), dc(credit);
    csk::Guide gg(gd);
    ASSERT_TRUE(gg.upload(pairs_guide(dev), CSK_GPU_GUIDE_FEEDBACK));
    uint32_t const cells = gg.feedback().n;
    ASSERT_GE(cells, in.deposits.size());
    // Records R's picks and credits, the first `channels` floats of their flux weighed by w.
    auto const picks = [&](auto record, CSKGpuAccel accel, uint32_t channels, float const(&w)[4]) {
        using R = decltype(record);
        csk::PhotonMap g(gd, with(accel));
        EXPECT_TRUE(g.upload(spectral_map<R>(dev, in)));
        DeviceArray<PickOut> const out(nq);
        csk::GpuPickDesc d;
        d.energy = {offsetof(R, flux), channels, {w[0], w[1], w[2], w[3]}};
        d.u = du.get();
        d.index = &out.get()->index;
        d.scale = &out.get()->scale;
        d.index_stride = d.scale_stride = sizeof(PickOut);
        d.credit = dc.get();
        d.guide_offset = offsetof(R, guide);
        EXPECT_TRUE(g.pick(strided(dq.get(), nq, true), d, &gg));
        std::vector<uint64_t> const credits = download(gg.feedback().surface, cells);
        EXPECT_TRUE(gg.discard());
        return std::pair{out.download(), credits};
    };
    float const rec709[4] = {0.2126f, 0.7152f, 0.0722f, 0.0f};
    csk::PhotonMap const m = spectral_map<RgbPhoton>(dev, in);
    PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
    Luminance const lum{{rec709[0], rec709[1], rec709[2]}};
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        auto const [rgb, rgb_credits] = picks(RgbPhoton{}, accel, 3, rec709);
        EXPECT_GT(std::count_if(rgb.begin(), rgb.end(),
                                [](PickOut const& p) { return p.index != kNone; }),
                  100);
        for (auto const& [got, credits] : {picks(SpectralPassPhoton<3>{}, accel, 3, rec709),
                                           picks(SpectralPassPhoton<4>{}, accel, 4, rec709)}) {
            EXPECT_EQ(credits, rgb_credits);
            if (accel == CSK_GPU_ACCEL_NONE) {
                EXPECT_EQ(got, rgb);
                continue;
            }
            for (uint32_t i = 0; i < nq; ++i) {
                ASSERT_EQ(got[i].index == kNone, rgb[i].index == kNone) << i;
                if (rgb[i].index == kNone)
                    continue;
                float const sum = rgb[i].scale * lum(v[rgb[i].index].flux);
                EXPECT_NEAR(got[i].scale * lum(v[got[i].index].flux), sum, 1e-5f * sum) << i;
            }
        }
    }
    csk::PhotonMap const own = spectral_map<SpectralPhoton<4>>(dev, in);
    PhotonMapView<SpectralPhoton<4>> const ov = own.view<SpectralPhoton<4>>();
    FluxLuminance<SpectralPhoton<4>> const mean{ov, {Spectrum<4>(0.25f)}};
    std::vector<PickOut> const got =
        picks(SpectralPhoton<4>{}, CSK_GPU_ACCEL_NONE, 4, {0.25f, 0.25f, 0.25f, 0.25f}).first;
    for (uint32_t i = 0; i < nq; ++i) {
        Picked const p = pick(ov, in.queries[i], Kernel::Uniform, mean);
        EXPECT_EQ(got[i], (PickOut{p.index, p.scale})) << i;
    }
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// What work() gives where it is documented in order: each store (cskPhotonDepositsCompact), each
// download, as the CPU map it builds, and the credits' sums.
struct Work {
    std::vector<unsigned char> stores, maps;
    std::vector<uint64_t> sums;
};

// 50 rounds on a GPU device, stream and objects of their own: n deposits stored and compacted, a
// build over the store, its download built on the CPU and uploaded (a new generation, so it
// copies), and credits, weighted by n, collected.
Work work(OptixDeviceContext optix, uint32_t n) {
    Stream s;
    csk::GpuDeviceDesc gdd;
    gdd.stream = s.s;
    gdd.optix_context = optix;
    gdd.memory_budget = 0;
    csk::Device const gd(gdd);
    csk::Device const cpu(csk::DeviceDesc::defaults());
    CSKEmitter const em{7, 0};
    CSKCaster const ca{3, {0.0f, 0.0f, 0.0f}, 0.5f};
    float const prior = 1.0f;
    csk::Guide pairs(cpu);
    EXPECT_TRUE(pairs.build(csk::GuideDesc::pairs(&em, 1, &ca, 1, &prior)));
    uint32_t const cells = pairs.feedback().n;
    std::vector<Credit> c(4 * cells);
    for (uint32_t i = 0; i < c.size(); ++i)
        c[i] = {static_cast<guide::Channel>(i & 1u), i % cells,
                0.25f * static_cast<float>((i + n) % 7)};
    DeviceArray<Stored> const stored(deposits(n));
    DeviceArray<Credit> const credited(c);
    csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n));
    csk::PhotonMap g(gd);
    csk::Guide gg(gd);
    EXPECT_TRUE(gg.upload(pairs));
    Work w;
    auto const keep = [](std::vector<unsigned char>& to, std::vector<unsigned char> const& b) {
        to.insert(to.end(), b.begin(), b.end());
    };
    for (int round = 0; round < 50; ++round) {
        queue_stores(dep.slots(), stored.get(), n, s.s);
        EXPECT_TRUE(dep.compact(n));
        csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
        EXPECT_EQ(a.count, n);
        keep(w.stores, device_bytes(a.nodes, a.count));
        keep(w.stores, device_bytes(a.records, a.count));
        EXPECT_TRUE(g.build(a, csk::Radius::global(0.05f, 2.0f / 3.0f, 0)));
        csk::PhotonDeposits<RgbPhoton> pass(cpu);
        EXPECT_TRUE(dep.download(pass, 0));
        csk::PhotonMap m(cpu);
        EXPECT_TRUE(m.build(pass, csk::Radius::deposited()));
        EXPECT_TRUE(g.upload(m));
        CSKPhotonMapData d{};
        EXPECT_TRUE(cskPhotonMapGetData(m.get(), &d));
        keep(w.maps, host_bytes(d.nodes, d.count));
        keep(w.maps, host_bytes(static_cast<RgbPhoton const*>(d.records), d.count));
        queue_credits(gg.feedback(), credited.get(), static_cast<uint32_t>(c.size()), s.s);
        EXPECT_TRUE(gg.collect(pairs));
    }
    guide::FeedbackView const f = pairs.feedback();
    w.sums.assign(f.surface, f.surface + f.n);
    w.sums.insert(w.sums.end(), f.beam, f.beam + f.n);
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    return w;
}

} // namespace

// Separate objects may be used from separate threads (causticskit.h's head). Two threads, each with
// a GPU device, stream, OptiX context, objects and inputs of its own on one GPU, give what each
// gives alone where that is documented in order; the inputs differ, so state the objects share
// would show. The structures' bytes are not compared: OptiX documents no build determinism. It
// finds divergence and crashes, not races: TSan builds have no GPU.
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

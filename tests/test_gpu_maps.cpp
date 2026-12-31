// Tests of the GPU photon and beam maps.
// The OptiX function table is defined in test_gpu_device.cpp.
#include <optix_stubs.h>
// Included after OptiX's headers so that GpuDeviceDesc fills in the OptiX function table.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

// An OptiX context on a CUDA device. With `validate`, OptiX validates and its errors are counted.
struct Optix {
    explicit Optix(int device = 0, bool validate = false) {
        EXPECT_EQ(optixInit(), OPTIX_SUCCESS);
        EXPECT_EQ(cudaSetDevice(device), cudaSuccess);
        OptixDeviceContextOptions o{};
        if (validate) {
            o.logCallbackFunction = [](unsigned level, char const* tag, char const* message,
                                       void* e) {
                if (level <= 2) {
                    std::fprintf(stderr, "optix [%u][%s] %s\n", level, tag, message);
                    ++*static_cast<int*>(e);
                }
            };
            o.logCallbackData = &errors;
            o.logCallbackLevel = 4;
            o.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
        }
        EXPECT_EQ(optixDeviceContextCreate(nullptr, &o, &context), OPTIX_SUCCESS);
    }
    ~Optix() { EXPECT_EQ(optixDeviceContextDestroy(context), OPTIX_SUCCESS); }
    Optix(Optix const&) = delete;
    Optix& operator=(Optix const&) = delete;
    OptixDeviceContext context = nullptr;
    int errors = 0;
};

// The host's allocator, plus the number of warnings the device reported and the last one.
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

// A GPU device on an OptiX context (or none). A hook, if given, allocates and receives warnings.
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

// n deposits in the unit cube, or all at one point if !apart. A timed pass keeps their times.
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

// The CPU map of n such deposits. With `gpu`, the Knn radii are found on that device (knn_device).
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

// A CPU map's bytes: photons, records, host bits, times and tree.
std::vector<unsigned char> map_bytes(CSKPhotonMapData const& d) {
    std::vector<unsigned char> b = host_bytes(d.balls, d.count);
    for (std::vector<unsigned char> const& more :
         {host_bytes(static_cast<unsigned char const*>(d.records),
                     std::size_t{d.count} * d.record_bytes),
          host_bytes(d.host_bits, d.count), host_bytes(d.times, d.times ? d.count : 0),
          host_bytes(d.nodes, d.node_count), host_bytes(&d.root, 1)})
        b.insert(b.end(), more.begin(), more.end());
    return b;
}
CSKPhotonMapData data(csk::PhotonMap const& m) {
    CSKPhotonMapData d{};
    EXPECT_TRUE(cskPhotonMapGetData(m.get(), &d));
    return d;
}
std::vector<unsigned char> map_bytes(csk::PhotonMap const& m) {
    return map_bytes(data(m));
}

template <class T> std::vector<unsigned char> device_bytes(T const* p, std::size_t n) {
    std::vector<unsigned char> v(n * sizeof(T));
    EXPECT_EQ(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    return v;
}

// Photons as an IAS or GAS map holds them (optix::Photon): each record, then its header.
std::vector<unsigned char> photon_bytes(std::vector<PhotonHeader> const& headers,
                                        std::vector<RgbPhoton> const& records) {
    std::vector<optix::Photon<RgbPhoton>> v;
    for (std::size_t i = 0; i < headers.size(); ++i)
        v.push_back({records[i], headers[i]});
    return host_bytes(v.data(), v.size());
}
// The same bytes for a CPU map's photons.
std::vector<unsigned char> photon_bytes(PhotonMapView<RgbPhoton> const& v) {
    std::vector<PhotonHeader> h;
    for (uint32_t i = 0; i < v.n; ++i)
        h.push_back(csktest::header_of(v, i));
    return photon_bytes(h, {v.records, v.records + v.n});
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

// What one optixAccelBuild call was passed: the build flags, the number of emitted properties
// and, for a GAS, the geometry flags of its input.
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

// n deposits in the unit cube, every slot stored. record.guide holds the slot index i.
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

std::vector<PhotonHeader> headers_of(std::vector<Stored> const& w) {
    std::vector<PhotonHeader> h;
    for (Stored const& s : w)
        h.push_back({s.d.pos, s.d.radius, {}, s.d.host_bits});
    return h;
}
std::vector<RgbPhoton> records_of(std::vector<Stored> const& w) {
    std::vector<RgbPhoton> r;
    for (Stored const& s : w)
        r.push_back(s.record);
    return r;
}

// The headers with csk_reserved set to non-zero values, which no build reads.
std::vector<PhotonHeader> with_reserved_set(std::vector<PhotonHeader> headers) {
    for (PhotonHeader& h : headers)
        for (uint16_t& r : h.csk_reserved)
            r = 7;
    return headers;
}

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

// A GPU map copied to host memory: the photons in the map's order and the tree, if it has one.
struct OnHost {
    CSKPhotonMapData d;
    std::vector<PhotonBall> balls;
    std::vector<RgbPhoton> records;
    std::vector<uint16_t> host_bits;
    std::vector<PhotonTime> times;
    std::vector<PhotonNode> nodes;

    explicit OnHost(csk::PhotonMap const& g) : d(data(g)) {
        if (d.photons) {
            for (auto const& p : download(g.photons<RgbPhoton>().photons, d.count)) {
                balls.push_back({p.header.pos, p.header.radius});
                records.push_back(p.record);
                host_bits.push_back(p.header.host_bits);
            }
        } else {
            balls = download(reinterpret_cast<PhotonBall const*>(d.balls), d.count);
            records = download(static_cast<RgbPhoton const*>(d.records), d.count);
            host_bits = download(d.host_bits, d.count);
            nodes = download(reinterpret_cast<PhotonNode const*>(d.nodes), d.node_count);
        }
        if (d.times)
            times = download(reinterpret_cast<PhotonTime const*>(d.times), d.count);
        d.balls = reinterpret_cast<CSKPhotonBall const*>(balls.data());
        d.records = records.data();
        d.host_bits = host_bits.data();
        d.times = d.times ? reinterpret_cast<CSKPhotonTime const*>(times.data()) : nullptr;
        d.nodes = reinterpret_cast<CSKPhotonNode const*>(nodes.data());
    }
    PhotonMapView<RgbPhoton> view() const { return csk::detail::view<RgbPhoton>(d); }
};

// Each deposit's radius in the map, indexed by record.guide. Checks every deposit is held once.
std::vector<float> radii(std::vector<Stored> const& w, PhotonMapView<RgbPhoton> const& v) {
    EXPECT_EQ(v.n, w.size());
    std::vector<float> r(w.size(), -1.0f);
    uint32_t bad = 0;
    for (uint32_t j = 0; j < v.n; ++j) {
        uint32_t const i = v[j].guide;
        if (i >= w.size() || r[i] >= 0.0f) {
            ++bad;
            continue;
        }
        bad += std::memcmp(&v.balls[j].pos, &w[i].d.pos, sizeof(Vec3f)) != 0 ||
               v.host_bits(j) != w[i].d.host_bits ||
               std::memcmp(&v[j], &w[i].record, sizeof(RgbPhoton)) != 0;
        r[i] = v.balls[j].radius;
    }
    EXPECT_EQ(bad, 0u);
    return r;
}

// Upper bounds on a tree build's scratch. kTree: bytes per item (a deposit or a beam's piece) for
// the sort's two buffers of codes and two of indices. kCub: CUB's own temporary storage, which
// CUB does not document; at most its merge sort's copy of 2^17 items (12 B each, CUDA 13.4).
constexpr int64_t kTree = 24, kCub = 13 << 17;

// The CPU map of n beams in the unit cube, the same beams whether timed or not.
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

// n untimed beams in the unit cube for device appends. csk_reserved is non-zero: builds zero it.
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

// An upload holds the CPU map's bytes, times and generation: arrays and tree under NONE, records
// and headers interleaved under an IAS or GAS. Sizes vary so that photon memory grows and is
// reused.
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
            PhotonMapView<RgbPhoton> const gv = g[i].view<RgbPhoton>();
            optix::Photons<RgbPhoton> const p = g[i].photons<RgbPhoton>();
            if (accel == CSK_GPU_ACCEL_NONE) {
                ASSERT_EQ(gv.n, n);
                EXPECT_EQ(map_bytes(OnHost(g[i]).d), map_bytes(m));
                EXPECT_EQ(p.n, 0u);
            } else {
                ASSERT_EQ(p.n, n);
                EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(v));
                EXPECT_EQ(p.handle, g[i].handle());
                EXPECT_EQ(gv.n, 0u);
            }
            PhotonTime const* const times = accel == CSK_GPU_ACCEL_NONE ? gv.times : p.times;
            if (v.times) {
                EXPECT_EQ(device_bytes(times, n), host_bytes(v.times, n));
            } else {
                EXPECT_EQ(times, nullptr);
            }
            EXPECT_EQ(g[i].photons<SpectralPhoton<4>>().n, 0u); // another record type: empty
            EXPECT_EQ(g[i].view<SpectralPhoton<4>>().n, 0u);
        }
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// An upload of the generation the GPU map already holds makes no CUDA call, so a pending host
// CUDA error does not fail it. A rebuilt CPU map is uploaded again, reusing the photon memory.
// Clear, and the upload of a cleared CPU map, free the GPU map's memory.
TEST(GpuPhotonMap, SkipsTheGenerationItHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context, &h);
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_IAS));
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
    EXPECT_FALSE(g.upload(m)); // this upload would copy, so it finds the pending error
    EXPECT_EQ(gd.error(), CSK_ERROR_DEVICE);
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(g.generation(), first);
    EXPECT_EQ(g.size(), 500u);
    ASSERT_TRUE(g.upload(m));
    EXPECT_EQ(g.generation(), m.generation());
    EXPECT_EQ(h.allocs - allocs, fresh - 1); // every allocation but the photons'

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

// An upload's peak memory is at most the photons, the boxes and
// max(temp + output, output + compacted) of OptiX's sizes: the build's temp is freed before the
// compacted structure is allocated. Afterwards the device's memory stat is what the map holds.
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
    // The flags of the default build quality, HIGH.
    o.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    o.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{};
    ASSERT_EQ(optixAccelComputeMemoryUsage(optix.context, &o, &in, 1, &s), OPTIX_SUCCESS);
    auto const temp = static_cast<int64_t>(s.tempSizeInBytes),
               output = static_cast<int64_t>(s.outputSizeInBytes);
    int64_t const arrays = int64_t{n} * int64_t{sizeof(PhotonHeader) + sizeof(RgbPhoton)},
                  boxes = int64_t{n} * int64_t{sizeof(OptixAabb)};
    for (CSKGpuAccel accel : {CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_IAS}) {
        Hook h;
        csk::Device const gd = gpu_device(optix.context, &h);
        csk::PhotonMap g(gd, with(accel));
        ASSERT_TRUE(g.upload(m));
        EXPECT_EQ(gd.stat("memory.bytes"), static_cast<double>(h.held));
        int64_t const gas = h.held - arrays; // the GAS and, under an IAS, the IAS too
        if (accel == CSK_GPU_ACCEL_GAS) {
            ASSERT_LT(gas, output) << "not compacted, so this tests nothing";
        }
        int64_t const bound = arrays + boxes + std::max(temp + output + 8, output + gas);
        EXPECT_LE(h.peak, bound) << "temp " << temp << " output " << output << " held " << h.held;
    }
}

// Each allocation of an upload, refused in turn, leaves the map empty with every byte returned,
// and a retry uploads. A refused compacted buffer only warns and leaves the structure
// uncompacted. Also run with every later allocation refused.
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
        // NONE: photons, records, times, host bits, nodes. An accel: photons, copies of records,
        // balls and host bits, times, headers, an IAS's instance, and per build temp, output and
        // (compacting) size word. Persistent refusal: the GAS only warns, then the instance fails.
        int const build = compact ? 3 : 2;
        EXPECT_EQ(refused, accel == CSK_GPU_ACCEL_NONE  ? 5
                           : accel == CSK_GPU_ACCEL_GAS ? 6 + build
                                                        : 7 + 2 * build + (h.persistent && compact))
            << accel << " compact " << compact << " persistent " << h.persistent;
        if (!compact) {
            EXPECT_EQ(refused, allocs);
        }
        g.clear();
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
}

// knn_device: a GPU device finds the Knn radii, and the map is byte for byte the CPU build's.
// It serves up to 64 neighbours in three allocations (two for a one-leaf tree, at most 24
// deposits). If the device fails, the map's device warns once and the CPU finds the radii.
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
        // Expects the CPU's map, `taken` device allocations, one warning of code `warned` (none
        // for CSK_ERROR_NONE) and CUDA's error left as `pending`.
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
                        expect_same(n, csk::Radius::knn(knn, cap), timed,
                                    n && knn <= 64 ? 2 + (n > 24) : 0);
                    }
        for (uint32_t n : {9u, 3000u}) {
            SCOPED_TRACE(testing::Message() << n << " at one point");
            expect_same(n, csk::Radius::knn(), false, 2 + (n > 24), CSK_ERROR_NONE, cudaSuccess,
                        false);
        }
        for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 0),
                                     csk::Radius::deposited(), csk::Radius::per_query()})
            expect_same(3000, r, false, 0);
        for (int k = 1; k <= 3; ++k)
            for (bool persistent : {false, true}) {
                SCOPED_TRACE(testing::Message() << "allocation " << k << " refused");
                h.refuse = k;
                h.persistent = persistent;
                expect_same(3000, csk::Radius::knn(), false, k - 1, CSK_ERROR_OUT_OF_MEMORY);
                EXPECT_NE(host.warning.find("refused"), std::string::npos) << host.warning;
                h.refuse = 0;
            }
        ASSERT_TRUE(gd.set_memory_budget(3000 * sizeof(PhotonBall)));
        expect_same(3000, csk::Radius::knn(), false, 1, CSK_ERROR_OUT_OF_MEMORY);
        ASSERT_TRUE(gd.set_memory_budget(0));
        expect_same(3000, csk::Radius::knn(), false, 3);

        ASSERT_TRUE(host_error());
        expect_same(3000, csk::Radius::knn(), false, 0, CSK_ERROR_DEVICE,
                    cudaErrorMemoryAllocation);
        EXPECT_NE(host.warning.find("pending"), std::string::npos) << host.warning;
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
}

// A CPU map keeps its knn_device alive, and a run_passes build also finds the radii on it.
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
    EXPECT_EQ(h.allocs, 3);
    EXPECT_TRUE(used == map_bytes(cpu_map(dev, w, csk::Radius::knn())));
}

// A PerQuery map takes its radii from the queries, so it uploads without an OptiX structure.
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

// The builds pass OptiX the desc's geometry flags (REQUIRE_SINGLE_ANYHIT_CALL by default), build
// quality and compaction, as seen through the host's function table.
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
            if (q != CSK_BUILD_QUALITY_HIGH) // HIGH is the default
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

// A map refuses a bad desc: an accel on a device without OptiX, an IAS's SBT offset or
// visibility mask beyond OptiX's limits, an unknown accel or build quality, a desc size of 0.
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
        // The instance's fields are checked only for an IAS.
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
    // Embree's REFIT (3) is refused under any accel.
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

// One CPU map uploads to GPU devices on two CUDA devices, each called while the other's context
// is current; every call leaves that context current. Each copy holds the CPU map's bytes on its
// own GPU, and a refusal, the memory held and a clear affect only their own device.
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
        gm[i] = csk::PhotonMap(g[i], with(CSK_GPU_ACCEL_GAS));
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
        EXPECT_EQ(device_bytes(gv.photons, v.n), photon_bytes(v));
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
    gm[1] = csk::PhotonMap();
    EXPECT_EQ(current(), primary[0]);
    EXPECT_EQ(g[1].stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// The radius policies of the device builds below: Knn, Global and Deposited.
csk::Radius const kPolicies[] = {csk::Radius::knn(8, 0.1f), csk::Radius::global(0.05f, 0.5f, 0),
                                 csk::Radius::deposited()};

} // namespace

// xpu: a download is byte for byte the CPU build of the GPU map's deposits, at the GPU map's
// generation, so uploading it back and downloading again make no CUDA call. A failed download
// leaves the CPU map empty, and an empty GPU map downloads as an empty CPU map.
TEST(GpuPhotonMap, DownloadsAsTheCpuBuildsIt) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1500;
    std::vector<Stored> const w = deposits(n);
    DeviceArray<PhotonHeader> const dh(headers_of(w));
    DeviceArray<RgbPhoton> const dr(records_of(w));
    csk::PhotonArrays<RgbPhoton> const a{dh.get(), dr.get(), nullptr, n};
    for (csk::Radius const& r : kPolicies) {
        csk::PhotonMap const want = cpu_map(dev, w, r);
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "policy " << r.desc.policy << " accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.build(a, r));
            csk::PhotonMap c(dev);
            ASSERT_TRUE(g.download(c));
            EXPECT_EQ(c.generation(), g.generation());
            ASSERT_EQ(c.size(), n);
            EXPECT_EQ(map_bytes(c), map_bytes(want));
            csktest::expect_tree(data(c));
            if (accel == CSK_GPU_ACCEL_NONE) {
                EXPECT_EQ(map_bytes(OnHost(g).d), map_bytes(want));
            }
            ASSERT_TRUE(host_error()); // neither call below makes a CUDA call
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

// xpu: a copy from a GPU map of another device downloads as the other map does, under every
// accel on either side. A copy under an accel has no tree, and a second copy makes no CUDA call.
// A failure on the other device leaves both maps as they were.
TEST(GpuPhotonMap, CopiesAnotherGpusMap) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const here = gpu_device(optix.context);
    csk::Device there = gpu_device(optix.context);
    uint32_t const n = 1200;
    std::vector<Stored> const w = deposits(n);
    DeviceArray<PhotonHeader> const dh(headers_of(w));
    DeviceArray<RgbPhoton> const dr(records_of(w));
    csk::PhotonArrays<RgbPhoton> const a{dh.get(), dr.get(), nullptr, n};
    for (csk::Radius const& r : kPolicies)
        for (CSKGpuAccel from_accel : kAccels) {
            csk::PhotonMap from(there, with(from_accel));
            ASSERT_TRUE(from.build(a, r));
            csk::PhotonMap want(dev);
            ASSERT_TRUE(from.download(want));
            for (CSKGpuAccel accel : kAccels) {
                SCOPED_TRACE(testing::Message() << "policy " << r.desc.policy << " from "
                                                << from_accel << " to " << accel);
                csk::PhotonMap g(here, with(accel));
                ASSERT_TRUE(g.copy_from(from));
                EXPECT_EQ(g.generation(), from.generation());
                EXPECT_EQ(g.size(), n);
                EXPECT_EQ(g.handle() != 0, accel != CSK_GPU_ACCEL_NONE);
                EXPECT_EQ(data(g).root.lo[0] > data(g).root.hi[0], accel != CSK_GPU_ACCEL_NONE);
                csk::PhotonMap c(dev);
                ASSERT_TRUE(g.download(c));
                EXPECT_EQ(map_bytes(c), map_bytes(want));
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
    g = csk::PhotonMap(here, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(g.copy_from(knn));
    ASSERT_TRUE(there.set_memory_budget(static_cast<int64_t>(there.stat("memory.bytes")) + 1));
    EXPECT_FALSE(g.copy_from(global)); // the other device has no budget to build the source's tree
    EXPECT_EQ(here.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(g.generation(), knn.generation());
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(global.size(), n);
    ASSERT_TRUE(there.set_memory_budget(0));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// xpu across two GPUs: a map uploaded to each is copied to the other, where the copy's photons
// are on the other CUDA device, and both copies download as the CPU map.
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
                          : static_cast<void const*>(copied[i].view<RgbPhoton>().balls);
        ASSERT_EQ(cudaPointerGetAttributes(&at, p), cudaSuccess);
        EXPECT_EQ(at.device, i);
        csk::PhotonMap c(dev);
        ASSERT_TRUE(copied[i].download(c));
        EXPECT_EQ(map_bytes(c), map_bytes(m));
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A build on the device over a host's own arrays leaves them unchanged and sets each radius by
// the policy (Global: csk::radius::global bit for bit; Deposited: the deposit's own, +inf kept),
// zeroing the reserved fields. Each refused build leaves the map empty.
TEST(GpuPhotonMap, BuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    float const inf = std::numeric_limits<float>::infinity(),
                nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Stored> w = deposits(n);
    for (uint32_t i = 0; i < 3; ++i)
        w[i].d.radius = inf;
    std::vector<PhotonHeader> const plain = headers_of(w);
    std::vector<PhotonHeader> const headers = with_reserved_set(plain);
    std::vector<RgbPhoton> const records = records_of(w);
    DeviceArray<PhotonHeader> const dh(headers);
    DeviceArray<RgbPhoton> const dr(records);
    using Arrays = csk::PhotonArrays<RgbPhoton>;
    Arrays const a{dh.get(), dr.get(), nullptr, n};
    csk::PhotonMap const cpu = cpu_map(dev, 10, csk::Radius::deposited());
    float const global = csk::radius::global(0.05f, 2.0f / 3.0f, 5, 2);
    uint32_t last = 0;
    for (bool const deposited : {false, true}) {
        csk::Radius const r =
            deposited ? csk::Radius::deposited() : csk::Radius::global(0.05f, 2.0f / 3.0f, 5);
        std::vector<PhotonHeader> want = plain;
        if (!deposited)
            for (PhotonHeader& h : want)
                h.radius = global;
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
                EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(want, records));
            }
            EXPECT_EQ(d.times, nullptr);
            EXPECT_EQ(device_bytes(dh.get(), n), host_bytes(headers.data(), n));
            ASSERT_TRUE(g.upload(cpu));
            EXPECT_EQ(g.size(), 10u);
        }
    }

    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_IAS));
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
    refused({dh.get(), dr.get(), times.get(), n}, csk::Radius::deposited(), CSK_ERROR_UNSUPPORTED,
            "Knn policy only");
    for (int k = 0; k < 4; ++k) {
        std::vector<PhotonTime> b = t;
        (k % 2 ? b[n / 3].t : b[n / 3].h) = k < 2 ? nan : inf;
        DeviceArray<PhotonTime> const db(b);
        refused({dh.get(), dr.get(), db.get(), n}, csk::Radius::knn(8, 0.1f),
                CSK_ERROR_INVALID_ARGUMENT, "time");
    }
    refused(a, csk::Radius::global(0.0f, 2.0f / 3.0f, 0), CSK_ERROR_INVALID_ARGUMENT);
    refused({nullptr, dr.get(), nullptr, n}, csk::Radius::deposited(), CSK_ERROR_INVALID_ARGUMENT);
    // More than 2^27 deposits are refused before the arrays are read.
    Arrays const huge{dh.get(), dr.get(), nullptr, (1u << 27) + 1};
    refused(huge, csk::Radius::knn(8, 0.1f), CSK_ERROR_CAPACITY, "2^27");
    csk::PhotonMap none(gd, with(CSK_GPU_ACCEL_NONE));
    EXPECT_FALSE(none.build(huge, csk::Radius::deposited()));
    std::string message;
    EXPECT_EQ(gd.error(&message), CSK_ERROR_CAPACITY);
    EXPECT_NE(message.find("2^27"), std::string::npos) << message;
    for (float const bad : {nan, -1.0f, -0.0f}) {
        std::vector<PhotonHeader> b = headers;
        b[n / 2].radius = bad;
        DeviceArray<PhotonHeader> const db(b);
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
        std::vector<PhotonHeader> b = headers;
        b[n - 1].pos.y = bad;
        DeviceArray<PhotonHeader> const db(b);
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

// How deposits are spread. Apart: in the unit cube. Lattice: on 4^3 points, so positions tie.
// Point: all at one point. Few: 100 at one point, whose ties do not slow lookups (tree.h, slows).
// Stray: one deposit 10^30 away. Clump: 100 deposits 10^7 away. The ties of both slow lookups.
enum class Spread { Apart, Lattice, Point, Few, Stray, Clump };

// Expects a device build under `accel` of n deposits, spread as given, to be byte for byte the
// CPU build, with the host's arrays unchanged. Under NONE the device then holds only the map.
void expect_the_cpus(csk::Device const& dev, csk::Device const& gd, Refuser& h, CSKGpuAccel accel,
                     uint32_t n, Spread spread, csk::Radius const& r) {
    SCOPED_TRACE(testing::Message()
                 << "n " << n << " spread " << static_cast<int>(spread) << " policy "
                 << r.desc.policy << " knn " << r.desc.knn << " accel " << accel);
    std::vector<Stored> w = deposits(n);
    for (uint32_t i = 0; i < n; ++i) {
        Vec3f& x = w[i].d.pos;
        if (spread == Spread::Point || (spread == Spread::Few && i < 100))
            x = {0.25f, 0.5f, 0.75f};
        if (spread == Spread::Lattice)
            for (int a = 0; a < 3; ++a)
                x[a] = std::floor(x[a] * 4.0f) / 4.0f;
        if (spread == Spread::Stray && i == n / 2)
            x.x = 1e30f;
        if (spread == Spread::Clump && i < 100)
            x.x += 1e7f;
        w[i].d.host_bits = static_cast<uint16_t>(i);
    }
    std::vector<PhotonHeader> const headers = with_reserved_set(headers_of(w));
    DeviceArray<PhotonHeader> const dh(headers);
    DeviceArray<RgbPhoton> const dr(records_of(w));
    csk::PhotonMap g(gd, with(accel));
    int64_t const before = h.held;
    h.peak = before;
    ASSERT_TRUE(g.build(csk::PhotonArrays<RgbPhoton>{dh.get(), dr.get(), nullptr, n}, r));
    CSKPhotonMapData const d = data(g);
    ASSERT_EQ(d.count, n);
    csk::PhotonMap const cpu = cpu_map(dev, w, r);
    if (accel == CSK_GPU_ACCEL_NONE) {
        int64_t const map = n * int64_t{sizeof(PhotonBall) + sizeof(RgbPhoton) + sizeof(uint16_t)} +
                            d.node_count * int64_t{sizeof(PhotonNode)};
        EXPECT_EQ(h.held - before, map);
        EXPECT_LE(h.peak - before, map + n * kTree + kCub);
        EXPECT_TRUE(map_bytes(OnHost(g).d) == map_bytes(cpu));
    } else {
        ASSERT_EQ(g.photons<RgbPhoton>().n, n);
        EXPECT_EQ(g.handle() != 0, n != 0);
        EXPECT_TRUE(device_bytes(g.photons<RgbPhoton>().photons, n) ==
                    photon_bytes(cpu.view<RgbPhoton>()));
    }
    EXPECT_EQ(device_bytes(dh.get(), n), host_bytes(headers.data(), n));
    if (accel == CSK_GPU_ACCEL_NONE && n) { // over a store, which the device already holds
        csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n));
        DeviceArray<Stored> const st(w);
        queue_stores(dep.slots(), st.get(), n, nullptr);
        ASSERT_TRUE(dep.compact(n));
        int64_t const held = h.held;
        h.peak = held;
        ASSERT_TRUE(g.build(dep, r));
        EXPECT_EQ(g.view<RgbPhoton>().n, n);
        EXPECT_EQ(h.held, held);
        EXPECT_LE(h.peak - held, n * kTree + kCub);
    }
}

// A device build under NONE is the CPU build (expect_the_cpus) for every policy, spread and CUDA
// device, at sizes on both sides of the sort switch (gpu_tree.cu kMergeSort, 2^17).
// It uses no OptiX so that compute-sanitizer can run it (docs/development/testing.md).
TEST(GpuTree, IsTheCpuBuildsOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const dev(csk::DeviceDesc::defaults());
    for (int device = 0; device < cuda_devices(); ++device) {
        Stream const stream(device);
        Refuser h;
        h.dirty = true;
        {
            csk::Device const gd = on(stream, nullptr, &h);
            ASSERT_TRUE(gd);
            for (uint32_t const n : {0u, 1u, 2u, 24u, 25u, 1000u, 3000u, 1u << 17, 200000u})
                for (Spread const s : {Spread::Apart, Spread::Lattice, Spread::Point, Spread::Few,
                                       Spread::Stray, Spread::Clump})
                    for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 5),
                                                 csk::Radius::deposited(), csk::Radius::per_query(),
                                                 csk::Radius::knn(8), csk::Radius::knn(64, 0.02f)})
                        if (s == Spread::Apart || n == 25 || n == 3000 ||
                            (n == 200000 && r.desc.policy != CSK_RADIUS_KNN))
                            expect_the_cpus(dev, gd, h, CSK_GPU_ACCEL_NONE, n, s, r);
            if (device == 0)
                expect_the_cpus(dev, gd, h, CSK_GPU_ACCEL_NONE, 1100000, Spread::Apart,
                                csk::Radius::deposited());
        }
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A device build with Knn radii under an accel holds the photons in the tree's order, as the CPU
// build does (expect_the_cpus).
TEST(GpuPhotonMap, BuildsKnnRadiiOnTheDevice) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    Hook h;
    csk::Device const dev(csk::DeviceDesc::defaults());
    {
        csk::Device const gd = gpu_device(optix.context, &h);
        ASSERT_TRUE(gd);
        for (uint32_t const n : {0u, 1u, 24u, 25u, 3000u, 200000u})
            for (CSKGpuAccel const accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS})
                for (csk::Radius const& r : {csk::Radius::knn(8), csk::Radius::knn(64, 0.02f)})
                    expect_the_cpus(dev, gd, h, accel, n, Spread::Apart, r);
        expect_the_cpus(dev, gd, h, CSK_GPU_ACCEL_IAS, 3000, Spread::Point, csk::Radius::knn());
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Which deposits of a timed wave are timed: all, two in three, the first few, none, or one in five
// of deposits on a lattice, whose distances tie.
enum class Timed { All, Most, Few, None, Lattice };

// The bytes of each deposit's time and radius in a map, indexed by record.guide as in radii().
std::vector<unsigned char> widths(std::vector<Stored> const& w, PhotonMapView<RgbPhoton> const& v) {
    std::vector<float> const r = radii(w, v);
    std::vector<PhotonTime> t(w.size());
    for (uint32_t j = 0; j < v.n; ++j)
        t[v[j].guide] = v.times[j];
    std::vector<unsigned char> b = host_bytes(t.data(), t.size());
    std::vector<unsigned char> const rb = host_bytes(r.data(), r.size());
    b.insert(b.end(), rb.begin(), rb.end());
    return b;
}

// A device build of a timed wave with Knn radii gives each deposit the CPU build's radius and
// time width bit for bit, under each accel and over a store, with most, few or no deposits timed
// and with tied distances. At 200,000 deposits cbrt n exceeds 2 Np (knn.h time_neighbours), and a
// few timed deposits are too few for a width. Under NONE the peak is within the map, the tree's
// scratch (kTree, kCub) and, with timed deposits, 4 B per deposit.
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
            for (Timed const timed : {Timed::Most, Timed::Few, Timed::None, Timed::Lattice})
                for (csk::Radius const& r : {csk::Radius::knn(8), csk::Radius::knn(16, 0.05f)})
                    for (CSKGpuAccel const accel : kAccels) {
                        if (timed == Timed::Lattice && n != 3000)
                            continue;
                        SCOPED_TRACE(testing::Message()
                                     << "n " << n << " timed " << static_cast<int>(timed) << " knn "
                                     << r.desc.knn << " accel " << accel);
                        std::vector<Stored> w = deposits(n);
                        std::mt19937 rng(n + 1);
                        std::uniform_real_distribution<float> u(0.0f, 1.0f);
                        uint32_t n_timed = 0;
                        for (uint32_t i = 0; i < n; ++i) {
                            bool const t = timed == Timed::Most      ? i % 3 != 0
                                           : timed == Timed::Lattice ? i % 5 == 0
                                                                     : timed == Timed::Few && i < 5;
                            if (timed == Timed::Lattice)
                                for (int a = 0; a < 3; ++a)
                                    w[i].d.pos[a] = std::floor(u(rng) * 16.0f) / 16.0f;
                            w[i].t = {u(rng), t ? 0.0f : 1.0f};
                            n_timed += t;
                        }
                        std::vector<PhotonTime> times(n);
                        for (uint32_t i = 0; i < n; ++i)
                            times[i] = w[i].t;
                        DeviceArray<PhotonHeader> const dh(headers_of(w));
                        DeviceArray<RgbPhoton> const dr(records_of(w));
                        DeviceArray<PhotonTime> const dt(times);
                        csk::PhotonMap g(gd, with(accel));
                        int64_t const before = h.held;
                        h.peak = before;
                        ASSERT_TRUE(g.build(
                            csk::PhotonArrays<RgbPhoton>{dh.get(), dr.get(), dt.get(), n}, r));
                        OnHost const got(g);
                        ASSERT_EQ(got.times.size(), n);
                        if (accel == CSK_GPU_ACCEL_NONE) {
                            // The map, then the scratch for the order and the time widths' radii.
                            int64_t const map = n * int64_t{sizeof(PhotonBall) + sizeof(RgbPhoton) +
                                                            sizeof(uint16_t) + sizeof(PhotonTime)} +
                                                got.d.node_count * int64_t{sizeof(PhotonNode)};
                            EXPECT_EQ(h.held - before, map);
                            EXPECT_LE(h.peak - before,
                                      map + n * kTree + kCub +
                                          (n_timed ? n * int64_t{sizeof(float)} : 0));
                        }
                        csk::PhotonMap const cpu = cpu_map(dev, w, r, true);
                        PhotonMapView<RgbPhoton> const v = cpu.view<RgbPhoton>();
                        ASSERT_EQ(v.n, n);
                        EXPECT_EQ(widths(w, got.view()), widths(w, v));
                        if (accel == CSK_GPU_ACCEL_NONE && n == 3000) { // over a store
                            csk::PhotonDeposits<RgbPhoton> dep(gd, gpu_desc(n, true));
                            DeviceArray<Stored> const st(w);
                            queue_stores(dep.slots(), st.get(), n, nullptr);
                            ASSERT_TRUE(dep.compact(n));
                            ASSERT_TRUE(g.build(dep, r));
                            EXPECT_EQ(widths(w, OnHost(g).view()), widths(w, v));
                        }
                    }
    }
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, h.frees);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A build over a store on the map's device copies the deposits and empties the store, which
// keeps its arrays for the next compact. A refused or failed build leaves the store as it was;
// a build over a failed store reports the store's error and empties it.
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
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_IAS));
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

    std::vector<PhotonHeader> const headers = download(a.headers, n);
    std::vector<RgbPhoton> const records = download(a.records, n);
    ASSERT_TRUE(g.build(dep, r));
    optix::Photons<RgbPhoton> const p = g.photons<RgbPhoton>();
    EXPECT_EQ(p.n, n);
    EXPECT_EQ(device_bytes(p.photons, n), photon_bytes(headers, records));
    EXPECT_NE(g.handle(), 0u);
    EXPECT_EQ(dep.arrays().count, 0u);
    ASSERT_TRUE(compact(dep));
    csk::PhotonArrays<RgbPhoton> const again = dep.arrays();
    EXPECT_EQ(again.count, n);
    EXPECT_EQ(again.headers, a.headers);
    EXPECT_EQ(again.records, a.records);
    EXPECT_EQ(photon_bytes(download(again.headers, n), download(again.records, n)),
              device_bytes(p.photons, n));
    // With a host CUDA error pending, either build does nothing and leaves the error pending.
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
    // A map in its tree's order (NONE, or Knn radii) holds every deposit once.
    auto const in_tree_order = [&](csk::PhotonMap const& m) {
        OnHost const got(m);
        ASSERT_EQ(got.d.count, n);
        (void)radii(w, got.view());
        EXPECT_EQ(dep.arrays().count, 0u);
        EXPECT_EQ(dep.arrays().headers, a.headers);
    };
    csk::PhotonMap none(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(none.build(dep, r));
    in_tree_order(none);
    csktest::expect_tree(OnHost(none).d);
    ASSERT_TRUE(compact(dep));
    ASSERT_TRUE(g.build(dep, csk::Radius::knn(8, 0.1f)));
    in_tree_order(g);

    w[n / 2].d.radius = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<Stored> const bad(w);
    ASSERT_TRUE(dep.clear());
    ASSERT_TRUE(compact(dep, bad.get()));
    std::vector<unsigned char> const kept = device_bytes(a.headers, n);
    refused(dep, r, CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(g.generation(), 0u);
    EXPECT_EQ(dep.arrays().count, n);
    EXPECT_EQ(device_bytes(a.headers, n), kept);
    ASSERT_TRUE(g.build(dep, csk::Radius::global(0.05f, 0.5f, 0)));
    EXPECT_EQ(g.size(), n);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// CSKPhotonMapData's layout holds for records of any size or none, built over arrays (records at
// an odd address) or over a store. Under an accel each photon is the record's bytes, then the
// header at the next multiple of 4 B. Under NONE the photons and packed records are two arrays.
TEST(GpuPhotonMap, HoldsRecordsOfAnySizeOrNone) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1000;
    std::vector<PhotonHeader> headers = headers_of(deposits(n));
    for (uint32_t i = 0; i < n; ++i)
        headers[i].host_bits = static_cast<uint16_t>(i);
    std::vector<uint8_t> const stored(n, 1);
    for (CSKGpuAccel const accel : {CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE})
        for (auto const& c :
             {std::pair{6u, false}, {0u, false}, {8u, false}, {6u, true}, {0u, true}}) {
            bool const none = accel == CSK_GPU_ACCEL_NONE;
            uint32_t const rb = c.first;
            bool const sorted = c.second || none;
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
            ASSERT_EQ(cudaMemcpy(v.headers, headers.data(), n * sizeof(PhotonHeader),
                                 cudaMemcpyHostToDevice),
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
            std::size_t const at = (rb + 3) / 4 * 4, rp = none ? rb : at + sizeof(PhotonHeader);
            auto const holds_the_rule = [&] {
                CSKPhotonMapData d{};
                ASSERT_TRUE(cskPhotonMapGetData(g.get(), &d));
                ASSERT_EQ(d.count, n);
                EXPECT_EQ(d.record_bytes, rb);
                std::vector<unsigned char> const rows = device_bytes(
                    static_cast<unsigned char const*>(none ? d.records : d.photons), n * rp);
                std::vector<PhotonBall> balls;
                std::vector<uint16_t> host_bits;
                if (none) {
                    balls = download(reinterpret_cast<PhotonBall const*>(d.balls), n);
                    host_bits = download(d.host_bits, n);
                }
                for (std::size_t j = 0; j < n; ++j) {
                    unsigned char const* const row = rows.data() + j * rp;
                    PhotonHeader photon;
                    if (none) {
                        photon = {balls[j].pos, balls[j].radius, {}, host_bits[j]};
                    } else {
                        std::memcpy(&photon, row + at, sizeof(photon));
                    }
                    std::size_t const i = sorted ? photon.host_bits : j; // the deposit it holds
                    ASSERT_LT(i, n);
                    unsigned char const* const rec = records.data() + i * rb;
                    ASSERT_TRUE(std::equal(rec, rec + rb, row)) << j;
                    ASSERT_EQ(std::memcmp(&photon, &headers[i],
                                          sorted ? sizeof(Vec3f) : sizeof(PhotonHeader)),
                              0)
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

// Each allocation of a device build, refused in turn, fails the build with the map empty, the
// store as it was and every other byte returned, and a retry builds; over arrays and over a
// store, for Global and Knn radii. Compaction is off because its refused buffer only warns.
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
        h.persistent = i / 3 % 2;
        SCOPED_TRACE(testing::Message()
                     << "accel " << accel << " persistent " << h.persistent << " knn " << knn);
        csk::PhotonMap g(gd, with(accel, false));
        auto const empty = [&] {
            EXPECT_EQ(g.size(), 0u);
            EXPECT_EQ(g.generation(), 0u);
            EXPECT_EQ(g.handle(), 0u);
        };
        // The allocations: the flag; for a tree (NONE, or Knn radii) the scratch, nodes, photons
        // and host bits, and under NONE the records; under an accel the interleaved photons and
        // headers. `sites` adds each structure's temp and output and an IAS's instance.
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
                      (none  ? 6
                       : knn ? 7
                             : 3) +
                          sites);
            g.clear();
        }
        EXPECT_EQ(dep.arrays().count, 0u);
        ASSERT_TRUE(compact());
        EXPECT_EQ(dep.arrays().count, n);
    }
    // A timed store's Knn build adds the map's times and the time widths' radii (2 allocations).
    std::vector<Stored> tw = deposits(n);
    for (uint32_t i = 0; i < n; ++i)
        tw[i].t = {static_cast<float>(i) / n, 0.0f};
    DeviceArray<Stored> const timed_stored(tw);
    csk::PhotonDeposits<RgbPhoton> timed(gd, gpu_desc(n, true));
    for (CSKGpuAccel const accel : kAccels)
        for (uint32_t const np : {8u, 40u}) {
            SCOPED_TRACE(testing::Message() << "timed, accel " << accel << " knn " << np);
            bool const none = accel == CSK_GPU_ACCEL_NONE;
            queue_stores(timed.slots(), timed_stored.get(), n, nullptr);
            ASSERT_TRUE(timed.compact(n));
            csk::PhotonMap g(gd, with(accel, false));
            int const sites = none ? 0 : accel == CSK_GPU_ACCEL_GAS ? 2 : 5;
            EXPECT_EQ(each_refusal(
                          h, gd, [&] { return g.build(timed, csk::Radius::knn(np, 0.1f)); },
                          [&] {
                              EXPECT_EQ(g.size(), 0u);
                              EXPECT_EQ(timed.arrays().count, n);
                          }),
                      (none ? 6 : 7) + 2 + sites);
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

// The sorted (query, deposit) pairs the CPU's csk::gather visits; record.guide names a deposit.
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

// Runs a find and returns its batches and sorted pairs, the second word of each mapped by `key`.
// As a host's kernel would, `use` queues work on the device's stream that reads the batch's pairs.
template <class Find, class Key>
Found collect(uint32_t nq, uint32_t n, csk::GpuPairs const& p, Find&& find, Key&& key) {
    // a query visits an item once; 512 MB of pairs at most
    std::size_t const most = (std::min)(std::size_t{nq} * n, std::size_t{1} << 26);
    DeviceArray<uint32_t> const all(2 * most);
    std::vector<std::size_t> ends; // where each batch's pairs end in `all`
    Found f{};
    f.ok = find([&](uint64_t first, uint64_t last) {
        f.batches.emplace_back(first, last);
        csk::PairsView const v = p.view();
        std::size_t const at = ends.empty() ? 0 : ends.back();
        if (at + v.count > most) {
            ADD_FAILURE() << "more pairs than queries times items, or than the copy holds";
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

// A photon find's pairs, each deposit named by record.guide. Also checks records<R>()'s host bits.
Found find(csk::PhotonMap& g, csk::GpuQueries const& q, csk::GpuPairs& p) {
    uint32_t const n = g.size();
    csk::Records<RgbPhoton> const r = g.records<RgbPhoton>();
    std::vector<unsigned char> const records =
        n ? download(r.base, std::size_t{n} * r.stride) : std::vector<unsigned char>{};
    std::vector<unsigned char> const bits =
        n ? download(r.bits, std::size_t{n - 1} * r.bits_stride + sizeof(uint16_t))
          : std::vector<unsigned char>{};
    csk::Records<RgbPhoton> const host{records.data(), bits.data(), r.stride, r.bits_stride};
    return collect(
        q.count, n, p, [&](auto&& use) { return g.find_pairs(q, p, use); },
        [&](uint32_t d) {
            EXPECT_EQ(host.host_bits(d), bits_of(host[d].guide)) << d;
            return host[d].guide;
        });
}

// A beam find's pairs at windows or at points, each beam named by its index.
Found find(csk::BeamMap& g, csk::GpuBeamQueries const& q, csk::GpuPairs& p) {
    return collect(
        q.count, g.size(), p, [&](auto&& use) { return g.find_pairs(q, p, use); },
        [](uint32_t b) { return b; });
}
Found find(csk::BeamMap& g, csk::GpuQueries const& q, csk::GpuPairs& p) {
    return collect(
        q.count, g.size(), p, [&](auto&& use) { return g.find_pairs(q, p, use); },
        [](uint32_t b) { return b; });
}

// A query as a host may keep it; the library reads its fields through strides.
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

// n queries in the unit cube, with times and with radii that clip some deposits' radii.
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

// A find's pairs are those the CPU's gather visits, each once, under every accel and policy,
// including queries with odd radii (0, -1, NaN, inf, 1e30) and a NaN position. A buffer of one
// pair grows and the batch is searched again; a second find reuses the grown buffer.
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

// The tree walk searches a Deposited map's batch of 2^17 queries or more in Morton order and finds
// the same pairs, with two queries not finite. If the sort's scratch is refused, the batch is
// halved.
// A CUDA error that the host's `use` leaves pending fails the next batch and stays pending.
TEST(GpuPairs, SortedBatchesFindTheSamePairs) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h);
    uint32_t const nq = (1u << 18) + 12;
    std::vector<Stored> w = deposits(64);
    for (Stored& s : w)
        s.d.radius = 0.5f; // most queries pair
    csk::PhotonMap const m = cpu_map(dev, w, csk::Radius::deposited());
    std::vector<QueryRecord> qr = query_records(nq);
    qr[3].x.x = std::numeric_limits<float>::quiet_NaN();
    qr[nq - 1].x.y = std::numeric_limits<float>::infinity();
    std::vector<Query> qs(nq);
    for (uint32_t i = 0; i < nq; ++i)
        qs[i].x = qr[i].x;
    PairList const want = gathered_pairs(m, qs);
    ASSERT_GT(want.size(), 4u * nq);
    DeviceArray<Vec3f> const dx(positions(qr));
    csk::GpuQueries q;
    q.x = &dx.get()->x;
    q.count = nq;
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(g.upload(m));
    csk::GpuPairs p(gd, 1);
    Found f = find(g, q, p);
    ASSERT_TRUE(f.ok);
    EXPECT_EQ(f.batches, (Batches{{0, nq}}));
    EXPECT_EQ(f.pairs, want);

    csk::GpuPairs refused(gd, 1);
    int const warnings = h.warnings;
    h.refuse = 1;
    f = find(g, q, refused);
    EXPECT_EQ(h.refuse, 0);
    ASSERT_TRUE(f.ok);
    EXPECT_EQ(h.warnings, warnings + 1);
    EXPECT_EQ(f.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
    EXPECT_EQ(f.pairs, want);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    EXPECT_FALSE(g.find_pairs(q, refused, [](uint64_t first, uint64_t) {
        if (first == 0) {
            EXPECT_TRUE(host_error());
        }
    }));
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
}

// A store's deposits serve as queries (GpuQueries(PhotonArrays)), each clipped at its own radius.
// csk::records(arrays) addresses the store's records and host bits.
TEST(GpuPairs, TakeAStoresDepositsAsQueries) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 1500;
    std::vector<Stored> const w = deposits(n);
    std::vector<Query> qs(n);
    for (uint32_t i = 0; i < n; ++i)
        qs[i].x = w[i].d.pos;
    DeviceArray<PhotonHeader> const dh(headers_of(w));
    DeviceArray<RgbPhoton> const dr(records_of(w));
    csk::PhotonArrays<RgbPhoton> const a{dh.get(), dr.get(), nullptr, n};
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
    EXPECT_EQ(r.bits,
              reinterpret_cast<unsigned char const*>(dh.get()) + offsetof(PhotonHeader, host_bits));
    EXPECT_EQ(r.stride, sizeof(RgbPhoton));
    EXPECT_EQ(r.bits_stride, sizeof(PhotonHeader));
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

// If the device refuses the buffer for a batch's pairs, the find warns once and searches half
// the batch, and later finds keep the halved size. If only the doubled buffer is refused, the
// exact size serves. A refused pipeline allocation fails the find, and a retry succeeds.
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
        ASSERT_TRUE(find(g, none, p).ok); // makes the pipeline before the refusal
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
        // Pairs that hold the walk's batch: a refused find leaves them holding none.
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

// Under an accel, a PerQuery map's find builds one uncompacted GAS over a batch's query balls.
// A refused allocation for the boxes, the build or the pairs' buffer halves the batch.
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
            ASSERT_TRUE(find(g, none, p).ok); // makes the pipeline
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

// Bad arguments, and an OptiX map whose geometry flags skip the any-hit or may call it twice, are
// refused before `use` runs. An empty map and an empty query list give no batch.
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
    for (int k = 0; k < 6; ++k) {
        csk::GpuQueries bad = q;
        if (k == 0)
            bad.x = nullptr;
        else if (k == 1)
            bad.r = reinterpret_cast<float const*>(reinterpret_cast<char const*>(bad.r) + 2);
        else if (k == 2)
            bad.time_stride = 6;
        else if (k == 3)
            bad.x_stride = 13;
        else if (k == 4)
            bad.x_stride = 8; // positions would overlap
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
        EXPECT_TRUE(f.batches.empty()); // no pairs, so `use` is not called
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

namespace {

// nq segments around the unit cube, every fourth along an axis with a -0 component, over ranges
// [0, inf), [a, b) and the empty [a, a), with radii (r0, dr) that include cones. The first four
// are odd and skip the brute-force comparison: a NaN origin, a zero direction, t0 < 0, t1 = NaN.
std::vector<RayQuery> ray_queries(uint32_t nq) {
    std::mt19937 rng(nq + 7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f), around(-0.5f, 1.5f);
    std::normal_distribution<float> g;
    float const radii[][2] = {{0.0f, 0.0f}, {0.03f, 0.0f},  {0.002f, 0.005f}, {csktest::kInf, 0.0f},
                              {1.0f, 0.0f}, {0.01f, 0.02f}, {0.0f, 0.01f}};
    std::vector<RayQuery> qs(nq);
    for (uint32_t c = 0; c < nq; ++c) {
        RayQuery& q = qs[c];
        q.o = {around(rng), around(rng), around(rng)};
        if (c % 4 == 0) {
            int const a = static_cast<int>(c / 4 % 3);
            q.d = Vec3f(0.0f);
            q.d[a] = c % 8 ? 1.0f : -1.0f;
            q.d[(a + 1) % 3] = -0.0f;
        } else {
            Vec3f const x{g(rng), g(rng), g(rng)};
            q.d = x / length(x);
        }
        float const ta = u01(rng);
        uint32_t const s = c / 3 % 3;
        q.t0 = s == 0 ? 0.0f : ta;
        q.t1 = s == 0 ? csktest::kInf : s == 1 ? ta + 2.0f * u01(rng) : ta;
        float const* r = radii[rng() % std::size(radii)];
        q.r0 = r[0];
        q.dr = r[1];
        q.time = rng() % 2 ? -1.0f : u01(rng);
    }
    float const nan = std::numeric_limits<float>::quiet_NaN();
    qs[0].o.x = nan;
    qs[1].d = Vec3f(0.0f);
    qs[2].t0 = -1.0f;
    qs[2].dr = 0.0f;
    qs[3].t1 = nan;
    return qs;
}

constexpr uint32_t kOddRays = 4;

// Adds segments at the edges of the deposits' discs. 60 graze a deposit: r0 is the least float
// whose square exceeds d^2 (in; Cone's w can round to 0 there) or the float below it (out).
// 40 pairs tile a ray at a deposit's projection t_j, as [0, t_j) and [t_j, inf): an FMA on the
// device would move the deposit into the first.
void add_edges(PhotonMapView<RgbPhoton> const& v, std::vector<RayQuery>& qs) {
    std::mt19937 rng(v.n + 11);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> g;
    auto const unit = [&] {
        Vec3f const x{g(rng), g(rng), g(rng)};
        return x / length(x);
    };
    for (uint32_t c = 0; c < 100; ++c) {
        auto const j = static_cast<uint32_t>(rng() % v.n);
        Vec3f const x = v.balls[j].pos, d = unit(), side = cross(d, unit());
        float const own = (std::min)(v.balls[j].radius, 0.03f);
        RayQuery q;
        q.d = d;
        q.o = x - d * (0.5f + u01(rng)) +
              side * (0.5f * own * (0.2f + 0.8f * u01(rng)) / length(side));
        Vec3f const to = x - q.o;
        float const t = dot(to, q.d), d2 = length_squared(to - q.d * t); // as ray_visit does
        if (c < 60) {
            float r = std::sqrt(d2);
            while (!(d2 < r * r))
                r = std::nextafter(r, csktest::kInf);
            while (d2 < r * r)
                r = std::nextafter(r, 0.0f);
            q.r0 = c % 2 ? r : std::nextafter(r, csktest::kInf); // the float below it: out
            qs.push_back(q);
            continue;
        }
        q.t1 = t;
        qs.push_back(q);
        q.t0 = t;
        q.t1 = csktest::kInf;
        qs.push_back(q);
    }
    // The odd segments with a zero direction and with t0 < 0 start at a deposit and use the
    // deposits' own radii, so that they find photons, the second on both sides of its origin.
    for (uint32_t k : {1u, 2u}) {
        auto const j = static_cast<uint32_t>(rng() % v.n);
        qs[k].o = v.balls[j].pos + Vec3f(0.25f * (std::min)(v.balls[j].radius, 0.03f), 0.0f, 0.0f);
        qs[k].r0 = qs[k].dr = 0.0f;
    }
}

// Sorted (query, deposit, bits of t, bits of w).
using RayHitList = std::vector<std::array<uint32_t, 4>>;

uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

// What the CPU's gather_ray visits for each query under k.
RayHitList ray_gathered(PhotonMapView<RgbPhoton> const& v, std::vector<RayQuery> const& qs,
                        Kernel k) {
    RayHitList h;
    for (uint32_t i = 0; i < qs.size(); ++i)
        csk::gather_ray(v, qs[i], k, [&](uint32_t d, float t, float w) {
            h.push_back({i, d, float_bits(t), float_bits(w)});
        });
    std::sort(h.begin(), h.end());
    return h;
}

// Brute force under kernel k: the test of the [Jar08] estimate written out for every deposit,
// without a tree walk, for the queries past the odd ones.
RayHitList ray_brute_force(PhotonMapView<RgbPhoton> const& v, std::vector<RayQuery> const& qs,
                           Kernel k) {
    RayHitList h;
    for (uint32_t i = kOddRays; i < qs.size(); ++i) {
        RayQuery const& q = qs[i];
        for (uint32_t d = 0; d < v.n; ++d) {
            Vec3f const x = v.balls[d].pos - q.o;
            float const t = dot(x, q.d);
            float const clip = q.dr > 0.0f   ? (std::max)(q.r0 + q.dr * t, 0.0f)
                               : q.r0 > 0.0f ? q.r0
                                             : csktest::kInf;
            float const r = (std::min)(v.balls[d].radius, clip);
            float const d2 = length_squared(x - q.d * t);
            if (!(t >= q.t0 && t < q.t1 && d2 < r * r))
                continue;
            float const w = csk::kernel(k, 1.0f, d2, r) *
                            csk::time_kernel(v.times ? v.times + d : nullptr, q.time);
            if (w > 0.0f && std::isfinite(w))
                h.push_back({i, d, float_bits(t), float_bits(w)});
        }
    }
    std::sort(h.begin(), h.end());
    return h;
}

struct RayFound {
    bool ok;
    RayHitList hits; // under each kernel of kRayKernels, in turn
    Batches batches;
};

constexpr Kernel kRayKernels[] = {Kernel::Cone, Kernel::Uniform, Kernel::Biweight};

// Runs a ray find and returns its batches and, per kernel, its sorted pairs with what ray_visit
// gives each on the device over v (a NONE map's view or an accel map's photons).
template <class V>
RayFound find_rays(csk::PhotonMap& g, V const& v, RayQuery const* rays, uint32_t nq,
                   csk::GpuPairs& p) {
    std::size_t const most = std::size_t{nq} * g.size();
    DeviceArray<uint32_t> const all(2 * most);
    DeviceArray<RayVisit> const visits(std::size(kRayKernels) * most);
    std::vector<std::size_t> ends;
    RayFound f{};
    f.ok = g.find_pairs(csk::GpuRayQueries(rays, nq), p, [&](uint64_t first, uint64_t last) {
        f.batches.emplace_back(first, last);
        csk::PairsView const pv = p.view();
        std::size_t const at = ends.empty() ? 0 : ends.back();
        if (at + pv.count > most) {
            ADD_FAILURE() << "more pairs than queries times deposits";
            ends.push_back(at);
            return;
        }
        EXPECT_EQ(cudaMemcpyAsync(all.get() + 2 * at, pv.pairs, 2 * sizeof(uint32_t) * pv.count,
                                  cudaMemcpyDeviceToDevice, nullptr),
                  cudaSuccess);
        for (std::size_t k = 0; k < std::size(kRayKernels); ++k)
            queue_ray_visits(v, rays, pv, kRayKernels[k], visits.get() + k * most + at, nullptr);
        ends.push_back(at + pv.count);
    });
    std::size_t const n = ends.empty() ? 0 : ends.back();
    std::vector<uint32_t> const h = download(all.get(), 2 * n);
    for (std::size_t k = 0; k < std::size(kRayKernels); ++k) {
        std::vector<RayVisit> const w = download(visits.get() + k * most, n);
        auto const start = static_cast<std::ptrdiff_t>(f.hits.size());
        for (std::size_t b = 0, j = 0; b < ends.size(); ++b)
            for (; j < ends[b]; ++j) {
                uint32_t const i = h[2 * j], d = h[2 * j + 1];
                if (i < f.batches[b].first || i >= f.batches[b].second || d >= g.size()) {
                    ADD_FAILURE() << i << ' ' << d;
                    continue;
                }
                f.hits.push_back({i, d, float_bits(w[j].t), float_bits(w[j].w)});
            }
        std::sort(f.hits.begin() + start, f.hits.end());
    }
    return f;
}

} // namespace

// A ray find's pairs are those the CPU's gather_ray visits under the Uniform kernel, and those
// brute force finds, under every accel and policy (an IAS or GAS refuses a PerQuery map).
// ray_visit on the device gives each pair gather_ray's t and w bit for bit, and w = 0 where a
// kernel's weight rounds to 0.
TEST(GpuRayPairs, AreTheCpuRayGathersVisits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context);
    uint32_t const n = 4000, nq = 600;
    std::vector<Stored> w = deposits(n);
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (Stored& s : w)
        s.t = {u01(rng), 0.1f + 0.8f * u01(rng)};
    struct Case {
        csk::Radius r;
        bool timed;
    };
    std::size_t found = 0, brute = 0, edge_zeros = 0;
    for (Case const& c :
         {Case{csk::Radius::deposited(), false}, Case{csk::Radius::global(0.05f, 0.5f, 0), false},
          Case{csk::Radius::knn(8, 0.1f), true}, Case{csk::Radius::per_query(), false}}) {
        SCOPED_TRACE(testing::Message() << "policy " << c.r.desc.policy);
        csk::PhotonMap const m = cpu_map(dev, w, c.r, c.timed);
        PhotonMapView<RgbPhoton> const v = m.view<RgbPhoton>();
        std::vector<RayQuery> qs = ray_queries(nq);
        add_edges(v, qs);
        auto const nr = static_cast<uint32_t>(qs.size());
        DeviceArray<RayQuery> const rays(qs);
        RayHitList want_uniform = ray_gathered(v, qs, Kernel::Uniform);
        ASSERT_GT(want_uniform.size(), nq);
        PairList want;
        for (auto const& x : want_uniform)
            want.emplace_back(x[0], x[1]);
        RayHitList want_hits;
        for (Kernel k : kRayKernels) {
            RayHitList const visited = ray_gathered(v, qs, k);
            // A pair's w under k, 0 where gather_ray does not visit it.
            for (auto const& [i, d] : want) {
                auto const it = std::lower_bound(visited.begin(), visited.end(),
                                                 std::array<uint32_t, 4>{i, d, 0u, 0u});
                bool const there = it != visited.end() && (*it)[0] == i && (*it)[1] == d;
                RayVisit const h = csk::ray_visit(v, d, qs[i], k);
                if (there) {
                    EXPECT_EQ((std::array<uint32_t, 2>{float_bits(h.t), float_bits(h.w)}),
                              (std::array<uint32_t, 2>{(*it)[2], (*it)[3]}));
                }
                want_hits.push_back({i, d, float_bits(h.t), there ? float_bits(h.w) : 0u});
            }
            for (auto const& x : visited)
                EXPECT_TRUE(std::binary_search(want.begin(), want.end(), std::pair{x[0], x[1]}));
            RayHitList const b = ray_brute_force(v, qs, k);
            RayHitList past_odd;
            for (auto const& x : visited)
                if (x[0] >= kOddRays)
                    past_odd.push_back(x);
            EXPECT_EQ(past_odd, b);
            brute += b.size();
        }
        if (c.r.desc.policy == CSK_RADIUS_PER_QUERY) {
            for (auto const& [i, d] : want)
                EXPECT_TRUE((qs[i].r0 > 0.0f || qs[i].dr > 0.0f) && qs[i].r0 < csktest::kInf) << i;
        }
        // The odd segments at a deposit find photons, the one with t0 < 0 on both sides of 0.
        if (c.r.desc.policy != CSK_RADIUS_PER_QUERY) {
            bool point = false, behind = false, ahead = false;
            for (auto const& x : want_uniform) {
                point = point || x[0] == 1u;
                behind = behind || (x[0] == 2u && x[2] >> 31);
                ahead = ahead || (x[0] == 2u && !(x[2] >> 31));
            }
            EXPECT_TRUE(point && behind && ahead);
        }
        // The edge segments have an effect: some Uniform pairs get weight 0 under another kernel.
        std::size_t zeros = 0;
        for (auto const& x : want_hits)
            zeros += x[3] == 0u;
        EXPECT_GT(zeros, 0u);
        edge_zeros += zeros;
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message() << "accel " << accel);
            csk::PhotonMap g(gd, with(accel));
            ASSERT_TRUE(g.upload(m));
            csk::GpuPairs p(gd, 1);
            if (accel != CSK_GPU_ACCEL_NONE && c.r.desc.policy == CSK_RADIUS_PER_QUERY) {
                bool used = false;
                EXPECT_FALSE(g.find_pairs(csk::GpuRayQueries(rays.get(), nr), p,
                                          [&](uint64_t, uint64_t) { used = true; }));
                EXPECT_EQ(gd.error(), CSK_ERROR_UNSUPPORTED);
                EXPECT_FALSE(used);
                continue;
            }
            PhotonMapView<RgbPhoton> const gv = g.view<RgbPhoton>();
            optix::Photons<RgbPhoton> const gp = g.photons<RgbPhoton>();
            ASSERT_EQ(accel == CSK_GPU_ACCEL_NONE ? gv.n : gp.n, n);
            for (int k = 0; k < 2; ++k) {
                RayFound const f = accel == CSK_GPU_ACCEL_NONE
                                       ? find_rays(g, gv, rays.get(), nr, p)
                                       : find_rays(g, gp, rays.get(), nr, p);
                ASSERT_TRUE(f.ok);
                EXPECT_EQ(f.batches, (Batches{{0, nr}}));
                EXPECT_EQ(p.view().count, want.size());
                EXPECT_EQ(f.hits, want_hits);
                found += want.size();
            }
            // The same segments inside larger records, read through a stride.
            struct Padded {
                RayQuery q;
                float host;
            };
            std::vector<Padded> padded;
            for (RayQuery const& q : qs)
                padded.push_back({q, 1.0f});
            DeviceArray<Padded> const dp(padded);
            csk::GpuRayQueries strided(&dp.get()->q, nr);
            strided.stride = sizeof(Padded);
            PairList got;
            EXPECT_TRUE(g.find_pairs(strided, p, [&](uint64_t, uint64_t) {
                csk::PairsView const pv = p.view();
                std::vector<uint32_t> const h = download(pv.pairs, 2 * std::size_t{pv.count});
                for (std::size_t j = 0; j < pv.count; ++j)
                    got.emplace_back(h[2 * j], h[2 * j + 1]);
            }));
            std::sort(got.begin(), got.end());
            EXPECT_EQ(got, want);
        }
    }
    std::printf("ray pairs found %zu, brute force's (each kernel) %zu, weighed 0 by a kernel %zu\n",
                found, brute, edge_zeros);
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuPairs.RefuseWhatTheyCannotFind, for a ray find.
TEST(GpuRayPairs, RefuseWhatTheyCannotFind) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    csk::PhotonMap const m = cpu_map(dev, deposits(500), csk::Radius::deposited());
    std::vector<RayQuery> const qs = ray_queries(100);
    DeviceArray<RayQuery> const rays(qs);
    csk::GpuRayQueries const q(rays.get(), 100);
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(g.upload(m));
    csk::GpuPairs p(gd);
    ASSERT_TRUE(find_rays(g, g.view<RgbPhoton>(), rays.get(), 100, p).ok);
    uint32_t const count = p.view().count;
    ASSERT_GT(count, 0u);
    int used = 0;
    auto const use = [](void* u, uint64_t, uint64_t) { ++*static_cast<int*>(u); };
    auto const refused = [&](CSKGpuRayQueries const* qs_, CSKGpuPairs pairs, CSKRangeFunction f) {
        EXPECT_FALSE(cskPhotonMapFindRayPairs(g.get(), qs_, pairs, f, &used));
        EXPECT_EQ(gd.error(), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(p.view().count, count);
    };
    refused(&q, nullptr, use);
    refused(&q, p.get(), nullptr);
    refused(nullptr, p.get(), use);
    csk::GpuPairs const elsewhere(other);
    refused(&q, elsewhere.get(), use);
    for (int k = 0; k < 5; ++k) {
        csk::GpuRayQueries bad = q;
        if (k == 4)
            bad.stride = sizeof(CSKRayQuery) + 2;
        else if (k == 0)
            bad.queries = nullptr;
        else if (k == 1)
            bad.queries = reinterpret_cast<CSKRayQuery const*>(
                reinterpret_cast<char const*>(bad.queries) + 2);
        else if (k == 2)
            bad.stride = sizeof(CSKRayQuery) - 4;
        else
            bad.size = sizeof(CSKGpuRayQueries) - 1;
        SCOPED_TRACE(testing::Message() << "queries " << k);
        refused(&bad, p.get(), use);
    }
    for (unsigned flags : {unsigned{OPTIX_GEOMETRY_FLAG_NONE},
                           unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT |
                                    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}}) {
        csk::PhotonMapDesc md = with(CSK_GPU_ACCEL_GAS);
        md.gpu.geometry_flags = flags;
        csk::PhotonMap f(gd, md);
        ASSERT_TRUE(f.upload(m));
        EXPECT_FALSE(cskPhotonMapFindRayPairs(f.get(), &q, p.get(), use, &used));
        EXPECT_EQ(gd.error(), CSK_ERROR_UNSUPPORTED);
    }
    EXPECT_EQ(used, 0);
    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMap empty(gd, with(accel));
        RayFound const f = find_rays(empty, PhotonMapView<RgbPhoton>{}, rays.get(), 100, p);
        EXPECT_TRUE(f.ok);
        EXPECT_TRUE(f.batches.empty());
    }
    csk::GpuRayQueries none = q;
    none.count = 0;
    EXPECT_TRUE(g.find_pairs(none, p, [&](uint64_t, uint64_t) { ++used; }));
    EXPECT_EQ(used, 0);
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// An uploaded beam map holds the CPU map's bytes and generation under every accel, and its builds
// take the desc's geometry flags (REQUIRE_SINGLE_ANYHIT_CALL by default). Where beams are
// unsupported, a GPU device makes no beam map.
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
            EXPECT_EQ(g.view<SpectralPhoton<4>>().n, 0u); // another record type: empty
        }
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuPhotonMap.SkipsTheGenerationItHolds, for a beam map.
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

// As GpuPhotonMap.ARefusalLeavesItEmpty, for a beam map's upload.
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
        // The allocations: headers, records, times; the cut's counts, offsets, scratch and
        // pieces; the pieces' boxes, or under an IAS the unit box and the pieces' instances;
        // NONE's tree scratch, nodes and pieces in tree order; each build's temp, output and
        // (compacting, not for the unit box) size word. A refused compacted buffer only warns.
        int const build = compact ? 3 : 2;
        EXPECT_EQ(refused, accel == CSK_GPU_ACCEL_NONE  ? 11
                           : accel == CSK_GPU_ACCEL_GAS ? 8 + build
                                                        : 11 + build)
            << accel << " compact " << compact << " persistent " << h.persistent;
        g.clear();
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(h.allocs, h.frees);
    }
}

// A beam map built on the device over arrays or over a store holds the CPU build's arrays of the
// same beams, with csk_reserved zeroed, under every accel. A build over a store empties the
// store. A refused build leaves the map empty and the store as it was.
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
    { // an end not finite, which a store drops
        std::vector<csk::beam::Header> ends(n);
        for (uint32_t i = 0; i < n; ++i)
            ends[i] = w[i].b;
        ends[n / 2].p1.x = std::numeric_limits<float>::quiet_NaN();
        DeviceArray<csk::beam::Header> const bad(ends);
        CSKGpuBeamArrays nan_end = c;
        nan_end.headers = reinterpret_cast<CSKBeamHeader const*>(bad.get());
        refused(cskBeamMapBuildArrays(g.get(), &nan_end), CSK_ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(dep.arrays().count, n);
    EXPECT_EQ(others.arrays().count, n);
    // Beams that cskBeamMapBuild refuses: a radius or cone_slope that is negative or NaN, or an
    // end plus or minus its width (the beam's own or the pixel footprint's) beyond 1.844e18.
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
    { // refused because of the map's pixel footprint alone
        csk::BeamMapDesc md;
        md.pixel_footprint = {{0.0f, 0.0f, 0.0f}, 1e30f, 0.0f};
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

// appended_beams(n) with times. Each photon is three beams sharing a time, and `timed` chooses
// which photons are timed (h = 0.5, else 1). Of every 40 photons, one repeats the previous time,
// one takes 0 and one the float below 1. One beam in 97 is a point; the last tenth are far off.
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

// A device build keeps each beam's header, record and time as the CPU build does, under each
// accel and over a store. A time that is not finite is refused and leaves the map empty.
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
                // Held: the map, the pieces (at least one per beam) and their tree. Peak: the
                // check's 4 B flag, or the pieces as cut, their 24 B boxes and the tree's scratch.
                int64_t const map = n * int64_t{sizeof(beam::Header) + sizeof(RgbBeam) +
                                                sizeof(PhotonTime)},
                              tree = h.held - before - map, piece = sizeof(beam::GpuPiece),
                              pieces = tree / piece;
                EXPECT_GE(pieces, n);
                EXPECT_LE(h.peak - before,
                          map + std::max(int64_t{4}, tree + pieces * (piece + 24 + kTree) + kCub));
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

// As GpuPhotonMap.EachBuildRefusalCanBeRetried, for a device beam build.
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
            // Besides the flag, the beams and the records (3) and a timed store's times: the
            // cut's counts, offsets, scratch and pieces; then the boxes and either NONE's tree
            // scratch, nodes and pieces in tree order or the GAS's temp and output; or an IAS's
            // unit box, its GAS's temp and output, the instances and the IAS's temp and output.
            int const sites = (accel == CSK_GPU_ACCEL_NONE  ? 8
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

// As GpuPhotonMap.ChecksItsDeviceAndDesc, plus the pixel footprint, Download and CopyFrom.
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
    // The pixel footprint needs a finite eye, angle and width, the last two >= 0.
    for (int k = 0; k < 4; ++k) {
        csk::BeamMapDesc d;
        if (k == 0)
            d.pixel_footprint.angle = -1.0f;
        else if (k == 1)
            d.pixel_footprint.angle = std::numeric_limits<float>::infinity();
        else if (k == 2)
            d.pixel_footprint.width = -1.0f;
        else
            d.pixel_footprint.eye[1] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(csk::BeamMap(with_optix, d)) << k;
        EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
    csk::BeamMap g(with_optix);
    EXPECT_FALSE(cskBeamMapUpload(g.get(), nullptr));
    EXPECT_EQ(with_optix.error(), CSK_ERROR_INVALID_ARGUMENT);
    // Download takes a CPU map and CopyFrom a GPU one. Called on a CPU map, either is an invalid
    // operation, which is reported before the argument is checked.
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

// A window as a host may keep it, next to a word of the host's own.
struct BeamQueryRecord {
    beam::Query q;
    uint32_t host;
};

// n windows starting in the unit cube, one in eight reaching infinity, with random widths and
// times. Half have no pixel footprint (w_pixel 0).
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

// A caustic's beams: one across the cube's diagonal, which sets the beams' reach, then 3000
// through the cube's centre. u draws from [0, 1).
template <class U, class Push> void focus_beams(U&& u, Push&& push) {
    push({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.02f);
    Vec3f const focus{0.5f, 0.5f, 0.5f};
    for (int i = 0; i < 3000; ++i) {
        float const x = u() - 0.5f, y = u() - 0.5f, z = u() - 0.5f;
        Vec3f const d = Vec3f{x, y, z} / length(Vec3f{x, y, z});
        float const back = 0.1f + 0.3f * u(), ahead = 0.1f + 0.3f * u();
        push(focus - d * back, focus + d * ahead, 0.01f + 0.01f * u());
    }
}

// A window that crosses only that first beam, near the beam's start. a in [0, 1) places the
// window along a stretch of the beam.
beam::Query across_one(float a) {
    a = 0.03f + 0.1f * a;
    beam::Query q;
    q.origin = {a + 0.03f, a - 0.03f, a};
    q.dir = Vec3f{-1.0f, 1.0f, 0.0f} / std::sqrt(2.0f);
    q.t_far = 0.06f * std::sqrt(2.0f);
    q.u_width = 1.0f;
    q.time = 0.5f;
    return q;
}

} // namespace

// A beam find's pairs are those the CPU's gather visits, each once, under every accel and without
// OptiX, and BeamMapView::visit gives each pair the CPU visit's hit and time weight. Windows
// that the gather refuses find nothing. A refused buffer halves the batch.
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
         {Case{false, {}}, Case{true, {}}, Case{false, {{0.5f, 0.5f, -2.0f}, 0.008f, 0.004f}}}) {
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
            // Makes the pipeline (there is none under NONE) before the refusal.
            ASSERT_TRUE(find(g, none, halved).ok);
            int const warnings = h.warnings;
            h.refuse = 1;
            Found const f = find(g, q, halved);
            EXPECT_EQ(h.refuse, 0);
            EXPECT_EQ(h.warnings, warnings + 1);
            EXPECT_EQ(f.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
            EXPECT_EQ(f.pairs, want);

            // Each allocation refused for a find that makes the pipeline. It has no windows: one
            // past the cap would be searched again, where a refusal halves the batch.
            csk::GpuPairs held;
            EXPECT_EQ(each_refusal(
                          h, gd,
                          [&] {
                              held = csk::GpuPairs(gd, 1u << 16);
                              return held && find(walk, pq, held).ok && held.view().count &&
                                     find(g, none, held).ok;
                          },
                          [&] { EXPECT_EQ(held.view().count, 0u); }),
                      // the count, the buffer; under an accel, the pipeline's records and params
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

// Windows through a caustic's focus exceed the cap on the pieces a window's ray tests, so they
// are searched again from the beams. The pairs are still the CPU gather's under every accel
// (OptiX validating) and without OptiX. A refused allocation of that search halves the batch.
TEST(GpuBeamPairs, FindAFocusFromTheBeams) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix(0, true);
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook h;
    csk::Device const gd = gpu_device(optix.context, &h), bare = gpu_device(nullptr);
    float const w = 0.02f; // the widest beam's radius
    Vec3f const focus{0.5f, 0.5f, 0.5f};
    // The windows past the first 300 enlarge the batch, and so the cap, beyond their own tests.
    uint32_t const nq = 1u << 14, cuts = 100, clipped = 101;
    std::vector<BeamQueryRecord> qr = beam_query_records(300);
    qr.resize(nq);
    for (uint32_t i = 300; i < nq; ++i)
        qr[i].q = across_one(static_cast<float>(i - 300) / static_cast<float>(nq));
    beam::Query& at_cuts = qr[cuts].q; // from inside the reach
    at_cuts.origin = {0.1f, 0.5f, 0.5f};
    at_cuts.dir = {1.0f, 0.0f, 0.0f};
    at_cuts.t_near = 0.0f;
    at_cuts.t_far = 0.7f;
    beam::Query& through = qr[clipped].q;
    through.origin = {1.5f, 0.55f, 0.45f};
    through.dir = (focus - through.origin) / length(focus - through.origin);
    through.t_near = 0.0f;
    through.t_far = std::numeric_limits<float>::infinity();
    for (beam::Query* q : {&at_cuts, &through}) {
        q->u_width = 1.0f;
        q->time = 0.5f;
    }
    std::vector<beam::Query> packed;
    for (BeamQueryRecord const& r : qr)
        packed.push_back(r.q);
    DeviceArray<beam::Query> const dp(packed);
    csk::GpuBeamQueries const q = beam_queries(dp.get(), 0, nq);
    csk::GpuBeamQueries none = q;
    none.count = 0;
    csk::GpuBeamQueries light = q; // one beam each
    light.queries += 300;
    light.count -= 300;
    // Three cases: untimed, with a third of the focus's beams widening; timed; and a pixel
    // footprint narrower than w inside the cube.
    for (int c = 0; c < 3; ++c) {
        bool const timed = c == 1;
        CSKPixelFootprint const f =
            c == 2 ? CSKPixelFootprint{{0.5f, 0.5f, -2.0f}, 0.003f, 0.002f} : CSKPixelFootprint{};
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto const u = [&] { return u01(rng); };
        csk::BeamDeposits<RgbBeam> pass(dev, cpu_desc(timed));
        {
            auto b = pass.block(0);
            beam::PixelFootprint const pf{{f.eye[0], f.eye[1], f.eye[2]}, f.angle, f.width};
            float widest = 0.0f;
            int n = 0;
            auto const push = [&](Vec3f const& p0, Vec3f const& p1, float r, float cone = 0.0f) {
                beam::Header x;
                x.p0 = p0;
                x.p1 = p1;
                x.radius = r;
                x.cone_slope = c == 0 && n < 3000 && n % 3 == 1 ? 0.03f : cone;
                widest = (std::max)({widest, beam::width(x, pf, p0, 0.0f),
                                     beam::width(x, pf, p1, length(p1 - p0))});
                ++n;
                RgbBeam const record{{u(), u(), u()}, {0.5f, 0.5f, 0.5f}};
                if (timed)
                    b.push(x, record, {u(), 0.5f});
                else
                    b.push(x, record);
            };
            focus_beams(u, push);
            // A beam across at_cuts where the beam is 0.03 wide, further off than the start of
            // its piece is wide.
            push({0.3f, 0.3f, 0.528f}, {0.3f, 0.9f, 0.528f}, 0.01f, 0.1f);
            // Beams across at_cuts where its pieces are cut (summed as beam_cut.h's cut does) and
            // an ulp either side, each beam cut there too: at 8 widths (GAS, NONE) or 16 (IAS).
            float const cut = 8.0f * widest;
            for (float s = cut; s < 0.7f; s = s + cut) {
                float const x = 0.1f + s;
                for (float const at : {x, std::nextafter(x, 0.0f), std::nextafter(x, 1.0f)})
                    for (float const widths : {8.0f, 16.0f})
                        push({at, 0.5f, 0.5f - widths * w}, {at, 0.5f, 0.9f}, w);
            }
        }
        BeamMapDesc bd;
        bd.pixel_footprint = f;
        csk::BeamMap m(dev, bd);
        ASSERT_TRUE(m.build(pass));
        PairList const want = gathered_beam_pairs(m, qr);
        for (uint32_t const i : {cuts, clipped})
            EXPECT_GT(std::count_if(want.begin(), want.end(),
                                    [&](auto const& p) { return p.first == i; }),
                      timed ? 500 : 2000)
                << i;
        if (!timed) { // each window past the first 300 finds one beam
            EXPECT_EQ(std::count_if(want.begin(), want.end(),
                                    [](auto const& p) { return p.first >= 300; }),
                      nq - 300);
        }
        for (CSKGpuAccel accel : kAccels) {
            SCOPED_TRACE(testing::Message()
                         << "timed " << timed << " footprint " << f.angle << " accel " << accel);
            csk::BeamMap g(gd, with<csk::BeamMapDesc>(accel));
            ASSERT_TRUE(g.upload(m));
            csk::GpuPairs p(gd, 1u << 16);
            bool const sorts = accel != CSK_GPU_ACCEL_NONE; // NONE's pieces are in its tree's order
            for (int k = 0; k < 4; ++k) {
                int const allocs = h.allocs, warnings = h.warnings;
                h.refuse = k == 1 && sorts ? 4 : 0; // the sort order of the map's pieces
                Found const f2 = find(g, q, p);
                EXPECT_EQ(h.refuse, 0);
                EXPECT_EQ(h.warnings, warnings);
                ASSERT_TRUE(f2.ok);
                EXPECT_EQ(f2.batches, (Batches{{0, nq}}));
                EXPECT_EQ(f2.pairs, want);
                // Later finds allocate only the windows' tree (scratch, nodes, pieces in order)
                // and, once, the sort order of the map's pieces, which a find can do without.
                if (k) {
                    EXPECT_EQ(h.allocs - allocs, k == 2 && sorts ? 4 : 3);
                }
            }
            csk::GpuPairs once(gd, 1u << 16);
            ASSERT_TRUE(find(g, none, once).ok); // makes the pipeline
            int const allocs = h.allocs;
            ASSERT_TRUE(find(g, light, once).ok);
            EXPECT_EQ(h.allocs - allocs, 1); // the marks: no second search
            int refused = 0;
            for (int k = 1;; ++k) {
                SCOPED_TRACE(testing::Message() << "allocation " << k);
                csk::GpuPairs big(gd, 1u << 16);
                ASSERT_TRUE(find(g, none, big).ok); // makes the pipeline
                int const warnings = h.warnings;
                h.refuse = k;
                Found const f2 = find(g, q, big);
                ASSERT_TRUE(f2.ok);
                if (h.refuse > 0) { // the find made fewer than k allocations
                    h.refuse = 0;
                    EXPECT_EQ(h.warnings, warnings);
                    EXPECT_EQ(f2.batches, (Batches{{0, nq}}));
                    break;
                }
                ++refused;
                EXPECT_EQ(h.warnings, warnings + 1);
                EXPECT_EQ(h.warned, CSK_ERROR_OUT_OF_MEMORY);
                EXPECT_EQ(f2.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
                EXPECT_EQ(f2.pairs, want);
            }
            // The marks, the reach, the counts, the windows' pieces and boxes, and 3 for the tree.
            EXPECT_EQ(refused, 8);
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
    EXPECT_EQ(optix.errors, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// The windows searched a second time may lie at a batch's start, middle or end: the pairs are
// still the CPU gather's, with one GpuPairs reused across maps, each before and after its pieces
// are sorted, and a photon find in between whose 2^17 queries are sorted in the same buffer.
// The beams are far from the origin, where beam::hit's rounding exceeds an ulp of a beam's width.
TEST(GpuBeamPairs, FindAFocusAnywhereInABatch) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context);
    Vec3f const away{4000.0f, -12000.0f, 1200.0f};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    csk::BeamDeposits<RgbBeam> pass(dev);
    {
        auto b = pass.block(0);
        focus_beams([&] { return u01(rng); },
                    [&](Vec3f const& p0, Vec3f const& p1, float r) {
                        beam::Header x;
                        x.p0 = away + p0;
                        x.p1 = away + p1;
                        x.radius = r;
                        b.push(x, {});
                    });
    }
    csk::BeamMap m(dev), small(dev);
    ASSERT_TRUE(m.build(pass));
    {
        csk::BeamDeposits<RgbBeam> small_pass(dev);
        auto b = small_pass.block(0);
        Vec3f const focus{0.5f, 0.5f, 0.5f};
        focus_beams([&] { return u01(rng); },
                    [&](Vec3f const& p0, Vec3f const& p1, float r) {
                        beam::Header x;
                        x.p0 = away + focus + 0.1f * (p0 - focus);
                        x.p1 = away + focus + 0.1f * (p1 - focus);
                        x.radius = 0.1f * r;
                        b.push(x, {});
                    });
        ASSERT_TRUE(small.build(small_pass));
    }
    csk::BeamMap g_small(gd);
    ASSERT_TRUE(g_small.upload(small));
    std::vector<csk::BeamMap> maps;
    for (CSKGpuAccel accel : kAccels) {
        maps.emplace_back(gd, with<csk::BeamMapDesc>(accel));
        ASSERT_TRUE(maps.back().upload(m));
    }
    csk::PhotonMap photons(gd, with(CSK_GPU_ACCEL_NONE));
    ASSERT_TRUE(photons.upload(cpu_map(dev, deposits(64), csk::Radius::deposited())));
    int sms = 0, per_sm = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0),
              cudaSuccess);
    // Four rounds of the GPU's threads, so that windows start and end at different times
    uint32_t const nq = 4 * static_cast<uint32_t>(sms * per_sm), n_focus = 200, n_points = 1u << 17;
    DeviceArray<Vec3f> const px(positions(query_records(n_points)));
    csk::GpuQueries points;
    points.x = &px.get()->x;
    points.count = n_points;
    csk::GpuPairs p(gd, 1);
    for (uint32_t const at : {0u, nq / 8 * 5, nq - n_focus}) {
        std::vector<BeamQueryRecord> qr(nq);
        for (uint32_t i = 0; i < nq; ++i) { // windows that miss the focus but cross beams
            float const a = 6.2831853f * u01(rng), r = 0.3f + 0.1f * u01(rng);
            beam::Query& q = qr[i].q;
            q.origin = away + Vec3f{0.5f + r * std::cos(a), 0.5f + r * std::sin(a), -0.5f};
            q.dir = {0.0f, 0.0f, 1.0f};
            q.t_far = 3.0f;
            q.u_width = 1.0f;
        }
        for (uint32_t i = 0; i < n_focus; ++i) { // windows through the focus
            Vec3f const o{u01(rng), u01(rng), -0.5f},
                to{0.49f + 0.02f * u01(rng), 0.49f + 0.02f * u01(rng), 0.5f}, d = to - o;
            beam::Query& q = qr[at + i].q;
            q.origin = away + o;
            q.dir = d / length(d);
            q.t_far = 3.0f;
            q.u_width = 1.0f;
        }
        PairList const want = gathered_beam_pairs(m, qr);
        ASSERT_GT(want.size(), nq + 1000u * n_focus);
        DeviceArray<BeamQueryRecord> const dq(qr);
        csk::GpuBeamQueries const q = beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), nq);
        csk::GpuBeamQueries few = beam_queries(&dq.get()[at].q, sizeof(BeamQueryRecord), n_focus);
        Found const of_small = find(g_small, few, p); // so few windows are all past the cap
        ASSERT_TRUE(of_small.ok);
        EXPECT_TRUE(of_small.pairs ==
                    gathered_beam_pairs(small, {qr.begin() + at, qr.begin() + at + n_focus}));
        for (int const a : {0, 0, 1, 1, -1, 1, 2}) {
            SCOPED_TRACE(testing::Message() << "from " << at << " map " << a);
            if (a < 0) {
                ASSERT_TRUE(find(photons, points, p).ok);
                continue;
            }
            Found const f = find(maps[std::size_t(a)], q, p);
            ASSERT_TRUE(f.ok);
            EXPECT_EQ(f.batches, (Batches{{0, nq}}));
            EXPECT_TRUE(f.pairs == want); // too many to print
        }
    }
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// n points near m's beams, as a host may keep them. One in four is anywhere in the cube; the rest
// lie within 1.2 widths of a beam's axis, one in seven at an end. A third have a clip radius r,
// and points 1 to 3 are not finite.
std::vector<QueryRecord> beam_points(csk::BeamMap const& m, uint32_t n) {
    BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
    std::mt19937 rng(n + 5);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    std::vector<QueryRecord> q(n);
    for (uint32_t i = 0; i < n; ++i) {
        QueryRecord& r = q[i];
        r.x = {u(), u(), u()};
        if (i % 4) {
            beam::Header const& b = v.headers[static_cast<uint32_t>(u() * float(v.n - 1))];
            Vec3f const d = b.p1 - b.p0;
            float const len = length(d), s = i % 7 ? len * u() : i % 2 ? 0.0f : len;
            Vec3f const a = b.p0 + d * (s / len);
            Frame const f(d / len);
            float const phi = 6.2831853f * u();
            r.x = a + (f.t * std::cos(phi) + f.b * std::sin(phi)) *
                          (1.2f * u() * beam::width(b, v.footprint, a, s));
        }
        r.r = i % 3 ? 0.0f : 0.03f * u();
        r.time = u();
        r.host = i;
    }
    q[1].x.x = std::numeric_limits<float>::quiet_NaN();
    q[2].x.y = std::numeric_limits<float>::infinity();
    q[3].x.z = -std::numeric_limits<float>::infinity();
    return q;
}

csk::Query point_query(QueryRecord const& r, bool timed) {
    csk::Query q;
    q.x = r.x;
    q.r = r.r;
    q.time = timed ? r.time : -1.0f;
    return q;
}

PairList gathered_point_pairs(csk::BeamMap const& m, std::vector<QueryRecord> const& qs,
                              bool timed) {
    PairList p;
    for (uint32_t i = 0; i < qs.size(); ++i)
        m.gather(point_query(qs[i], timed),
                 [&](uint32_t b, beam::PointHit const&, float) { p.emplace_back(i, b); });
    std::sort(p.begin(), p.end());
    return p;
}

} // namespace

// Beam and point finds over an IAS map give the CPU gather's pairs whatever the desc's SBT offset
// and visibility mask, which are for the host's own traces. An offset costs one allocation, for
// copies of the find's hit-group record. OptiX validation is on and must log no error.
TEST(GpuBeamPairs, IgnoreTheMapsOffsetAndMask) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    int errors = 0;
    OptixDeviceContextOptions o{};
    o.logCallbackFunction = [](unsigned level, char const* tag, char const* message, void* e) {
        if (level <= 2) {
            std::fprintf(stderr, "optix [%u][%s] %s\n", level, tag, message);
            ++*static_cast<int*>(e);
        }
    };
    o.logCallbackData = &errors;
    o.logCallbackLevel = 4;
    o.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, &o, &optix), OPTIX_SUCCESS);
    {
        Hook h;
        csk::Device const gd = gpu_device(optix, &h);
        uint32_t const nq = 400;
        std::vector<BeamQueryRecord> const qr = beam_query_records(nq);
        csk::BeamMap const m = cpu_beams(dev, 2000);
        PairList const want = gathered_beam_pairs(m, qr);
        EXPECT_GT(want.size(), nq);
        DeviceArray<BeamQueryRecord> const dq(qr);
        csk::GpuBeamQueries const q = beam_queries(&dq.get()->q, sizeof(BeamQueryRecord), nq);
        std::vector<QueryRecord> const pr = beam_points(m, nq);
        PairList const want_points = gathered_point_pairs(m, pr, false);
        EXPECT_GT(want_points.size(), nq / 2);
        DeviceArray<QueryRecord> const dpr(pr);
        csk::GpuQueries const pq = strided(dpr.get(), nq, false);
        for (uint32_t const mask : {0xFFu, 0u}) {
            csk::BeamMapDesc md = with<csk::BeamMapDesc>(CSK_GPU_ACCEL_IAS);
            md.gpu.sbt_offset = 4; // records doubled, then a partial copy
            md.gpu.visibility_mask = mask;
            SCOPED_TRACE(testing::Message() << "mask " << mask);
            csk::BeamMap g(gd, md);
            ASSERT_TRUE(g.upload(m));
            EXPECT_EQ(g.view<RgbBeam>().instanced, mask != 0);
            csk::GpuPairs p;
            csk::GpuBeamQueries none = q;
            none.count = 0;
            // No windows: one past the cap is searched again, where a refusal halves the batch.
            EXPECT_EQ(each_refusal(
                          h, gd,
                          [&] {
                              p = csk::GpuPairs(gd, 1u << 20);
                              return p && find(g, none, p).ok;
                          },
                          [] {}),
                      // the count, the buffer, the pipeline's records and params, and the records
                      // for the offset, which a map with mask 0 (it keeps a GAS) does not need
                      mask ? 5 : 4);
            Found const b = find(g, q, p);
            ASSERT_TRUE(b.ok);
            EXPECT_EQ(b.pairs, want);
            Found const f = find(g, pq, p);
            ASSERT_TRUE(f.ok);
            EXPECT_EQ(f.pairs, want_points);
        }
        EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    }
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(errors, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// As GpuPairs.RefuseWhatTheyCannotFind, for a beam find.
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
        EXPECT_TRUE(f.batches.empty());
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

// A point find's pairs are those the CPU's point gather visits, each once, under every accel and
// without OptiX, and BeamMapView::visit gives each pair the CPU visit's hit and time weight.
// Points that are not finite find nothing. A refused buffer halves the batch.
TEST(GpuBeamPointPairs, AreTheCpuGathersVisits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    Hook hook;
    csk::Device const gd = gpu_device(optix.context, &hook), bare = gpu_device(nullptr);
    uint32_t const n = 2000, nq = 4000;
    struct Case {
        bool timed;
        CSKPixelFootprint f;
    };
    PairList plain;
    for (Case const& c :
         {Case{false, {}}, Case{true, {}}, Case{false, {{0.5f, 0.5f, -2.0f}, 0.008f, 0.004f}}}) {
        csk::BeamMap const m = cpu_beams(dev, n, c.timed, c.f);
        BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
        std::vector<QueryRecord> const qr = beam_points(m, nq);
        PairList want;
        for (uint32_t i = 0; i < nq; ++i) {
            csk::Query const q = point_query(qr[i], c.timed);
            ASSERT_TRUE(m.gather(q, [&](uint32_t b, beam::PointHit const& h, float kt) {
                want.emplace_back(i, b);
                beam::PointHit vh;
                EXPECT_EQ(v.visit(b, q, vh), kt);
                EXPECT_EQ(std::memcmp(&vh, &h, sizeof(h)), 0) << i << ' ' << b;
            }));
        }
        std::sort(want.begin(), want.end());
        EXPECT_GT(want.size(), c.timed ? nq / 4 : nq / 2);
        if (!c.timed && c.f.angle == 0.0f)
            plain = want;
        else
            EXPECT_NE(want, plain); // the times and the footprint matter
        for (auto const& w : want)
            EXPECT_TRUE(w.first < 1 || w.first > 3) << w.first;
        DeviceArray<QueryRecord> const dq(qr);
        csk::GpuQueries const q = strided(dq.get(), nq, c.timed);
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
            csk::GpuQueries none = q;
            none.count = 0;
            ASSERT_TRUE(find(g, none, halved).ok); // makes the pipeline before the refusal
            int const warnings = hook.warnings;
            hook.refuse = 1;
            Found const f = find(g, q, halved);
            EXPECT_EQ(hook.refuse, 0);
            EXPECT_EQ(hook.warnings, warnings + 1);
            EXPECT_EQ(f.batches, (Batches{{0, nq / 2}, {nq / 2, nq}}));
            EXPECT_EQ(f.pairs, want);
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

// As GpuPairs.RefuseWhatTheyCannotFind, for a point find. A CPU map is refused too.
TEST(GpuBeamPointPairs, RefuseWhatTheyCannotFind) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Optix const optix;
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    csk::Device const gd = gpu_device(optix.context), other = gpu_device(optix.context);
    csk::BeamMap const m = cpu_beams(dev, 500);
    DeviceArray<QueryRecord> const dq(beam_points(m, 100));
    csk::GpuQueries const q = strided(dq.get(), 100, true);
    csk::BeamMap g(gd, with<csk::BeamMapDesc>(CSK_GPU_ACCEL_GAS));
    ASSERT_TRUE(g.upload(m));
    csk::GpuPairs p(gd);
    ASSERT_TRUE(find(g, q, p).ok);
    uint32_t const count = p.view().count;
    ASSERT_GT(count, 0u);
    int used = 0;
    CSKRangeFunction const use = [](void* u, uint64_t, uint64_t) { ++*static_cast<int*>(u); };
    auto const refused = [&](CSKBeamMap map, CSKGpuQueries const* qs, CSKGpuPairs pairs,
                             CSKRangeFunction f, CSKError code) {
        EXPECT_FALSE(cskBeamMapFindPointPairs(map, qs, pairs, f, &used));
        EXPECT_EQ(map == m.get() ? dev.error() : gd.error(), code);
        EXPECT_EQ(p.view().count, count);
    };
    refused(g.get(), &q, nullptr, use, CSK_ERROR_INVALID_ARGUMENT);
    refused(g.get(), &q, p.get(), nullptr, CSK_ERROR_INVALID_ARGUMENT);
    refused(g.get(), nullptr, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    csk::GpuPairs const elsewhere(other);
    refused(g.get(), &q, elsewhere.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    for (int k = 0; k < 4; ++k) {
        csk::GpuQueries bad = q;
        if (k == 0)
            bad.x = nullptr;
        else if (k == 1)
            bad.r = reinterpret_cast<float const*>(reinterpret_cast<char const*>(bad.r) + 2);
        else if (k == 2)
            bad.time_stride = sizeof(QueryRecord) + 2;
        else
            bad.size = sizeof(CSKGpuQueries) - 1;
        SCOPED_TRACE(testing::Message() << "queries " << k);
        refused(g.get(), &bad, p.get(), use, CSK_ERROR_INVALID_ARGUMENT);
    }
    for (unsigned flags : {unsigned{OPTIX_GEOMETRY_FLAG_NONE},
                           unsigned{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT |
                                    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL}}) {
        csk::BeamMapDesc md = with<csk::BeamMapDesc>(CSK_GPU_ACCEL_IAS);
        md.gpu.geometry_flags = flags;
        csk::BeamMap f(gd, md);
        ASSERT_TRUE(f.upload(m));
        refused(f.get(), &q, p.get(), use, CSK_ERROR_UNSUPPORTED);
    }
    refused(m.get(), &q, p.get(), use, CSK_ERROR_INVALID_OPERATION);
    EXPECT_EQ(used, 0);

    for (CSKGpuAccel accel : kAccels) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::BeamMap empty(gd, with<csk::BeamMapDesc>(accel));
        Found const f = find(empty, q, p);
        EXPECT_TRUE(f.ok);
        EXPECT_TRUE(f.batches.empty());
        EXPECT_TRUE(f.pairs.empty());
    }
    csk::GpuQueries none_q = q;
    none_q.count = 0;
    Found const f = find(g, none_q, p);
    EXPECT_TRUE(f.ok);
    EXPECT_TRUE(f.batches.empty());
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

namespace {

// Every visit a CPU gather of m makes at qs: the window's index, the beam's index, and the bits
// of the hit and of the time weight. Sorted, because the gather's order is the tree's.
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

// The bytes of a beam map's headers, records and times, read from the device if `gpu`.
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

// A beam map's pixel footprint: the eye, the angle, the width.
std::array<float, 5> footprint_of(csk::BeamMap const& m) {
    CSKBeamMapData d{};
    EXPECT_TRUE(cskBeamMapGetData(m.get(), &d));
    CSKPixelFootprint const& f = d.pixel_footprint;
    return {f.eye[0], f.eye[1], f.eye[2], f.angle, f.width};
}

constexpr CSKPixelFootprint kFootprint{{0.5f, 0.5f, -2.0f}, 0.008f, 0.004f};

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

// The CPU map of w in w's order, timed or not, under footprint f.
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

// xpu: a download is the CPU build of the GPU map's beams: the same bytes, and gathers that visit
// bit for bit the same, at the GPU map's generation and pixel footprint. Uploading it back and
// downloading again make no CUDA call. A failed download leaves the CPU map empty.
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
        ASSERT_TRUE(host_error()); // neither call below makes a CUDA call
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
    EXPECT_EQ(footprint_of(c), (std::array<float, 5>{}));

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

// Each reservation of a download on the CPU map's device, refused in turn, leaves the CPU map
// empty and the GPU map as it was, with the error on the GPU map's device. The count varies:
// Embree's threads reserve the BVH in no fixed order (Beams.RefusalAnywhere).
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

// xpu: a copy from a GPU map of another device holds the other map's bytes, generation and pixel
// footprint under every accel on either side, and finds and downloads as the other map does.
// The copy allocates only on its own device; a refusal there leaves the other map unchanged.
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

// As GpuBeamMap.ARefusalLeavesItEmpty, for a copy, which also leaves the other map as it was.
// The other device refuses every allocation meanwhile and is asked for none.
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
        // The allocations: headers, records and times; the cut's counts, offsets, scratch and
        // pieces; then the boxes and NONE's tree scratch, nodes and pieces in tree order, or the
        // GAS's temp and output; or an IAS's unit box, its GAS's temp and output, the instances
        // and the IAS's temp and output.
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
                  accel == CSK_GPU_ACCEL_NONE  ? 11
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

// xpu across two GPUs: a beam map uploaded to each is copied to the other, where the copy's beams
// are on the other CUDA device and it finds the CPU gather's pairs. Both download as the CPU map.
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

// RgbPhoton's flux under Rec. 709 luminance, and the same sum as csk::detail::Energy computes.
constexpr CSKRecordEnergy kFluxEnergy{offsetof(RgbPhoton, flux), 3, {0.2126f, 0.7152f, 0.0722f}};
float flux_energy(RgbPhoton const& r) {
    float e = 0.0f;
    for (int c = 0; c < 3; ++c)
        e += kFluxEnergy.coeffs[c] * r.flux[c];
    return e;
}

// A pick's two outputs as a host may keep them, side by side.
struct PickOut {
    uint32_t index;
    float scale;
    bool operator==(PickOut const& o) const { return index == o.index && scale == o.scale; }
};

// The CPU's picks for the first `live` queries, the deposits each query could pick, and the
// credits (csk::guide::credit) by brute force over each deposit within its own radius.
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
            float const own = v.balls[d].radius, d2 = length_squared(v.balls[d].pos - qs[i].x);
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

// A device pick is csk::pick's [CK20 6.1] and its credits are csk::guide::credit's [CK20 5]. The
// tree walk picks the CPU's deposit and scale. OptiX's any-hit order is its own, so it picks a
// deposit the CPU could pick, with scale x energy equal to the CPU's sum to 1e-5.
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
        // past 2^32 in fixed point, and clamped, to saturate cells (guide::quantize)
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
    csk::PhotonMap last; // the last map with the pick's pipeline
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
            // Modes: credited; without credit weights; with weights but no guide.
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
    // A map with the pick's pipeline, released on a thread without a CUDA context, leaves the
    // thread without one.
    std::thread([&] {
        last = {};
        EXPECT_EQ(current(), nullptr);
    }).join();
    EXPECT_EQ(gd.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A pick refuses bad arguments, unusable geometry flags and a PerQuery map under an accel (which
// has no structure), and then changes nothing. An empty map picks none; no queries write nothing.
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

// On the device as on the CPU, a PerQuery map's lookups find nothing and call no accept or
// weight unless r is finite and > 0. A pick that credits a guide is refused, as the deposits
// have no radius of their own.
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

// With fewer photons than Knn's neighbours the radii are infinite. On the device too, `seen`
// then gets the kernel's 0, not NaN. A default map needs no OptiX context.
TEST(GpuPicks, SeenIsFiniteAtAnInfiniteRadius) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::Device const gd(csk::GpuDeviceDesc{});
    csk::PhotonMap const m = cpu_map(dev, deposits(4), csk::Radius::knn());
    auto const v = m.view<RgbPhoton>();
    ASSERT_NE(v.balls, nullptr);
    ASSERT_TRUE(std::isinf(v.balls[0].radius));
    csk::PhotonMap g(gd);
    ASSERT_TRUE(g.upload(m));
    DeviceArray<Query> const q(std::vector<Query>{{Vec3f(0.5f), 0.5f, 0.1f, -1.0f}});
    DeviceArray<LookupCalls> const calls(1);
    queue_counted_lookups(g.view<RgbPhoton>(), q.get(), 1, calls.get(), nullptr);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(download(calls.get(), 1)[0].seen, 4u);
}

// Two threads pick in one new GAS map, each with its own query count and one output array per
// round, so a launch that got the other thread's params would leave a round unwritten or write
// past its count.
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

// SpectralLookups (spectral.h) in a plain CUDA kernel over a NONE map: Spectrum<3> records, and
// Spectrum<4> records whose fourth sample weighs nothing, give RgbPhoton's bits. Gathers, picks
// and credits are the CPU's bitwise (gpu_spectral.cu compiles without fused multiply-adds);
// gather_ray's sums agree to 1e-5, as HgMedium's expf differs between the device and the host.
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

// cskPhotonMapPick's energy (CSKRecordEnergy) reads a Spectrum's samples like a Vec3f's channels:
// SpectralPassPhoton<3>, and <4> with a zero fourth weight, give RgbPhoton's credits under every
// accel and its picks bitwise under the tree walk. OptiX's any-hit order is its own, so its picks
// agree in scale x energy to 1e-5. SpectralPhoton<4> with equal weights picks as the CPU does.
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

// The outputs of work() whose order is documented: each compacted store, each download (as the
// CPU map built from it) and the credit sums.
struct Work {
    std::vector<unsigned char> stores, maps;
    std::vector<uint64_t> sums;
};

// 50 rounds on its own GPU device, stream and objects: store, compact, build, download, build on
// the CPU, upload (a new generation, so the upload copies) and collect credits that depend on n.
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
    csk::PhotonMap g(gd, with(CSK_GPU_ACCEL_IAS));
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
        keep(w.stores, device_bytes(a.headers, a.count));
        keep(w.stores, device_bytes(a.records, a.count));
        EXPECT_TRUE(g.build(a, csk::Radius::global(0.05f, 2.0f / 3.0f, 0)));
        csk::PhotonDeposits<RgbPhoton> pass(cpu);
        EXPECT_TRUE(dep.download(pass, 0));
        csk::PhotonMap m(cpu);
        EXPECT_TRUE(m.build(pass, csk::Radius::deposited()));
        EXPECT_TRUE(g.upload(m));
        keep(w.maps, map_bytes(m));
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

// Separate objects may be used from separate threads (causticskit.h). Two threads on one GPU,
// each with its own device, stream, OptiX context, objects and inputs, give what each gives
// alone; the inputs differ so that shared state would show. Structure bytes are not compared, as
// OptiX documents no build determinism. TSan builds have no GPU, so this cannot find data races.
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

// Internals of the GPU runtime: device memory through the hooks and the budget, contexts, CUDA
// errors, OptiX's limits, and the device kernels for boxes, beam pieces and time widths.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <limits>
#include <map>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <random>
#include <string>
#include <utility>
#include <vector>
// After OptiX's headers, so that GpuDeviceDesc fills in the OptiX function table.
#include <causticskit/causticskit.hpp>

#include <gtest/gtest.h>

#include "beam_cut.h"
#include "fp_env.h"
#include "gpu_device.h"
#include "gpu_devices.h"
#include "gpu_kernels.h"
#include "knn.h"

CSK_NAMESPACE_USE
using namespace csk;
using csk::detail::DeviceMemory;
using csk::detail::Failure;

namespace {

// What the host's allocator hooks saw.
struct Hook {
    bool refuse = false;
    int allocs = 0, frees = 0;
    int64_t held = 0;
    void* stream = nullptr;
    std::size_t alignment = 0;
    CUcontext context = nullptr;
    std::map<void*, std::pair<std::size_t, std::size_t>> live; // bytes, alignment
};

void* hook_alloc(void* u, void* stream, std::size_t bytes, std::size_t alignment) {
    auto& h = *static_cast<Hook*>(u);
    h.stream = stream;
    h.alignment = alignment;
    h.context = current();
    void* p = nullptr;
    if (h.refuse || cudaMalloc(&p, bytes) != cudaSuccess)
        return nullptr;
    ++h.allocs;
    h.held += static_cast<int64_t>(bytes);
    h.live[p] = {bytes, alignment};
    return p;
}

void hook_free(void* u, void* stream, void* p, std::size_t bytes, std::size_t alignment) {
    auto& h = *static_cast<Hook*>(u);
    EXPECT_EQ(stream, h.stream);
    auto const it = h.live.find(p);
    ASSERT_NE(it, h.live.end());
    EXPECT_EQ(it->second, std::make_pair(bytes, alignment));
    h.live.erase(it);
    EXPECT_EQ(cudaFree(p), cudaSuccess);
    ++h.frees;
    h.held -= static_cast<int64_t>(bytes);
}

std::string refusal(CSKDevice d, std::size_t bytes) {
    DeviceMemory m;
    try {
        m.allocate(d, bytes, 128, "test");
    } catch (Failure const& e) {
        EXPECT_EQ(e.code, CSK_ERROR_OUT_OF_MEMORY);
        return e.what();
    }
    ADD_FAILURE() << bytes << " bytes allocated";
    return {};
}

} // namespace

// Every allocation goes through the hook and the budget, and the device's byte count equals what
// the hook holds. A refusal by either is OUT_OF_MEMORY with a message and charges nothing.
TEST(GpuMemory, GoesThroughTheHookAndTheBudget) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Hook h;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    gd.stream = stream;
    gd.alloc = hook_alloc;
    gd.free = hook_free;
    gd.alloc_user = &h;
    gd.memory_budget = 4096;
    CSKDevice const d = cskNewGpuDevice(nullptr, &gd);
    ASSERT_NE(d, nullptr);
    {
        DeviceMemory a, b;
        a.allocate(d, 1000, 128, "a");
        EXPECT_EQ(h.alignment, 128u);
        b.allocate(d, 24, 8, "b");
        EXPECT_EQ(h.stream, stream);
        EXPECT_EQ(h.alignment, 8u);
        EXPECT_EQ(d->bytes(), 1024);
        EXPECT_EQ(d->bytes(), h.held);
        a.reset();
        EXPECT_EQ(a.get(), nullptr);
        EXPECT_EQ(d->bytes(), 24);
        EXPECT_EQ(d->bytes(), h.held);
        a.allocate(d, 100, 16, "a");
        a.allocate(d, 200, 16, "a"); // frees the 100 first
        EXPECT_EQ(d->bytes(), 224);
        EXPECT_EQ(d->bytes(), h.held);
    }
    EXPECT_EQ(d->bytes(), 0);
    EXPECT_EQ(h.held, 0);
    EXPECT_EQ(h.allocs, 4);
    EXPECT_EQ(h.frees, 4);

    h.refuse = true;
    std::string const by_host = refusal(d, 64);
    EXPECT_NE(by_host.find("refused by the host's allocator"), std::string::npos) << by_host;
    EXPECT_EQ(d->bytes(), 0);
    h.refuse = false;
    std::string const by_budget = refusal(d, 5000);
    EXPECT_NE(by_budget.find("budget"), std::string::npos) << by_budget;
    EXPECT_EQ(h.allocs, 4); // the hook never saw it
    EXPECT_EQ(d->bytes(), 0);
    cskReleaseDevice(d);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Without hooks, a failed cudaMalloc is the library's own error, so the library clears it
// (cudaGetLastError resets it).
TEST(GpuMemory, ConsumesItsOwnCudaError) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    gd.memory_budget = 0;
    CSKDevice const d = cskNewGpuDevice(nullptr, &gd);
    ASSERT_NE(d, nullptr);
    std::string const m = refusal(d, std::size_t{1} << 50);
    EXPECT_NE(m.find("cudaMalloc: cudaErrorMemoryAllocation"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(d->bytes(), 0);
    DeviceMemory ok;
    ok.allocate(d, 256, 128, "ok");
    EXPECT_NE(ok.get(), nullptr);
    EXPECT_EQ(d->bytes(), 256);
    ok.reset();
    cskReleaseDevice(d);
}

// A release runs from destructors and makes no entry check: it frees the memory with a host's
// error pending and leaves that error pending, with or without hooks.
TEST(GpuMemory, ReleaseLeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    Hook h;
    for (bool hooks : {false, true}) {
        CSKGpuDeviceDesc gd;
        cskGpuDeviceDescInit(&gd);
        gd.memory_budget = 0;
        if (hooks) {
            gd.alloc = hook_alloc;
            gd.free = hook_free;
            gd.alloc_user = &h;
        }
        CSKDevice const d = cskNewGpuDevice(nullptr, &gd);
        ASSERT_NE(d, nullptr);
        DeviceMemory m;
        m.allocate(d, 256, 128, "m");
        ASSERT_TRUE(host_error());
        m.reset();
        EXPECT_EQ(d->bytes(), 0);
        EXPECT_EQ(h.held, 0);
        EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation) << "hooks " << hooks;
        cskReleaseDevice(d);
    }
    EXPECT_EQ(h.frees, 1);
}

// Memory is allocated in the device's context (the host's own or the primary one), whichever
// context the caller has current, and the hooks run in the device's context.
TEST(GpuMemory, LandsInTheDevicesContext) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    CUcontext const primary = current();
    CUdevice dev{};
    ASSERT_EQ(cuDeviceGet(&dev, 0), CUDA_SUCCESS);
    CUcontext own = nullptr;
#if CUDA_VERSION >= 13000
    ASSERT_EQ(cuCtxCreate(&own, nullptr, 0, dev), CUDA_SUCCESS);
#else
    ASSERT_EQ(cuCtxCreate(&own, 0, dev), CUDA_SUCCESS);
#endif
    Hook h;
    for (bool hooks : {false, true}) {
        for (CUcontext ctx : {own, CUcontext{}}) {
            CSKGpuDeviceDesc gd;
            cskGpuDeviceDescInit(&gd);
            gd.cuda_context = ctx;
            if (hooks) {
                gd.alloc = hook_alloc;
                gd.free = hook_free;
                gd.alloc_user = &h;
            }
            CSKDevice const d = cskNewGpuDevice(nullptr, &gd);
            ASSERT_NE(d, nullptr);
            CUcontext const want = ctx ? own : primary, caller = ctx ? primary : own;
            ASSERT_EQ(cuCtxSetCurrent(caller), CUDA_SUCCESS);
            DeviceMemory m;
            m.allocate(d, 256, 128, "m");
            EXPECT_EQ(current(), caller);
            CUcontext got = nullptr;
            EXPECT_EQ(cuPointerGetAttribute(&got, CU_POINTER_ATTRIBUTE_CONTEXT,
                                            reinterpret_cast<CUdeviceptr>(m.get())),
                      CUDA_SUCCESS);
            EXPECT_EQ(got, want);
            if (hooks) {
                EXPECT_EQ(h.context, want);
            }
            m.reset();
            EXPECT_EQ(current(), caller);
            cskReleaseDevice(d);
        }
    }
    EXPECT_EQ(cuCtxDestroy(own), CUDA_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(GpuDevice, RetainsItsParent) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    CSKDeviceDesc dd;
    cskDeviceDescInit(&dd);
    CSKDevice const parent = cskNewDevice(&dd);
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    CSKDevice const g = cskNewGpuDevice(parent, &gd);
    ASSERT_NE(g, nullptr);
    ASSERT_NE(g->gpu, nullptr);
    EXPECT_EQ(g->gpu->parent, parent);
    EXPECT_EQ(parent->refs.load(), 2);
    cskReleaseDevice(parent);
    EXPECT_EQ(parent->refs.load(), 1); // still alive: the GPU device holds it
    cskReleaseDevice(g);
}

// The device reads OptiX's limits through the host's function table at creation.
TEST(GpuDevice, ReadsOptixLimits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    uint32_t primitives = 0, instances = 0, sbt = 0, bits = 0;
    ASSERT_EQ(optixDeviceContextGetProperty(optix,
                                            OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS,
                                            &primitives, sizeof(primitives)),
              OPTIX_SUCCESS);
    ASSERT_EQ(optixDeviceContextGetProperty(optix,
                                            OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS,
                                            &instances, sizeof(instances)),
              OPTIX_SUCCESS);
    ASSERT_EQ(optixDeviceContextGetProperty(optix, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET, &sbt,
                                            sizeof(sbt)),
              OPTIX_SUCCESS);
    ASSERT_EQ(optixDeviceContextGetProperty(
                  optix, OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK, &bits,
                  sizeof(bits)),
              OPTIX_SUCCESS);
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    gd.optix_context = optix;
    gd.optix_function_table = &OPTIX_FUNCTION_TABLE_SYMBOL;
    gd.optix_abi_version = OPTIX_ABI_VERSION;
    CSKDevice const g = cskNewGpuDevice(nullptr, &gd);
    ASSERT_NE(g, nullptr);
    EXPECT_GT(primitives, 0u);
    EXPECT_EQ(g->gpu->max_primitives_per_gas, primitives);
    EXPECT_GT(instances, 0u);
    EXPECT_EQ(g->gpu->max_instances_per_ias, instances);
    EXPECT_EQ(g->gpu->max_sbt_offset, sbt);
    EXPECT_GT(bits, 0u);
    EXPECT_EQ(g->gpu->visibility_mask_bits, bits);
    cskReleaseDevice(g);
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
}

// The boxes made on the device equal pos -+ r grown by the slack of walk_ray, bit for bit as the
// CPU computes it, and contain pos -+ r. An infinite radius gives -+FLT_MAX. 1025 deposits, so
// the last block is partial.
TEST(GpuBoxes, AreTheHostsGrownPosMinusPlusRadius) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    float const inf = std::numeric_limits<float>::infinity();
    std::vector<PhotonHeader> headers;
    for (float r : {0.0f, 0.25f, 1e-30f, 3e38f, FLT_MAX, inf})
        for (Vec3f p : {Vec3f{0.0f, -0.0f, 1.0f}, Vec3f{1.5f, -2.25f, 1e-3f},
                        Vec3f{1e-40f, -1e-40f, 3e38f}, Vec3f{-3e38f, 7.0f, -0.1f}})
            headers.push_back({p, r});
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    for (int i = 0; i < 1001; ++i) {
        Vec3f const p{u(rng), u(rng), u(rng)};
        headers.push_back({p, std::abs(u(rng)) * 0.01f});
    }
    auto const n = static_cast<uint32_t>(headers.size());
    PhotonHeader* d_headers = nullptr;
    csk::detail::Box* d_boxes = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_headers), n * sizeof(PhotonHeader)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_boxes), n * sizeof(csk::detail::Box)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_headers, headers.data(), n * sizeof(PhotonHeader), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(csk::detail::photon_boxes(d_headers, n, d_boxes, nullptr), cudaSuccess);
    std::vector<csk::detail::Box> boxes(n);
    ASSERT_EQ(
        cudaMemcpy(boxes.data(), d_boxes, n * sizeof(csk::detail::Box), cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (uint32_t i = 0; i < n; ++i) {
        csk::detail::Box want;
        float const r = headers[i].radius, e = r + (r + 0x1p14f * r) * 0x1p-21f;
        for (int a = 0; a < 3; ++a) {
            float const l = headers[i].pos[a] - e, h = headers[i].pos[a] + e;
            want.lo[a] = std::max(l - std::abs(l) * 0x1p-23f, -FLT_MAX);
            want.hi[a] = std::min(h + std::abs(h) * 0x1p-23f, FLT_MAX);
            EXPECT_LE(want.lo[a], std::max(headers[i].pos[a] - r, -FLT_MAX));
            EXPECT_GE(want.hi[a], std::min(headers[i].pos[a] + r, FLT_MAX));
        }
        EXPECT_EQ(std::memcmp(&boxes[i], &want, sizeof(want)), 0) << "deposit " << i;
    }
    EXPECT_EQ(boxes[5 * 4].lo[0], -FLT_MAX); // the box of an infinite radius
    EXPECT_EQ(boxes[5 * 4].hi[2], FLT_MAX);
    EXPECT_EQ(cudaFree(d_headers), cudaSuccess);
    EXPECT_EQ(cudaFree(d_boxes), cudaSuccess);
}

// The device cuts beams as the CPU does (beam_cut.h), bit for bit under IEEE arithmetic
// (-fmad=false): pieces, boxes and instances. The inputs include subnormal ends, boxes near the
// limit of cskBeamMapBuild (1.844e18), widths that stop the cut at kMaxPieces, and a beam of
// length 0, whose instance is masked out. 1018 beams, so the last block is partial.
TEST(GpuPieces, AreTheHostsCut) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    std::vector<beam::Header> beams;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    for (float r : {0.0f, 0.25f, 1e-30f, 8e17f})
        for (int i = 0; i < 4; ++i) {
            beam::Header b;
            b.p0 = {u(rng), 1e-40f, -1e18f};
            b.p1 = {u(rng), -1e-40f, 1e18f};
            b.radius = r;
            beams.push_back(b);
        }
    for (int i = 0; i < 1001; ++i) {
        beam::Header b;
        b.p0 = {u(rng), u(rng), u(rng)};
        b.p1 = {u(rng), u(rng), u(rng)};
        b.radius = std::abs(u(rng)) * 0.01f;
        b.cone_slope = i % 2 ? 0.0f : std::abs(u(rng)) * 0.01f;
        beams.push_back(b);
    }
    beam::Header zero = beams.back();
    zero.p1 = zero.p0;
    beams.push_back(zero);
    using csk::detail::Box;
    using csk::detail::Instance;
    Instance proto{};
    proto.sbt_offset = 2;
    proto.mask = 0xFF;
    proto.handle = 7;
    auto const n = static_cast<uint32_t>(beams.size());
    float const k = csk::detail::kOptixPieceWidths;
    beam::Header* d_beams = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_beams), n * sizeof(beam::Header)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_beams, beams.data(), n * sizeof(beam::Header), cudaMemcpyHostToDevice),
              cudaSuccess);
    for (beam::PixelFootprint const f :
         {beam::PixelFootprint{}, {{1.0f, 2.0f, 3.0f}, 1e-3f, 1e-3f}}) {
        std::vector<beam::GpuPiece> want;
        std::vector<Box> want_boxes;
        std::vector<Instance> want_instances;
        for (uint32_t i = 0; i < n; ++i)
            csk::detail::cut(beams[i], f, k, i, [&](beam::Piece const& p) {
                float const pad = csk::detail::cut_pad(beams[i], f, p);
                auto const b = csk::detail::bounds(beams[i], f, p, pad);
                want.push_back({beams[i], p});
                want_boxes.push_back({{b.lo.x, b.lo.y, b.lo.z}, {b.hi.x, b.hi.y, b.hi.z}});
                Instance x = proto;
                if (!csk::detail::obb(beams[i], f, p, pad, x.transform))
                    x.mask = 0;
                want_instances.push_back(x);
            });
        EXPECT_EQ(want_instances.back().mask, 0u);
        uint64_t *d_counts = nullptr, *d_first = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_counts), (n + 1) * sizeof(uint64_t)),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_first), (n + 1) * sizeof(uint64_t)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_counts + n, 0, sizeof(uint64_t)), cudaSuccess);
        ASSERT_EQ(csk::detail::cut_count(d_beams, n, f, k, d_counts, nullptr), cudaSuccess);
        std::size_t bytes = 0;
        void* d_scratch = nullptr;
        ASSERT_EQ(csk::detail::piece_offsets(nullptr, bytes, nullptr, nullptr, n + 1, nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_scratch, bytes), cudaSuccess);
        ASSERT_EQ(csk::detail::piece_offsets(d_scratch, bytes, d_counts, d_first, n + 1, nullptr),
                  cudaSuccess);
        uint64_t total = 0;
        ASSERT_EQ(cudaMemcpy(&total, d_first + n, sizeof(total), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(total, want.size());
        beam::GpuPiece* d_pieces = nullptr;
        Box* d_boxes = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_pieces), total * sizeof(beam::GpuPiece)),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_boxes), total * sizeof(Box)), cudaSuccess);
        ASSERT_EQ(csk::detail::cut_write(d_beams, n, f, k, d_first, d_pieces, d_boxes, nullptr),
                  cudaSuccess);
        std::vector<beam::GpuPiece> got(total);
        std::vector<Box> boxes(total);
        ASSERT_EQ(cudaMemcpy(got.data(), d_pieces, total * sizeof(beam::GpuPiece),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(boxes.data(), d_boxes, total * sizeof(Box), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(got.data(), want.data(), total * sizeof(beam::GpuPiece)), 0);
        EXPECT_EQ(std::memcmp(boxes.data(), want_boxes.data(), total * sizeof(Box)), 0);
        Instance* d_instances = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_instances), total * sizeof(Instance)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_pieces, 0, total * sizeof(beam::GpuPiece)), cudaSuccess);
        ASSERT_EQ(csk::detail::cut_instances(d_beams, n, f, k, d_first, d_pieces, proto,
                                             d_instances, nullptr),
                  cudaSuccess);
        std::vector<Instance> instances(total);
        ASSERT_EQ(cudaMemcpy(got.data(), d_pieces, total * sizeof(beam::GpuPiece),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(instances.data(), d_instances, total * sizeof(Instance),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(got.data(), want.data(), total * sizeof(beam::GpuPiece)), 0);
        EXPECT_EQ(std::memcmp(instances.data(), want_instances.data(), total * sizeof(Instance)),
                  0);
        for (void* p : {static_cast<void*>(d_counts), static_cast<void*>(d_first), d_scratch,
                        static_cast<void*>(d_pieces), static_cast<void*>(d_boxes),
                        static_cast<void*>(d_instances)})
            EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
    EXPECT_EQ(cudaFree(d_beams), cudaSuccess);
}

// Every time-width kernel (one per size of the list of kept images) finds the widths that
// time_width finds on the CPU under FTZ and DAZ, bit for bit over the same tree. The deposits
// tie in distance and in time, and the smaller cap leaves some with too few neighbours in reach.
TEST(GpuTimeWidths, AreTheCpusInEveryKernel) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    using namespace csk::detail;
    uint32_t const n = 3000;
    csk::Device const cpu{csk::DeviceDesc()};
    for (float const spread : {0.0f, 4.0f, 1.0f}) { // 0: apart; else a lattice of spread^3 points
        SCOPED_TRACE(testing::Message() << "spread " << spread);
        std::mt19937 rng(static_cast<uint32_t>(spread));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::vector<PhotonTime> deposit_times(n);
        csk::PhotonDeposits<RgbPhoton> pass(cpu, cpu_desc(false));
        {
            auto b = pass.block(0);
            for (uint32_t i = 0; i < n; ++i) {
                csk::Deposit d;
                for (int a = 0; a < 3; ++a)
                    d.pos[a] = spread ? std::floor(u(rng) * spread) / spread : u(rng);
                d.host_bits = static_cast<uint16_t>(i);
                b.push(d, RgbPhoton{});
                float const t = i % 2 ? u(rng) : (static_cast<float>(rng() % 8) + 0.5f) / 8.0f;
                deposit_times[i] = {t, i % 3 ? 0.0f : 1.0f};
            }
        }
        csk::PhotonMap map(cpu);
        ASSERT_TRUE(map.build(pass, csk::Radius::knn(8))); // built for its tree
        PhotonMapView<RgbPhoton> v = map.view<RgbPhoton>();
        std::vector<PhotonTime> times(n);
        std::vector<PhotonBall> balls(v.balls, v.balls + n);
        for (uint32_t i = 0; i < n; ++i) {
            times[i] = deposit_times[v.host_bits(i)];
            balls[i].radius = time_as_radius(times[i]);
        }
        v.balls = balls.data();
        CSKPhotonMapData md{};
        ASSERT_TRUE(cskPhotonMapGetData(map.get(), &md));
        auto const on_device = [](auto*& to, void const* from, std::size_t bytes) {
            ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&to), bytes), cudaSuccess);
            if (from) {
                ASSERT_EQ(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice), cudaSuccess);
            }
        };
        PhotonBall* d_balls = nullptr;
        PhotonNode* d_nodes = nullptr;
        PhotonBox* d_root = nullptr;
        PhotonTime* d_times = nullptr;
        float* d_radii = nullptr;
        on_device(d_balls, v.balls, n * sizeof(PhotonBall));
        on_device(d_nodes, v.nodes, md.node_count * sizeof(PhotonNode));
        on_device(d_root, &v.root, sizeof(PhotonBox));
        on_device(d_times, nullptr, n * sizeof(PhotonTime));
        on_device(d_radii, nullptr, n * sizeof(float));
        PhotonMapView<unsigned char> dm;
        dm.balls = d_balls;
        dm.nodes = d_nodes;
        dm.n = n;
        for (float const cap2 : {0.5f, 0.04f})
            for (auto const& [N, kept] : {std::pair{17u, 17u},
                                          {65u, 17u},
                                          {65u, 33u},
                                          {101u, 17u},
                                          {101u, 18u},
                                          {101u, 34u},
                                          {129u, 65u},
                                          {201u, 17u},
                                          {201u, 65u}}) {
                SCOPED_TRACE(testing::Message()
                             << "cap2 " << cap2 << " N " << N << " kept " << kept);
                std::vector<TimeNeighbour> nb(N);
                std::vector<TimeImage> images(kept);
                std::vector<PhotonBall> want = balls;
                std::vector<PhotonTime> want_times = times;
                {
                    FtzScope const ftz;
                    for (uint32_t i = 0; i < n; ++i) {
                        float rN = cap2, r2;
                        bool const set =
                            timed(balls[i]) &&
                            time_width(v, i, N, kept, rN, nb.data(),
                                       MaxHeap<TimeImage, uint32_t>{images.data(), kept}, r2,
                                       want_times[i].h);
                        want[i].radius = set ? std::sqrt(r2) : kInfinity;
                    }
                }
                ASSERT_EQ(cudaMemcpy(d_times, times.data(), n * sizeof(PhotonTime),
                                     cudaMemcpyHostToDevice),
                          cudaSuccess);
                ASSERT_EQ(time_radii(d_times, n, d_balls, nullptr), cudaSuccess);
                ASSERT_EQ(
                    time_widths(dm, d_root, N, kept, cap2, d_balls, d_times, d_radii, nullptr),
                    cudaSuccess);
                std::vector<PhotonBall> got(n);
                std::vector<PhotonTime> got_times(n);
                ASSERT_EQ(
                    cudaMemcpy(got.data(), d_balls, n * sizeof(PhotonBall), cudaMemcpyDeviceToHost),
                    cudaSuccess);
                ASSERT_EQ(cudaMemcpy(got_times.data(), d_times, n * sizeof(PhotonTime),
                                     cudaMemcpyDeviceToHost),
                          cudaSuccess);
                EXPECT_EQ(std::memcmp(got.data(), want.data(), n * sizeof(PhotonBall)), 0);
                EXPECT_EQ(std::memcmp(got_times.data(), want_times.data(), n * sizeof(PhotonTime)),
                          0);
            }
        for (void* p :
             {static_cast<void*>(d_balls), static_cast<void*>(d_nodes), static_cast<void*>(d_root),
              static_cast<void*>(d_times), static_cast<void*>(d_radii)})
            EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
}

// Under an IAS, the pieces of a beam map are instances [Wal20] while they fit OptiX's limit of
// instances per IAS, and a GAS of boxes past that limit (here set to 1). Under GAS they are
// always boxes. Each form finds the same pairs, for windows and for points.
TEST(GpuBeamMap, KeepsBoxesPastOptixsInstances) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device const dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    {
        std::mt19937 rng(9);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        csk::BeamDeposits<RgbBeam> pass(dev);
        std::vector<Vec3f> xs; // points near the beams
        {
            auto b = pass.block(0);
            for (int i = 0; i < 300; ++i) {
                beam::Header h;
                h.p0 = {u(rng), u(rng), u(rng)};
                h.p1 = {u(rng), u(rng), u(rng)};
                h.radius = 0.01f + 0.02f * u(rng);
                b.push(h, {});
                xs.push_back(h.p0 + (h.p1 - h.p0) * 0.5f +
                             Vec3f(h.radius * float(i % 3 - 1) * 0.5f));
            }
        }
        csk::BeamMap cpu(dev);
        ASSERT_TRUE(cpu.build(pass));
        std::vector<CSKBeamQuery> qs(256);
        for (CSKBeamQuery& q : qs) {
            Vec3f d{u(rng) - 0.5f, u(rng) - 0.5f, 1.0f};
            d = d / length(d);
            q = {{u(rng), u(rng), -0.5f}, {d.x, d.y, d.z}, 0.0f, 3.0f, u(rng), 0.0f, -1.0f};
        }
        CSKBeamQuery* dq = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&dq), qs.size() * sizeof(CSKBeamQuery)),
                  cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(dq, qs.data(), qs.size() * sizeof(CSKBeamQuery), cudaMemcpyHostToDevice),
            cudaSuccess);
        Vec3f* dx = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&dx), xs.size() * sizeof(Vec3f)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dx, xs.data(), xs.size() * sizeof(Vec3f), cudaMemcpyHostToDevice),
                  cudaSuccess);
        csk::GpuDeviceDesc gd;
        gd.optix_context = optix;
        csk::Device const g(gd);
        ASSERT_TRUE(g);
        auto const pairs = [&](CSKGpuAccel accel, bool instanced, bool points) {
            csk::BeamMapDesc md;
            md.gpu.accel = accel;
            csk::BeamMap m(g, md);
            EXPECT_TRUE(m.upload(cpu));
            EXPECT_EQ(m.view<RgbBeam>().instanced, instanced);
            csk::GpuBeamQueries q;
            q.queries = dq;
            q.count = static_cast<uint32_t>(qs.size());
            csk::GpuQueries pq;
            pq.x = &dx->x;
            pq.x_stride = sizeof(Vec3f);
            pq.count = static_cast<uint32_t>(xs.size());
            csk::GpuPairs p(g);
            std::vector<std::pair<uint32_t, uint32_t>> found;
            auto const take = [&](uint64_t, uint64_t) {
                PairsView const v = p.view();
                std::vector<uint32_t> h(2 * std::size_t{v.count});
                EXPECT_EQ(cudaMemcpy(h.data(), v.pairs, h.size() * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost),
                          cudaSuccess);
                for (std::size_t k = 0; k < h.size(); k += 2)
                    found.emplace_back(h[k], h[k + 1]);
            };
            EXPECT_TRUE(points ? m.find_pairs(pq, p, take) : m.find_pairs(q, p, take));
            std::sort(found.begin(), found.end());
            return found;
        };
        auto const want = pairs(CSK_GPU_ACCEL_IAS, true, false),
                   at = pairs(CSK_GPU_ACCEL_IAS, true, true);
        EXPECT_GT(want.size(), qs.size());
        EXPECT_GT(at.size(), xs.size());
        for (bool const points : {false, true})
            EXPECT_EQ(pairs(CSK_GPU_ACCEL_GAS, false, points), points ? at : want);
        g.get()->gpu->max_instances_per_ias = 1;
        for (bool const points : {false, true})
            EXPECT_EQ(pairs(CSK_GPU_ACCEL_IAS, false, points), points ? at : want);
        EXPECT_EQ(g.error(), CSK_ERROR_NONE);
        EXPECT_EQ(cudaFree(dq), cudaSuccess);
        EXPECT_EQ(cudaFree(dx), cudaSuccess);
    }
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A map with an acceleration structure holds at most OptiX's limit of primitives per GAS (here
// 3), and a map of arrays alone holds more. A refused build on the device leaves the store as it
// was. Beams likewise, counted in pieces: the instances per IAS are also 3, so an IAS map falls
// back to the GAS of boxes.
TEST(GpuPhotonMap, RefusesMoreDepositsThanAGasHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    {
        csk::GpuDeviceDesc gd;
        gd.optix_context = optix;
        csk::Device const g(gd);
        ASSERT_TRUE(g);
        g.get()->gpu->max_primitives_per_gas = g.get()->gpu->max_instances_per_ias = 3;
        csk::Device const dev(csk::DeviceDesc::defaults());
        auto const cpu = [&](uint32_t n) {
            csk::PhotonDeposits<RgbPhoton> pass(dev);
            {
                auto b = pass.block(0);
                for (uint32_t i = 0; i < n; ++i)
                    b.push({{0.1f * static_cast<float>(i), 0.0f, 0.0f}, 0.05f}, {});
            }
            csk::PhotonMap m(dev);
            EXPECT_TRUE(m.build(pass, csk::Radius::deposited()));
            return m;
        };
        csk::PhotonMap const three = cpu(3), four = cpu(4);
        csk::PhotonDeposits<RgbPhoton> dep(g, {.slots = 4});
        {
            PhotonSlots<RgbPhoton> const s = dep.slots();
            std::vector<PhotonHeader> headers(4);
            for (uint32_t i = 0; i < 4; ++i)
                headers[i].pos.x = 0.1f * static_cast<float>(i);
            std::vector<uint8_t> const stored(4, 1);
            ASSERT_EQ(cudaMemcpy(s.headers, headers.data(), 4 * sizeof(PhotonHeader),
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemset(s.records, 0, 4 * sizeof(RgbPhoton)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(s.stored, stored.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_TRUE(dep.compact(4));
        }
        csk::Radius const deposited = csk::Radius::deposited();
        for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE}) {
            csk::PhotonMapDesc md;
            md.gpu.accel = accel;
            csk::PhotonMap m(g, md);
            EXPECT_TRUE(m.upload(three));
            bool const none = accel == CSK_GPU_ACCEL_NONE;
            EXPECT_EQ(m.upload(four), none);
            std::string message;
            EXPECT_EQ(g.error(&message), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
            EXPECT_EQ(m.size(), none ? 4u : 0u);
            if (!none) {
                EXPECT_NE(message.find("(3)"), std::string::npos) << message;
            }
            EXPECT_EQ(m.build(dep.arrays(), deposited), none);
            EXPECT_EQ(g.error(), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
            EXPECT_EQ(m.build(dep, deposited), none);
            EXPECT_EQ(g.error(), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
            EXPECT_EQ(m.size(), none ? 4u : 0u);
            EXPECT_EQ(dep.arrays().count, none ? 0u : 4u);
        }
        if (dev.supports("beams")) {
            auto const beams = [&](uint32_t n, float len) {
                csk::BeamDeposits<RgbBeam> pass(dev);
                {
                    auto b = pass.block(0);
                    for (uint32_t i = 0; i < n; ++i) {
                        beam::Header h;
                        h.p0 = {0.1f * static_cast<float>(i), 0.0f, 0.0f};
                        h.p1 = {0.1f * static_cast<float>(i), len, 0.0f};
                        h.radius = 0.05f;
                        b.push(h, {});
                    }
                }
                csk::BeamMap m(dev);
                EXPECT_TRUE(m.build(pass));
                return m;
            };
            // One piece per beam, except the long beam: 4 pieces at 16 widths each, 8 at 8.
            csk::BeamMap const three_beams = beams(3, 0.3f), four_beams = beams(4, 0.3f),
                               long_beam = beams(1, 3.0f);
            for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE}) {
                csk::BeamMapDesc md;
                md.gpu.accel = accel;
                csk::BeamMap m(g, md);
                EXPECT_TRUE(m.upload(three_beams));
                bool const none = accel == CSK_GPU_ACCEL_NONE;
                EXPECT_EQ(m.upload(four_beams), none);
                EXPECT_EQ(g.error(), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
                EXPECT_EQ(m.size(), none ? 4u : 0u);
                EXPECT_EQ(m.upload(long_beam), none);
                EXPECT_EQ(g.error(), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
            }
        }
    }
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

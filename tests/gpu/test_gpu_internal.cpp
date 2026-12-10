// The GPU device's internals: device memory through the hooks and the budget, its context, the
// library's own CUDA errors, the retained parent and OptiX's limits; the photon map's boxes.
#include <algorithm>
#include <cfloat>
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
// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <causticskit/causticskit_gpu.hpp>

#include <gtest/gtest.h>

#include "beam_cut.h"
#include "devices.h"
#include "gpu/device.h"

CSK_NAMESPACE_USE
using namespace csk;
using csk::detail::DeviceMemory;
using csk::detail::Failure;

namespace {

// What the host's allocator saw.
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

// Plan-m3 2.5 Memory: every byte through the hook and the budget, "memory.bytes" what the hook
// holds; a refusal by either is OUT_OF_MEMORY with a message and charges nothing.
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

// Without hooks, cudaMalloc's failure is the library's, so it is consumed (mr-sanders
// path.cu:367).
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

// Plan-m3 2.5 Errors: a release, which runs from destructors and makes no entry check, frees
// with a host's error pending and leaves it pending, with or without hooks (Open PGL fork
// flat/Fit.cu fitDestroy).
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

// Critic G6: memory lands in the device's context (the host's own, or the primary one)
// whichever the caller has current, and the hooks run in it.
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

// Critic G18: a GPU device keeps its parent alive.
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

// Critic G15: OptiX's limits, read through the host's table at creation.
TEST(GpuDevice, ReadsOptixLimits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    uint32_t primitives = 0, sbt = 0, bits = 0;
    ASSERT_EQ(optixDeviceContextGetProperty(optix,
                                            OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS,
                                            &primitives, sizeof(primitives)),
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
    EXPECT_EQ(g->gpu->max_sbt_offset, sbt);
    EXPECT_GT(bits, 0u);
    EXPECT_EQ(g->gpu->visibility_mask_bits, bits);
    cskReleaseDevice(g);
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
}

// Plan-m3 GL5: the device's boxes are the host's pos -+ r (mr-sanders path_pool.cpp:682-684)
// bit for bit, an infinite radius's at -+FLT_MAX (graft 10), subnormal positions included.
// 1025 deposits, so the last block is partial.
TEST(GpuBoxes, AreTheHostsPosMinusPlusRadius) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    float const inf = std::numeric_limits<float>::infinity();
    std::vector<PhotonNode> nodes;
    for (float r : {0.0f, 0.25f, 1e-30f, 3e38f, FLT_MAX, inf})
        for (Vec3f p : {Vec3f{0.0f, -0.0f, 1.0f}, Vec3f{1.5f, -2.25f, 1e-3f},
                        Vec3f{1e-40f, -1e-40f, 3e38f}, Vec3f{-3e38f, 7.0f, -0.1f}}) {
            PhotonNode n;
            n.pos = p;
            n.radius = r;
            nodes.push_back(n);
        }
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    for (int i = 0; i < 1001; ++i) {
        PhotonNode n;
        n.pos = {u(rng), u(rng), u(rng)};
        n.radius = std::abs(u(rng)) * 0.01f;
        nodes.push_back(n);
    }
    auto const n = static_cast<uint32_t>(nodes.size());
    PhotonNode* d_nodes = nullptr;
    csk::detail::Box* d_boxes = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_nodes), n * sizeof(PhotonNode)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_boxes), n * sizeof(csk::detail::Box)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_nodes, nodes.data(), n * sizeof(PhotonNode), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(csk::detail::photon_boxes(d_nodes, n, d_boxes, nullptr), cudaSuccess);
    std::vector<csk::detail::Box> boxes(n);
    ASSERT_EQ(
        cudaMemcpy(boxes.data(), d_boxes, n * sizeof(csk::detail::Box), cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (uint32_t i = 0; i < n; ++i) {
        csk::detail::Box want;
        for (int a = 0; a < 3; ++a) {
            want.lo[a] = std::max(nodes[i].pos[a] - nodes[i].radius, -FLT_MAX);
            want.hi[a] = std::min(nodes[i].pos[a] + nodes[i].radius, FLT_MAX);
        }
        EXPECT_EQ(std::memcmp(&boxes[i], &want, sizeof(want)), 0) << "node " << i;
    }
    EXPECT_EQ(boxes[5 * 4].lo[0], -FLT_MAX); // an infinite radius's
    EXPECT_EQ(boxes[5 * 4].hi[2], FLT_MAX);
    EXPECT_EQ(cudaFree(d_nodes), cudaSuccess);
    EXPECT_EQ(cudaFree(d_boxes), cudaSuccess);
}

// GM4: the device cuts beams as the host does (beam_cut.h), bit for bit under IEEE arithmetic
// (-fmad=false), each beam's pieces, with its header, and their boxes from its offset: subnormal
// ends, boxes near cskBeamMapBuild's limit (1.844e18), widths so small the cut stops at
// kMaxPieces, cone slopes and a pixel footprint. 1017 beams, so the last block is partial.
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
    using csk::detail::Box;
    auto const n = static_cast<uint32_t>(beams.size());
    float const k = csk::detail::kOptixPieceWidths;
    beam::Header* d_beams = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_beams), n * sizeof(beam::Header)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_beams, beams.data(), n * sizeof(beam::Header), cudaMemcpyHostToDevice),
              cudaSuccess);
    for (beam::PixelFootprint const f : {beam::PixelFootprint{}, {{1.0f, 2.0f, 3.0f}, 1e-3f}}) {
        std::vector<beam::GpuPiece> want;
        std::vector<Box> want_boxes;
        for (uint32_t i = 0; i < n; ++i)
            csk::detail::cut(beams[i], f, k, i, [&](beam::Piece const& p) {
                auto const b =
                    csk::detail::bounds(beams[i], f, p, csk::detail::cut_pad(beams[i], f));
                want.push_back({beams[i], p});
                want_boxes.push_back({{b.lo.x, b.lo.y, b.lo.z}, {b.hi.x, b.hi.y, b.hi.z}});
            });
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
        for (void* p : {static_cast<void*>(d_counts), static_cast<void*>(d_first), d_scratch,
                        static_cast<void*>(d_pieces), static_cast<void*>(d_boxes)})
            EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
    EXPECT_EQ(cudaFree(d_beams), cudaSuccess);
}

// Critic G15: a map with an acceleration structure holds at most OptiX's primitives a GAS, as
// the device read it (here made 3); the arrays alone hold more. Beams likewise, and a build on
// the device (plan-m3 GL9) over a store's arrays or the store, which a refusal leaves as it was.
TEST(GpuPhotonMap, RefusesMoreDepositsThanAGasHolds) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    ASSERT_EQ(optixInit(), OPTIX_SUCCESS);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    OptixDeviceContext optix = nullptr;
    ASSERT_EQ(optixDeviceContextCreate(nullptr, nullptr, &optix), OPTIX_SUCCESS);
    {
        csk::gpu::DeviceDesc gd;
        gd.optix_context = optix;
        csk::gpu::Device const g(gd);
        ASSERT_TRUE(g);
        g.get()->gpu->max_primitives_per_gas = 3;
        csk::Device const dev(csk::DeviceDesc::defaults());
        auto const cpu = [&](uint32_t n) {
            csk::PhotonPass<RgbPhoton> pass(dev);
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
        csk::gpu::Deposits<RgbPhoton> dep(g, 4);
        {
            gpu::DepositSlots<RgbPhoton> const s = dep.slots();
            std::vector<PhotonNode> nodes(4);
            for (uint32_t i = 0; i < 4; ++i)
                nodes[i].pos.x = 0.1f * static_cast<float>(i);
            std::vector<uint8_t> const stored(4, 1);
            ASSERT_EQ(
                cudaMemcpy(s.nodes, nodes.data(), 4 * sizeof(PhotonNode), cudaMemcpyHostToDevice),
                cudaSuccess);
            ASSERT_EQ(cudaMemset(s.records, 0, 4 * sizeof(RgbPhoton)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(s.stored, stored.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_TRUE(dep.compact(4));
        }
        csk::Radius const deposited = csk::Radius::deposited();
        for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE}) {
            csk::gpu::MapDesc md;
            md.accel = accel;
            csk::gpu::PhotonMap m(g, md);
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
            auto const beams = [&](uint32_t n) {
                csk::BeamPass<RgbBeam> pass(dev);
                {
                    auto b = pass.block(0);
                    for (uint32_t i = 0; i < n; ++i) {
                        beam::Header h;
                        h.p0 = {0.1f * static_cast<float>(i), 0.0f, 0.0f};
                        h.p1 = {0.1f * static_cast<float>(i), 0.3f, 0.0f}; // one piece
                        h.radius = 0.05f;
                        b.push(h, {});
                    }
                }
                csk::BeamMap m(dev);
                EXPECT_TRUE(m.build(pass, 0.1f));
                return m;
            };
            csk::BeamMap const three_beams = beams(3), four_beams = beams(4);
            for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_GAS, CSK_GPU_ACCEL_NONE}) {
                csk::gpu::MapDesc md;
                md.accel = accel;
                csk::gpu::BeamMap m(g, md);
                EXPECT_TRUE(m.upload(three_beams));
                bool const none = accel == CSK_GPU_ACCEL_NONE;
                EXPECT_EQ(m.upload(four_beams), none);
                EXPECT_EQ(g.error(), none ? CSK_ERROR_NONE : CSK_ERROR_CAPACITY);
                EXPECT_EQ(m.size(), none ? 4u : 0u);
            }
        }
    }
    EXPECT_EQ(optixDeviceContextDestroy(optix), OPTIX_SUCCESS);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

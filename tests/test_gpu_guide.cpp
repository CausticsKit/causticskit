// csk::Guide on a CUDA device: credits made on the device are collected into a CPU guide, and
// the guide is uploaded, built and updated as on the CPU. Covers memory, refusals and errors.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_credit.h"
#include "gpu_devices.h"

CSK_NAMESPACE_USE

namespace {

constexpr uint32_t kSurface = 1u << CSK_CHANNEL_SURFACE, kBeam = 1u << CSK_CHANNEL_BEAM;

// A Pairs guide: two lights, one infinite, and two casters give 4 pairs of tile_res^2 cells.
csk::Guide built(csk::Device const& d, uint32_t tile_res = 16) {
    std::vector<CSKEmitter> const em{{7, 0}, {9, 1}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 0.5f}, {4, {2.0f, 1.0f, 0.0f}, 0.25f}};
    std::vector<float> const w{1.0f, 2.0f, 3.0f, 4.0f};
    csk::Guide g(d);
    EXPECT_TRUE(g.build(csk::GuideDesc::pairs(em.data(), 2, ca.data(), 2, w.data(), tile_res)));
    return g;
}

CSKGuideData data(csk::Guide const& g) {
    CSKGuideData d{};
    EXPECT_TRUE(cskGuideGetData(g.get(), &d));
    return d;
}

// Expects the emission of a device copy, d, to equal that of the CPU guide, h, bit for bit.
void same_emission(CSKGuideData const& d, CSKGuideData const& h) {
    EXPECT_EQ(d.kind, h.kind);
    EXPECT_EQ(d.n_pairs, h.n_pairs);
    EXPECT_EQ(d.cells, h.cells);
    EXPECT_EQ(d.table_nu, h.table_nu);
    EXPECT_EQ(d.table_nv, h.table_nv);
    EXPECT_EQ(d.table_marg_int, h.table_marg_int);
    EXPECT_EQ(d.power_int, h.power_int);
    EXPECT_EQ(d.n_lights, h.n_lights);
    auto const same = [](void const* device, void const* host, std::size_t bytes) {
        if (!bytes)
            return !device && !host;
        std::vector<unsigned char> v(bytes);
        EXPECT_EQ(cudaMemcpy(v.data(), device, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        return std::memcmp(v.data(), host, bytes) == 0;
    };
    auto const nu = static_cast<std::size_t>(h.table_nu), nv = static_cast<std::size_t>(h.table_nv),
               nl = std::size_t{h.n_lights};
    EXPECT_TRUE(same(d.pairs, h.pairs, h.n_pairs * sizeof(CSKGuidePair)));
    EXPECT_TRUE(same(d.table_func, h.table_func, nu * nv * sizeof(float)));
    EXPECT_TRUE(same(d.table_cdf, h.table_cdf, (nu + 1) * nv * sizeof(float)));
    EXPECT_TRUE(same(d.table_row_int, h.table_row_int, nv * sizeof(float)));
    EXPECT_TRUE(same(d.table_marg_cdf, h.table_marg_cdf, (nv ? nv + 1 : 0) * sizeof(float)));
    EXPECT_TRUE(same(d.power, h.power, nl * sizeof(float)));
    EXPECT_TRUE(same(d.power_cdf, h.power_cdf, (nl ? nl + 1 : 0) * sizeof(float)));
    EXPECT_TRUE(same(d.lights, h.lights, nl * sizeof(uint32_t)));
    EXPECT_TRUE(same(d.infinite, h.infinite, nl));
}

// n credits on both channels, to cells in range and past the range, including the values that
// quantize treats specially: zero, negative, NaN, past 2^32 and +inf.
std::vector<Credit> credits(uint32_t cells, uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 10.0f);
    float const odd[] = {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), 3e12f,
                         std::numeric_limits<float>::infinity()};
    std::vector<Credit> c(n);
    for (Credit& k : c) {
        k.channel = rng() % 2 ? csk::guide::Channel::Beam : csk::guide::Channel::Surface;
        k.id = static_cast<uint32_t>(rng() % (cells + 16));
        float const o = odd[rng() % 5];
        // Clamped values are rare, because two of them fill a cell.
        k.w = rng() % 16 ? u(rng) : o > 1e12f && rng() % 64 ? -1.0f : o;
    }
    return c;
}

// Credits g on the CPU with the credits of `channels`, in reverse order.
void add(csk::Guide const& g, std::vector<Credit> const& c, uint32_t channels = kSurface | kBeam) {
    csk::guide::FeedbackView const f = g.feedback();
    for (auto k = c.rbegin(); k != c.rend(); ++k)
        if (channels >> static_cast<uint32_t>(k->channel) & 1u)
            csk::guide::credit(f, k->channel, k->id, k->w);
}

// The number of cells, over both channels, where the feedback tables of two guides differ.
int differ(csk::Guide const& a, csk::Guide const& b) {
    csk::guide::FeedbackView const x = a.feedback(), y = b.feedback();
    if (x.n != y.n)
        return -1;
    int d = 0;
    for (uint32_t i = 0; i < x.n; ++i)
        d += (x.surface[i] != y.surface[i]) + (x.beam[i] != y.beam[i]);
    return d;
}

// Queues the credits on the stream s through guide::credit (gpu_credit.cu) and makes the CUDA
// device of s current. Frees them at the end of the scope, after the collect that synchronises s.
class Credited {
  public:
    Credited(csk::Guide const& g, std::vector<Credit> const& c, Stream const& s) {
        EXPECT_EQ(cudaSetDevice(s.device), cudaSuccess);
        std::size_t const bytes = c.size() * sizeof(Credit);
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&p_), bytes), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(p_, c.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        queue_credits(g.feedback(), p_, static_cast<uint32_t>(c.size()), s.s);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    Credited(Credited const&) = delete;
    Credited& operator=(Credited const&) = delete;
    ~Credited() { EXPECT_EQ(cudaFree(p_), cudaSuccess); }

  private:
    Credit* p_ = nullptr;
};

} // namespace

// Collecting the credits made on the device gives what the same credits give on the CPU, bit for
// bit and in any order, also channel by channel. A collected table is zeroed.
TEST(GpuGuide, CollectsWhatTheDeviceCredits) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const got = built(cpu), want = built(cpu);
    uint32_t const n = got.feedback().n;
    ASSERT_EQ(n, 4u * 256u);
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(got));
    ASSERT_EQ(gg.feedback().n, n);
    std::vector<Credit> const c = credits(n, 1u << 16, 1);
    {
        Credited const on_device(gg, c, s);
        EXPECT_TRUE(gg.collect(got)); // queued after the credits, on their stream
    }
    add(want, c);
    EXPECT_EQ(differ(got, built(cpu)), 2 * static_cast<int>(n)) << "every cell credited";
    EXPECT_EQ(differ(got, want), 0);

    std::vector<Credit> const c2 = credits(n, 1u << 16, 2);
    {
        Credited const on_device(gg, c2, s);
        EXPECT_TRUE(gg.collect(got, kBeam));
    }
    add(want, c2, kBeam);
    EXPECT_EQ(differ(got, want), 0);
    EXPECT_TRUE(gg.collect(got, kSurface)); // the surface credits stayed on the device
    add(want, c2, kSurface);
    EXPECT_EQ(differ(got, want), 0);
    EXPECT_TRUE(gg.collect(got));
    EXPECT_EQ(differ(got, want), 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A discard (as when a render restarts) adds nothing, and the tables take credits after it.
TEST(GpuGuide, DiscardAddsNothing) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const got = built(cpu), want = built(cpu);
    uint32_t const n = got.feedback().n;
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(got, CSK_GPU_GUIDE_FEEDBACK));
    {
        Credited const on_device(gg, credits(n, 1u << 12, 3), s);
        EXPECT_TRUE(gg.discard());
        EXPECT_TRUE(gg.collect(got));
    }
    EXPECT_EQ(differ(got, want), 0);
    std::vector<Credit> const c = credits(n, 1u << 12, 4);
    {
        Credited const on_device(gg, c, s);
        EXPECT_TRUE(gg.collect(got));
    }
    add(want, c);
    EXPECT_EQ(differ(got, want), 0);
}

// GPU devices on CUDA devices a and b, each with its own stream and guide, collect into one CPU
// guide with the same result in either order. Each call is made with b's context current and
// leaves it current. The parent accounts for both CPU copies, and each device for its own tables.
static void collect_alike(int a, int b) {
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const want = built(cpu);
    std::array<csk::Guide, 2> const got{built(cpu), built(cpu)};
    uint32_t const n = want.feedback().n;
    double const tables = 2.0 * n * sizeof(uint64_t);
    csk::DeviceDesc pd;
    pd.memory_budget = 0;
    csk::Device const parent(pd);
    Stream sa(a), sb(b);
    CUcontext const caller = current();
    csk::Device const da = on(sa, &parent), db = on(sb, &parent);
    csk::Guide ga(da), gb(db);
    ASSERT_TRUE(ga.upload(want, CSK_GPU_GUIDE_FEEDBACK));
    ASSERT_TRUE(gb.upload(want, CSK_GPU_GUIDE_FEEDBACK));
    EXPECT_EQ(current(), caller);
    EXPECT_EQ(parent.stat("memory.bytes"), 2 * tables);
    EXPECT_EQ(da.stat("memory.bytes"), tables);
    EXPECT_EQ(db.stat("memory.bytes"), tables);
    std::vector<Credit> const ca = credits(n, 1u << 15, 5), cb = credits(n, 1u << 15, 6);
    for (std::size_t a_first = 0; a_first < 2; ++a_first) {
        Credited const on_a(ga, ca, sa), on_b(gb, cb, sb);
        csk::Guide& first = a_first ? ga : gb;
        csk::Guide& second = a_first ? gb : ga;
        EXPECT_TRUE(first.collect(got[a_first]));
        EXPECT_TRUE(second.collect(got[a_first]));
        EXPECT_EQ(current(), caller);
    }
    add(want, ca);
    add(want, cb);
    EXPECT_EQ(differ(got[0], want), 0);
    EXPECT_EQ(differ(got[1], want), 0);
    EXPECT_TRUE(ga.discard());
    ga = csk::Guide(); // released
    EXPECT_EQ(current(), caller);
    EXPECT_EQ(parent.stat("memory.bytes"), tables);
    EXPECT_EQ(da.stat("memory.bytes"), 0.0);
    EXPECT_EQ(db.stat("memory.bytes"), tables);
}

TEST(GpuGuide, TwoDevicesOnOneGpuCollectAlike) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    collect_alike(0, 0);
}

TEST(GpuGuide, TwoGpusCollectAlike) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    collect_alike(0, 1);
}

// An upload with nothing to copy, and a collect or discard with no tables, make no CUDA call, so
// a host's pending error neither fails them nor is cleared. The tables are zeroed only when
// allocated, so credits made before an update of the guide are collected after it.
TEST(GpuGuide, UploadsWithNothingToCopyMakeNoCudaCall) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide g = built(cpu);
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev), none(gdev);
    ASSERT_TRUE(gg.upload(g));
    CSKGuideData const first = data(gg);
    EXPECT_EQ(first.generation, data(g).generation);
    Credited const on_device(gg, {{csk::guide::Channel::Surface, 5, 1.0f}}, s);

    ASSERT_TRUE(host_error());
    EXPECT_TRUE(gg.upload(g));
    EXPECT_TRUE(none.collect(g));
    EXPECT_TRUE(none.discard());
    EXPECT_TRUE(none.upload(csk::Guide(cpu))); // unbuilt: generation 0 and no cells, like `none`
    ASSERT_TRUE(g.update(1));                  // a generation the GPU guide has not copied
    EXPECT_TRUE(gg.upload(g, CSK_GPU_GUIDE_FEEDBACK));
    std::string m;
    EXPECT_FALSE(gg.upload(g, CSK_GPU_GUIDE_EMISSION)); // it copies, so it finds the error first
    EXPECT_EQ(gdev.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(data(gg).generation, first.generation); // and does nothing
    EXPECT_EQ(data(gg).pairs, first.pairs);
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);

    EXPECT_TRUE(gg.upload(g));
    EXPECT_EQ(data(gg).generation, data(g).generation);
    EXPECT_TRUE(gg.collect(g));
    uint64_t const* const surface = g.feedback().surface;
    ASSERT_NE(surface, nullptr);
    EXPECT_EQ(surface[5], csk::guide::quantize(1.0f));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// The uploaded emission equals the arrays of the CPU guide (Pairs or Power), and the GPU device
// accounts for it. A refused upload leaves the guide empty, and a retry copies the emission.
TEST(GpuGuide, EmissionIsTheGuidesArrays) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide pairs = built(cpu);
    std::vector<Credit> const c = credits(pairs.feedback().n, 1u << 12, 7);
    add(pairs, c);
    ASSERT_TRUE(pairs.update(1)); // so that credits have shaped the table
    std::vector<CSKEmitter> const em{{7, 0}, {8, 1}, {9, 0}};
    std::vector<float> const powers{1.0f, 5.0f, 2.0f};
    csk::Guide power(cpu);
    ASSERT_TRUE(power.build(csk::GuideDesc::power(em.data(), 3, powers.data())));
    Stream s;
    csk::Device gdev = on(s);
    for (csk::Guide const* g : {&pairs, &power}) {
        csk::Guide gg(gdev);
        ASSERT_TRUE(gdev.set_memory_budget(1));
        EXPECT_FALSE(gg.upload(*g, CSK_GPU_GUIDE_EMISSION));
        EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
        EXPECT_EQ(data(gg).generation, 0u);
        EXPECT_EQ(gg.view().n_pairs + gg.view().n_lights, 0u);
        EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
        ASSERT_TRUE(gdev.set_memory_budget(0));
        ASSERT_TRUE(gg.upload(*g, CSK_GPU_GUIDE_EMISSION));
        EXPECT_GT(gdev.stat("memory.bytes"), 0.0);
        CSKGuideData const h = data(*g), d = data(gg);
        EXPECT_EQ(d.generation, h.generation);
        EXPECT_EQ(d.n_feedback, 0u);
        same_emission(d, h);
    }
    EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A refused upload of a guide with another cell count over existing parts leaves the GPU guide
// empty, with no stale table count or emission pointer, and a retry makes the new tables.
TEST(GpuGuide, RefusedUploadOverTablesLeavesThemEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const g = built(cpu), small = built(cpu, 8), want = built(cpu, 8);
    Stream s;
    csk::Device gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(g));
    ASSERT_TRUE(gdev.set_memory_budget(1));
    EXPECT_FALSE(gg.upload(small)); // refused at the emission, which is allocated before the tables
    EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
    csk::guide::FeedbackView const f = gg.feedback();
    EXPECT_EQ(f.n, 0u);
    EXPECT_EQ(f.surface, nullptr);
    EXPECT_EQ(f.beam, nullptr);
    EXPECT_EQ(data(gg).generation, 0u);
    EXPECT_EQ(gg.view().pairs, nullptr);
    EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
    EXPECT_TRUE(gg.collect(g)); // no tables: nothing to add, no CUDA call

    ASSERT_TRUE(gdev.set_memory_budget(0));
    ASSERT_TRUE(gg.upload(small));
    uint32_t const n = small.feedback().n;
    EXPECT_EQ(n, 4u * 64u);
    EXPECT_EQ(gg.feedback().n, n);
    EXPECT_EQ(data(gg).generation, data(small).generation);
    std::vector<Credit> const c = credits(n, 1u << 12, 8);
    {
        Credited const on_device(gg, c, s);
        EXPECT_TRUE(gg.collect(small));
    }
    add(want, c);
    EXPECT_EQ(differ(small, want), 0);
    EXPECT_EQ(differ(g, built(cpu)), 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// The parent owns and accounts for the CPU copy of the tables. A refusal by the parent leaves
// the GPU guide empty. A GPU device without a parent accounts only for its device tables.
TEST(GpuGuide, HostCopyIsTheParents) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults()); // the CPU guide may be on any CPU device
    csk::Guide const g = built(cpu);
    uint32_t const n = g.feedback().n;
    double const tables = 2.0 * n * sizeof(uint64_t);
    csk::DeviceDesc pd;
    pd.memory_budget = 0;
    csk::Device parent(pd);
    Stream s;
    csk::Device gdev = on(s, &parent);
    {
        csk::Guide gg(gdev);
        ASSERT_TRUE(gg.upload(g, CSK_GPU_GUIDE_FEEDBACK));
        EXPECT_EQ(parent.stat("memory.bytes"), tables);
        EXPECT_EQ(gdev.stat("memory.bytes"), tables);
    }
    EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
    EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);

    csk::Guide gg(gdev);
    ASSERT_TRUE(parent.set_memory_budget(static_cast<int64_t>(tables) - 1));
    std::string m;
    EXPECT_FALSE(gg.upload(g));
    EXPECT_EQ(gdev.error(&m), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_NE(m.find("on the host"), std::string::npos) << m;
    EXPECT_EQ(gg.feedback().n, 0u);
    EXPECT_EQ(data(gg).generation, 0u); // the emission being copied is dropped too
    EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
    EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(parent.set_memory_budget(0));
    EXPECT_TRUE(gg.upload(g));
    EXPECT_EQ(gg.feedback().n, n);
    EXPECT_EQ(parent.stat("memory.bytes"), tables);
    EXPECT_GT(gdev.stat("memory.bytes"), tables);

    csk::Device const orphan = on(s);
    csk::Guide go(orphan);
    EXPECT_TRUE(go.upload(g, CSK_GPU_GUIDE_FEEDBACK));
    EXPECT_EQ(orphan.stat("memory.bytes"), tables);
}

// Each allocation of an upload is refused in turn (the emission, the parent's CPU copy of the
// tables, and the tables): the guide is left empty with every byte returned, and the next upload
// succeeds. Collect allocates nothing. Also run with every later allocation refused.
TEST(GpuGuide, EachRefusalLeavesItEmpty) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    Refuser r;
    csk::Device const parent = r.parent();
    Stream s;
    csk::Device const gdev = on(s, &parent, &r);
    for (bool const persistent : {false, true}) {
        r.persistent = persistent;
        csk::Guide const g = built(cpu);
        csk::Guide gg(gdev);
        auto const empty = [&] {
            EXPECT_EQ(data(gg).generation, 0u);
            EXPECT_EQ(gg.view().pairs, nullptr);
            EXPECT_EQ(gg.feedback().n, 0u);
            EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
            EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
            EXPECT_EQ(r.allocs, r.frees);
        };
        EXPECT_EQ(each_refusal(r, gdev, [&] { return gg.upload(g); }, empty), 3);
        EXPECT_EQ(data(gg).generation, data(g).generation);
        EXPECT_EQ(gg.feedback().n, g.feedback().n);
        std::vector<Credit> const c = credits(g.feedback().n, 1u << 12, 9);
        Credited const on_device(gg, c, s);
        EXPECT_EQ(each_refusal(r, gdev, [&] { return gg.collect(g); }, [] {}), 0);
        csk::Guide const want = built(cpu);
        add(want, c);
        EXPECT_EQ(differ(g, want), 0);
    }
}

// Collect refuses a guide with another cell count before it touches the tables, so the credits
// stay for the right guide. It also refuses unknown parts and channels, and null or GPU guides.
TEST(GpuGuide, RefusesWhatItCannotCollect) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const g = built(cpu), other = built(cpu, 8);
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(g));
    Credited const on_device(gg, {{csk::guide::Channel::Beam, 9, 2.0f}}, s);
    EXPECT_FALSE(gg.collect(other));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(gg.collect(g, 4u));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(cskGuideCollect(gg.get(), nullptr, kSurface));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(gg.upload(g, 8u));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(cskGuideUpload(gg.get(), nullptr, CSK_GPU_GUIDE_EMISSION));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    csk::Guide const on_gpu(gdev);
    EXPECT_FALSE(gg.upload(on_gpu));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(gg.collect(on_gpu));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_TRUE(gg.collect(g));
    uint64_t const* const beam = g.feedback().beam;
    ASSERT_NE(beam, nullptr);
    EXPECT_EQ(beam[9], csk::guide::quantize(2.0f));
    EXPECT_TRUE(csk::Guide(gdev).collect(g)); // no tables: nothing to add
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// The arrays of the table of a guide, read from the device or from a CPU guide.
struct Table {
    std::vector<float> func, cdf, row_int, marg_cdf;
    float marg_int;
};
Table table(CSKGuideData const& d, bool device) {
    auto const nu = static_cast<std::size_t>(d.table_nu), nv = static_cast<std::size_t>(d.table_nv);
    auto const get = [&](float const* p, std::size_t n) {
        std::vector<float> v(n);
        if (device)
            EXPECT_EQ(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        else
            std::copy(p, p + n, v.begin());
        return v;
    };
    return {get(d.table_func, nu * nv), get(d.table_cdf, (nu + 1) * nv), get(d.table_row_int, nv),
            get(d.table_marg_cdf, nv + 1), d.table_marg_int};
}

// The largest relative difference between the values of two tables.
float differs(Table const& a, Table const& b) {
    float most = std::abs(a.marg_int - b.marg_int) / b.marg_int;
    auto const each = [&](std::vector<float> const& x, std::vector<float> const& y) {
        EXPECT_EQ(x.size(), y.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            if (x[i] != y[i])
                most = (std::max)(most, std::abs(x[i] - y[i]) / std::abs(y[i]));
    };
    each(a.func, b.func);
    each(a.cdf, b.cdf);
    each(a.row_int, b.row_int);
    each(a.marg_cdf, b.marg_cdf);
    return most;
}

// An update of a GPU guide matches the CPU update with the same credits [CK20 eqs. 6-7]: bit for
// bit while nothing has been seen (the priors), and within 1e-6 afterwards, because one sum is
// taken in another order.
// At 128 x 128 cells per pair, CUB's reductions span blocks and the 512 rows of the marginal
// span two blocks of build_cdf_1d.
TEST(GpuGuide, UpdatesAsTheCpuDoes) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t kAll =
        CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK | CSK_GPU_GUIDE_VISIBILITY;
    csk::Device cpu(csk::DeviceDesc::defaults());
    Refuser r;
    csk::Device const parent = r.parent();
    Stream s;
    csk::Device const gdev = on(s, &parent, &r);
    for (uint32_t const res : {16u, 100u}) { // 100: 400 rows, a partial last block of the marginal
        csk::Guide want = built(cpu, res);
        csk::Guide gg(gdev);
        ASSERT_TRUE(gg.upload(want, kAll));
        ASSERT_TRUE(gg.update(1));
        ASSERT_TRUE(want.update(1));
        EXPECT_EQ(differs(table(data(gg), true), table(data(want), false)), 0.0f) << res;
    }
    csk::Guide want = built(cpu);
    uint32_t const n = want.feedback().n;
    add(want, credits(n, 1u << 12, 11));
    ASSERT_TRUE(want.update(1));
    csk::Guide gg(gdev);
    auto const empty = [&] {
        EXPECT_EQ(data(gg).generation, 0u);
        EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
    };
    // The emission, the parent's CPU copy of the tables, the tables and the visibility.
    EXPECT_EQ(each_refusal(r, gdev, [&] { return gg.upload(want, kAll); }, empty), 4);
    for (uint32_t pass = 2; pass < 5; ++pass) {
        SCOPED_TRACE(testing::Message() << "pass " << pass);
        uint32_t const generation = data(gg).generation;
        std::vector<Credit> const c =
            pass == 3 ? std::vector<Credit>{} : credits(n, 1u << 14, pass);
        if (!c.empty()) {
            Credited const on_device(gg, c, s);
            EXPECT_EQ(each_refusal(r, gdev, [&] { return gg.update(pass); }, [] {}), 0);
        } else {
            EXPECT_TRUE(gg.update(pass));
        }
        add(want, c);
        ASSERT_TRUE(want.update(pass));
        EXPECT_GT(data(gg).generation, generation);
        EXPECT_LE(differs(table(data(gg), true), table(data(want), false)), 1e-6f);
        std::vector<uint64_t> fb(2 * std::size_t{n});
        ASSERT_EQ(cudaMemcpy(fb.data(), gg.feedback().surface, fb.size() * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(fb, std::vector<uint64_t>(fb.size(), 0));
    }
    ASSERT_TRUE(host_error()); // so a copy would fail
    EXPECT_TRUE(gg.upload(want, CSK_GPU_GUIDE_VISIBILITY));
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    {
        csk::Guide big = built(cpu, 128);
        csk::Guide gb(gdev);
        ASSERT_TRUE(gb.upload(big, kAll));
        uint32_t const nb = big.feedback().n;
        for (uint32_t pass = 1; pass < 3; ++pass) {
            std::vector<Credit> const c = credits(nb, 1u << 16, 20 + pass);
            Credited const on_device(gb, c, s);
            ASSERT_TRUE(gb.update(pass));
            add(big, c);
            ASSERT_TRUE(big.update(pass));
            EXPECT_LE(differs(table(data(gb), true), table(data(big), false)), 1e-6f);
        }
    }

    auto const refused = [&](csk::Guide& g) {
        EXPECT_FALSE(g.update(5));
        EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_OPERATION);
    };
    EXPECT_FALSE(gg.update(0));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    ASSERT_TRUE(want.update(5));
    ASSERT_TRUE(gg.upload(want, CSK_GPU_GUIDE_EMISSION)); // drops the visibility
    refused(gg);
    ASSERT_TRUE(gg.upload(want, CSK_GPU_GUIDE_VISIBILITY)); // of the emission's generation
    EXPECT_TRUE(gg.update(6));
    ASSERT_TRUE(gg.upload(built(cpu, 8), CSK_GPU_GUIDE_FEEDBACK));
    refused(gg);
    csk::Guide plain(gdev);
    ASSERT_TRUE(plain.upload(want));
    refused(plain);
    std::vector<CSKEmitter> const em{{7, 0}};
    float const one = 1.0f;
    csk::Guide power(cpu);
    ASSERT_TRUE(power.build(csk::GuideDesc::power(em.data(), 1, &one)));
    csk::Guide powered(gdev);
    ASSERT_TRUE(powered.upload(power, kAll));
    EXPECT_TRUE(powered.update(5));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A build on a GPU device equals a CPU build followed by an upload of every part, bit for bit
// in the emission, for Pairs and Power. The guide then collects, updates and resets as an
// uploaded copy does, and a refused allocation or an invalid desc leaves it empty.
TEST(GpuGuide, BuildsAsTheCpuDoes) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    Refuser r;
    csk::Device const parent = r.parent();
    Stream s;
    csk::Device const gdev = on(s, &parent, &r);
    std::vector<CSKEmitter> const em{{7, 0}, {9, 1}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 0.5f}, {4, {2.0f, 1.0f, 0.0f}, 0.25f}};
    std::vector<float> const w{1.0f, 0.0f, 3.0f, 4.0f}, powers{1.0f, 5.0f}, negative{-1.0f, 1.0f};
    csk::GuideDesc const pairs = csk::GuideDesc::pairs(em.data(), 2, ca.data(), 2, w.data(), 100),
                         power = csk::GuideDesc::power(em.data(), 2, powers.data());
    auto const empty = [&](csk::Guide const& g) {
        EXPECT_EQ(data(g).generation, 0u);
        EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
        EXPECT_EQ(parent.stat("memory.bytes"), 0.0);
    };
    for (csk::GuideDesc const* desc : {&pairs, &power}) {
        bool const is_pairs = desc == &pairs;
        SCOPED_TRACE(testing::Message() << "pairs " << is_pairs);
        csk::Guide want(cpu);
        ASSERT_TRUE(want.build(*desc));
        csk::Guide gg(gdev);
        // Pairs: the parent's CPU pairs, the emission, the tables and the visibility (4). Power:
        // the parent's four CPU arrays and the emission (5).
        EXPECT_EQ(each_refusal(
                      r, gdev, [&] { return gg.build(*desc); }, [&] { empty(gg); }),
                  is_pairs ? 4 : 5);
        CSKGuideData const d = data(gg), h = data(want);
        EXPECT_GT(d.generation, h.generation);
        EXPECT_EQ(d.n_feedback, h.n_feedback);
        same_emission(d, h);
        uint32_t const generation = d.generation;
        ASSERT_TRUE(gg.reset());
        EXPECT_GT(data(gg).generation, generation);
        if (!is_pairs)
            continue;
        EXPECT_EQ(h.n_pairs, 3u);
        uint32_t const n = h.n_feedback;
        {
            csk::Guide got(cpu), sums(cpu);
            ASSERT_TRUE(got.build(*desc));
            ASSERT_TRUE(sums.build(*desc));
            std::vector<Credit> const c = credits(n, 1u << 12, 5);
            Credited const on_device(gg, c, s);
            double const before = parent.stat("memory.bytes");
            // The first collect of a built guide makes the parent's CPU copy of the tables.
            EXPECT_EQ(each_refusal(r, gdev, [&] { return gg.collect(got); }, [] {}), 1);
            EXPECT_EQ(parent.stat("memory.bytes"), before + 16.0 * n);
            add(sums, c);
            EXPECT_EQ(differ(got, sums), 0);
        }
        std::vector<Credit> const c = credits(n, 1u << 12, 3);
        {
            Credited const on_device(gg, c, s);
            ASSERT_TRUE(gg.update(1));
        }
        add(want, c);
        ASSERT_TRUE(want.update(1));
        EXPECT_LE(differs(table(data(gg), true), table(data(want), false)), 1e-6f);
        {
            Credited const on_device(gg, c, s); // a reset drops them
            ASSERT_TRUE(gg.reset());
        }
        add(want, c);
        ASSERT_TRUE(want.reset());
        same_emission(data(gg), data(want));
        std::vector<uint64_t> fb(2 * std::size_t{n});
        ASSERT_EQ(cudaMemcpy(fb.data(), gg.feedback().surface, fb.size() * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(fb, std::vector<uint64_t>(fb.size(), 0));
    }
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.build(power));
    EXPECT_FALSE(gg.build(csk::GuideDesc::power(em.data(), 2, negative.data())));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    empty(gg);
    ASSERT_TRUE(gg.build(power));
    EXPECT_FALSE(cskGuideBuild(gg.get(), nullptr));
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_ARGUMENT);
    empty(gg);
    EXPECT_FALSE(gg.reset());
    EXPECT_EQ(gdev.error(), CSK_ERROR_INVALID_OPERATION);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// On a GPU, GuideDesc::caster_free builds the same guide as the desc written by hand, and both
// equal the CPU guide bit for bit (Guide.CasterFreeIsTheHandBuiltDesc).
TEST(GpuGuide, CasterFreeIsTheHandBuiltDesc) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    Stream s;
    csk::Device const gdev = on(s);
    std::vector<float> const w{1.0f, 0.0f, 2.5f, 5.0f};
    std::vector<CSKEmitter> const em{{0, 0}, {1, 0}, {2, 0}, {3, 0}};
    CSKCaster const sphere{csk::kNone, {0.0f, 0.0f, 0.0f}, std::numeric_limits<float>::infinity()};
    csk::GuideDesc const by_hand = csk::GuideDesc::pairs(em.data(), 4, &sphere, 1, w.data(), 8);
    csk::Guide want(cpu);
    ASSERT_TRUE(want.build(by_hand));
    for (bool named : {true, false}) {
        SCOPED_TRACE(testing::Message() << "named " << named);
        csk::Guide gg(gdev);
        ASSERT_TRUE(gg.build(named ? csk::GuideDesc::caster_free(w.data(), 4, 8) : by_hand));
        CSKGuideData const d = data(gg), h = data(want);
        EXPECT_EQ(d.n_feedback, h.n_feedback);
        same_emission(d, h);
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// The photons per pass size the tiles of a GPU guide as on the CPU, bit for bit
// (Guide.PhotonsAPassSizeTheTiles). A guide past 2^31 - 2 cells is refused and left empty.
TEST(GpuGuide, PhotonsAPassSizeTheTilesAsOnTheCpu) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    Stream s;
    csk::Device const gdev = on(s);
    std::vector<CSKEmitter> const em{{7, 0}, {9, 1}};
    std::vector<CSKCaster> const ca{{3, {0.0f, 0.0f, 0.0f}, 0.5f}, {4, {2.0f, 1.0f, 0.0f}, 0.25f}};
    std::vector<float> const w{1.0f, 0.0f, 3.0f, 4.0f}; // 3 pairs: N / 12 cells per pair
    csk::Guide gg(gdev);
    std::array<std::array<uint64_t, 3>, 3> const cases{
        {{16, 12 * 25, 5}, {0, 12 * 17 * 17, 16}, {0xFFFFFFFFu, 12 * 100 * 100, 100}}};
    for (auto const& [tile_res, n_photons, res] : cases) {
        SCOPED_TRACE(testing::Message() << tile_res << " " << n_photons);
        csk::GuideDesc d = csk::GuideDesc::pairs(em.data(), 2, ca.data(), 2, w.data(),
                                                 static_cast<uint32_t>(tile_res));
        d.n_photons = n_photons;
        csk::Guide want(cpu);
        ASSERT_TRUE(want.build(d));
        ASSERT_TRUE(gg.build(d));
        CSKGuideData const g = data(gg), h = data(want);
        EXPECT_EQ(static_cast<uint64_t>(g.table_nu), res);
        EXPECT_EQ(g.n_feedback, h.n_feedback);
        same_emission(g, h);
    }
    csk::GuideDesc d = csk::GuideDesc::pairs(em.data(), 2, ca.data(), 2, w.data(), 0xFFFFFFFFu);
    d.n_photons = ~uint64_t{0};
    EXPECT_FALSE(gg.build(d));
    EXPECT_EQ(gdev.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(data(gg).generation, 0u);
    EXPECT_EQ(gdev.stat("memory.bytes"), 0.0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// With a host's CUDA error pending, a collect fails with CSK_ERROR_DEVICE and leaves the error
// pending and the credits in place. A collect of no channels makes no CUDA call and succeeds.
TEST(GpuGuide, CollectLeavesAnErrorNotItsOwn) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const g = built(cpu), want = built(cpu);
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(g));
    std::vector<Credit> const c = credits(g.feedback().n, 1u << 12, 10);
    Credited const on_device(gg, c, s);
    ASSERT_TRUE(host_error());
    EXPECT_TRUE(gg.collect(g, 0));
    std::string m;
    EXPECT_FALSE(gg.collect(g));
    EXPECT_EQ(gdev.error(&m), CSK_ERROR_DEVICE);
    EXPECT_NE(m.find("pending"), std::string::npos) << m;
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(differ(g, want), 0);
    EXPECT_TRUE(gg.collect(g));
    add(want, c);
    EXPECT_EQ(differ(g, want), 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Collects from another thread while the stream runs credit kernels, each launch ordered before
// or after each collect by a mutex, as cskGuideCollect requires. After a final collect the CPU
// guide has every credit exactly, including those a CPU thread made meanwhile.
TEST(GpuGuide, CollectsFromAnotherThreadDuringRendering) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const got = built(cpu), want = built(cpu);
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(got));
    csk::guide::FeedbackView const f = gg.feedback();
    std::vector<Credit> const c = credits(f.n, 1u << 16, 11);
    Credit* d = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d), c.size() * sizeof(Credit)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d, c.data(), c.size() * sizeof(Credit), cudaMemcpyHostToDevice),
              cudaSuccess);
    int const launches = 200, collects = 50;
    std::mutex order;
    std::condition_variable turn;
    int launched = 0, collected = 0; // guarded by `order`
    std::atomic<bool> collecting{true};
    int host_rounds = 0;
    std::thread host([&] {
        for (; collecting.load(std::memory_order_relaxed); ++host_rounds)
            add(got, c);
    });
    std::thread render([&] {
        EXPECT_EQ(cudaSetDevice(s.device), cudaSuccess);
        for (int i = 0; i < launches; ++i) {
            std::unique_lock<std::mutex> lock(order);
            turn.wait(lock, [&] { return collected >= i / 4; });
            queue_credits(f, d, static_cast<uint32_t>(c.size()), s.s);
            ++launched;
            turn.notify_one();
        }
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    });
    for (int i = 0; i < collects; ++i) {
        std::unique_lock<std::mutex> lock(order);
        turn.wait(lock, [&] { return launched >= 4 * i + 4; });
        EXPECT_TRUE(gg.collect(got));
        ++collected;
        turn.notify_one();
    }
    render.join();
    collecting = false;
    host.join();
    EXPECT_TRUE(gg.collect(got));
    for (int i = 0; i < launches + host_rounds; ++i)
        add(want, c);
    EXPECT_EQ(differ(got, want), 0);
    EXPECT_EQ(cudaFree(d), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Credits that cross 2^64 - 1 from many warps at once, and a collect that crosses it again,
// stop there (guide.h atomic_add). Cells that do not reach it stay exact.
TEST(GpuGuide, CreditsAndCollectsSaturate) {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    uint64_t constexpr top = std::numeric_limits<uint64_t>::max();
    uint64_t const q = csk::guide::quantize(1e4f);
    auto const add = [&](uint64_t a, uint64_t b) { return a > top - b ? top : a + b; };
    csk::Device cpu(csk::DeviceDesc::defaults());
    csk::Guide const g = built(cpu);
    uint32_t const n = g.feedback().n;
    Stream s;
    csk::Device const gdev = on(s);
    csk::Guide gg(gdev);
    ASSERT_TRUE(gg.upload(g));
    // 8192 credits of 1e4 go to each of cells 0-7. On the device, cells 0-3 start 1000 to 4000
    // credits below 2^64 - 1. On the CPU, the odd cells among 0-15 start one credit below it.
    std::vector<Credit> c(1u << 16);
    for (uint32_t k = 0; k < c.size(); ++k)
        c[k] = {csk::guide::Channel::Surface, k % 8, 1e4f};
    std::vector<uint64_t> dev(n), host(n), want(n);
    for (uint32_t i = 0; i < 16; ++i) {
        dev[i] = i < 4 ? top - (i + 1) * 1000 * q : 0;
        host[i] = i % 2 ? top - q : 0;
        want[i] = add(host[i], add(dev[i], i < 8 ? 8192 * q : 0));
    }
    EXPECT_EQ(
        cudaMemcpy(gg.feedback().surface, dev.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    std::copy(host.begin(), host.end(), g.feedback().surface);
    {
        Credited const on_device(gg, c, s);
        EXPECT_TRUE(gg.collect(g));
    }
    csk::guide::FeedbackView const f = g.feedback();
    EXPECT_EQ(std::vector<uint64_t>(f.surface, f.surface + n), want);
    EXPECT_EQ(std::vector<uint64_t>(f.beam, f.beam + n), std::vector<uint64_t>(n));
}

// A measurement, run only if CSK_TEST_CREDIT_TIMING is set to the number of rounds: times the
// add of guide::credit against the compare-and-swap add of gpu_credit.cu, in ABBA order, after
// checking that both give the same sums and that the compare-and-swap add stops at UINT64_MAX.
TEST(GpuGuide, TimesSaturatingCredits) {
    char const* const rounds = std::getenv("CSK_TEST_CREDIT_TIMING");
    if (!rounds)
        GTEST_SKIP() << "a measurement: set CSK_TEST_CREDIT_TIMING to its rounds";
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    uint32_t constexpr n = 1u << 20, m = 1u << 22, launches = 10; // cells, credits per launch
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<Credit> c(m);
    for (Credit& k : c)
        k = {csk::guide::Channel::Surface, static_cast<uint32_t>(std::pow(u(rng), 3.0f) * n),
             3.0f * u(rng)};
    Stream s;
    uint64_t* x = nullptr;
    Credit* d = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&x), 2 * n * sizeof(uint64_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d), m * sizeof(Credit)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d, c.data(), m * sizeof(Credit), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemset(x, 0, 2 * n * sizeof(uint64_t)), cudaSuccess);
    csk::guide::FeedbackView const lib{x, x, n}, cas{x + n, x + n, n};
    auto const read = [&](uint64_t const* p) {
        std::vector<uint64_t> v(n);
        EXPECT_EQ(cudaStreamSynchronize(s.s), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(v.data(), p, n * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return v;
    };
    queue_credits(lib, d, m, s.s);
    queue_credits(cas, d, m, s.s, true);
    std::vector<uint64_t> const sum = read(x);
    EXPECT_EQ(read(x + n), sum);
    std::vector<uint64_t> near(n, UINT64_MAX - 1);
    EXPECT_EQ(cudaMemcpy(x + n, near.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    queue_credits(cas, d, m, s.s, true);
    near = read(x + n);
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; ++i)
        wrong += near[i] != (sum[i] ? UINT64_MAX : UINT64_MAX - 1);
    EXPECT_EQ(wrong, 0u);
    // Both arms credit the same cells, far below UINT64_MAX.
    cudaEvent_t e[2];
    for (cudaEvent_t& k : e)
        EXPECT_EQ(cudaEventCreate(&k), cudaSuccess);
    auto const ms = [&](bool with_cas) {
        EXPECT_EQ(cudaEventRecord(e[0], s.s), cudaSuccess);
        for (uint32_t k = 0; k < launches; ++k)
            queue_credits(lib, d, m, s.s, with_cas);
        EXPECT_EQ(cudaEventRecord(e[1], s.s), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(e[1]), cudaSuccess);
        float t = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&t, e[0], e[1]), cudaSuccess);
        return static_cast<double>(t);
    };
    // One A, B pair is discarded first: the first timed B arm of a process runs slow.
    ms(false);
    ms(true);
    for (int r = 0; r < std::max(1, std::atoi(rounds)); ++r) {
        double const a1 = ms(false), b1 = ms(true), b2 = ms(true), a2 = ms(false);
        std::printf("round %d, ms of %u launches: A1 %.4f B1 %.4f B2 %.4f A2 %.4f\n", r, launches,
                    a1, b1, b2, a2);
    }
    for (cudaEvent_t k : e)
        EXPECT_EQ(cudaEventDestroy(k), cudaSuccess);
    EXPECT_EQ(cudaFree(d), cudaSuccess);
    EXPECT_EQ(cudaFree(x), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

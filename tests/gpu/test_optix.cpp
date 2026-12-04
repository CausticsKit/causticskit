// OptiX pipelines through the harness (optix_harness.h): two modules that both include the OC
// headers link and look up as the CPU does (external.md 1.4), and the miscompile canary
// (critic G12).
#include "optix_harness.h"
#include "programs.h"

#include <opencaustics/opencaustics.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace oc;
using octest::DeviceArray;
using octest::OptixTest;

namespace {

class OptixLink : public OptixTest {
  protected:
    // pick and gather over 512 photons through link_raygen.cu's raygen and link_hit.cu's hit
    // groups, against the CPU map's gather: the same candidate sets, and with IEEE modules
    // the same FixedSum. A pick's photon is a candidate, its scale x weight the gather's
    // weighted sum; both hold whichever candidate it picks, so choosing in proportion to
    // weight is left to GL6b's chi-squared test (plan-m3 GL6(b)).
    void link(char const* raygen, char const* hit, bool ieee) {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto const u = [&] { return u01(rng); };
        oc::Device dev(oc::DeviceDesc::defaults());
        oc::PhotonPass<RgbPhoton> pass(dev, 0);
        {
            auto block = pass.block(0);
            for (int i = 0; i < 512; ++i) {
                Deposit const d{{u(), u(), u()}, 0.05f + 0.1f * u()};
                block.push(d, {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}});
            }
        }
        oc::PhotonMap map(dev);
        ASSERT_TRUE(map.build(pass, oc::Radius::deposited()));
        PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();
        std::vector<OptixAabb> boxes;
        for (uint32_t i = 0; i < v.n; ++i) {
            Vec3f const p = v.nodes[i].pos;
            float const r = v.nodes[i].radius;
            boxes.push_back({p.x - r, p.y - r, p.z - r, p.x + r, p.y + r, p.z + r});
        }

        // Point queries and clipped ones, none within 1e-3 of a kernel radius (squared),
        // where fast math may decide otherwise.
        std::vector<Query> queries;
        while (queries.size() < 2048) {
            Query q;
            q.x = {1.2f * u() - 0.1f, 1.2f * u() - 0.1f, 1.2f * u() - 0.1f};
            q.u = u();
            q.r = queries.size() % 2 ? 0.08f : 0.0f;
            bool near = false;
            for (uint32_t i = 0; i < v.n; ++i) {
                float const r = kernel_radius(v.nodes[i].radius, q.r);
                near |= std::abs(length_squared(v.nodes[i].pos - q.x) - r * r) < 1e-3f * r * r;
            }
            if (!near)
                queries.push_back(q);
        }

        uint32_t const words = (v.n + 31) / 32, n = static_cast<uint32_t>(queries.size());
        LinkWeight const weight{{{0.2126f, 0.7152f, 0.0722f}}};
        DeviceArray<PhotonNode> const nodes({v.nodes, v.nodes + v.n});
        DeviceArray<RgbPhoton> const records({v.records, v.records + v.n});
        DeviceArray<Query> const q(queries);
        DeviceArray<Picked> picked(n);
        DeviceArray<uint32_t> sets(std::size_t{n} * words);
        DeviceArray<uint64_t> sums(n);
        octest::Gas const gas(context, boxes);
        octest::Programs p;
        p.modules = {raygen, hit};
        p.raygen = {0, "__raygen__link"};
        p.hit = {{{1, "__intersection__pick"}, {1, "__anyhit__pick"}, {}},
                 {{1, "__intersection__gather"}, {1, "__anyhit__gather"}, {}}};
        p.payload = 6;
        octest::Pipeline const pipe(context, p);
        ASSERT_TRUE(pipe);
        LinkParams lp{};
        lp.photons = {nodes.get(), records.get(), nullptr, gas.handle, v.n};
        lp.weight = weight;
        lp.queries = q.get();
        lp.picked = picked.get();
        lp.sets = sets.get();
        lp.sums = sums.get();
        lp.words = words;
        pipe.launch(lp, n);

        std::vector<Picked> const gpu_picked = picked.download();
        std::vector<uint32_t> const gpu_sets = sets.download();
        std::vector<uint64_t> const gpu_sums = sums.download();
        uint32_t found = 0;
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<uint32_t> set(words);
            LinkVisit cpu{set.data(), {}};
            float total = 0.0f;
            gather(v, queries[i], Kernel::Cone, [&](uint32_t j, float w) {
                cpu(j, w);
                total += w * weight(v.records[j], 0);
            });
            found += total > 0.0f;
            ASSERT_TRUE(std::equal(set.begin(), set.end(), gpu_sets.begin() + i * words))
                << "query " << i;
            FixedSum<1> gpu;
            gpu.fx[0] = gpu_sums[i];
            if (ieee)
                EXPECT_EQ(gpu.fx[0], cpu.sum.fx[0]) << "query " << i;
            else
                EXPECT_NEAR(gpu.value(0), cpu.sum.value(0), 1e-4f * cpu.sum.value(0));
            Picked const pk = gpu_picked[i];
            ASSERT_EQ(bool(pk), total > 0.0f) << "query " << i;
            if (pk) {
                ASSERT_LT(pk.index, v.n);
                EXPECT_TRUE(set[pk.index / 32] >> pk.index % 32 & 1) << "query " << i;
                EXPECT_NEAR(pk.scale * weight(v.records[pk.index], 0), total, 1e-4f * total);
            }
        }
        EXPECT_GT(found, n / 4);
    }
};

} // namespace

TEST_F(OptixLink, FastMathModules) {
    link(OC_IR_link_raygen_fast, OC_IR_link_hit_fast, false);
}

TEST_F(OptixLink, IeeeModules) {
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true);
}

// Critic G12: mr-sanders' texture_lookup loop before 6585c76 (canary.cu) over a constant
// texture sums each channel's value, n = 1 to 31 probes, in each interpolation mode and
// blend; one that kept only probes 0 and 1, as driver 615.78 compiled it inside mr-sanders'
// OSL groups, sums less from n = 3 on. Run at both levels whatever the environment asks:
// the miscompile showed at the default level only.
TEST_F(OptixTest, MiscompileCanary) {
    float const value[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    std::vector<float4> const texels(8 * 8, {value[0], value[1], value[2], value[3]});
    cudaChannelFormatDesc const f = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    cudaArray_t array = nullptr;
    ASSERT_EQ(cudaMallocArray(&array, &f, 8, 8), cudaSuccess);
    ASSERT_EQ(cudaMemcpy2DToArray(array, 0, 0, texels.data(), 8 * sizeof(float4),
                                  8 * sizeof(float4), 8, cudaMemcpyHostToDevice),
              cudaSuccess);
    CanaryParams cp{};
    cp.width = cp.height = 8;
    cp.wrap = 5; // clamp, clamp
    for (int probe : {0, 1}) {
        cudaResourceDesc r{};
        r.resType = cudaResourceTypeArray;
        r.res.array.array = array;
        cudaTextureDesc t{};
        t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
        t.filterMode = probe == 0 ? cudaFilterModeLinear : cudaFilterModePoint;
        t.normalizedCoords = 1;
        cudaTextureObject_t tex = 0;
        ASSERT_EQ(cudaCreateTextureObject(&tex, &r, &t, nullptr), cudaSuccess);
        for (uint64_t& w : cp.tex[probe])
            w = tex;
    }
    std::vector<CanaryLookup> lookups;
    for (int n = 1; n <= 31; ++n)
        for (int interp = 0; interp < 4; ++interp)
            for (float blend : {0.0f, 0.5f, 1.0f}) {
                float const aspect = 0.5f * static_cast<float>(n + 1), major = 0.2f;
                lookups.push_back({interp, 0.5f, 0.5f, aspect, major, major / aspect,
                                   0.3f + 0.1f * static_cast<float>(n), blend, 0, 0, 8, 8});
            }
    DeviceArray<CanaryLookup> const in(lookups);
    DeviceArray<float> out(4 * lookups.size());
    cp.lookups = in.get();
    cp.out = out.get();
    for (OptixCompileOptimizationLevel level :
         {OPTIX_COMPILE_OPTIMIZATION_DEFAULT, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0}) {
        octest::Programs p;
        p.modules = {OC_IR_canary_fast};
        p.raygen = {0, "__raygen__canary"};
        octest::Pipeline const pipe(context, p, level);
        ASSERT_TRUE(pipe);
        pipe.launch(cp, static_cast<unsigned>(lookups.size()));
        std::vector<float> const r = out.download();
        int wrong = 0;
        for (std::size_t i = 0; i < r.size(); ++i)
            wrong += !(std::abs(r[i] - value[i % 4]) <= 1e-3f * value[i % 4]);
        EXPECT_EQ(wrong, 0) << "optimization level " << std::hex << level;
    }
    for (int probe : {0, 1})
        EXPECT_EQ(cudaDestroyTextureObject(cp.tex[probe][0]), cudaSuccess);
    EXPECT_EQ(cudaFreeArray(array), cudaSuccess);
}

// OptiX pipelines through the harness (optix_harness.h): two modules that both include the OC
// headers link and look up as the CPU does (external.md 1.4), through the harness's GAS and
// through gpu::PhotonMap's IAS and GAS (plan-m3 GL5), beams through gpu::BeamMap's, both on two
// GPUs (GL12), KList as a gather's visitor (plan-m4 GM14), the kd walk on the device (GL10) and
// the miscompile canary (critic G12).
#include "kd_walk.h"
#include "optix_harness.h"
#include "programs.h"

// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <opencaustics/opencaustics_gpu.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <vector>

#include "../stats.h"
#include "../support.h"
#include "devices.h"

using namespace oc;
using octest::DeviceArray;
using octest::OptixTest;

namespace {

class OptixLink : public OptixTest {
  protected:
    oc::Device dev{oc::DeviceDesc::defaults()};
    oc::PhotonMap map{dev};
    PhotonMapView<RgbPhoton> v;
    std::vector<Query> queries;

    // No query is within 1e-3 of a kernel radius (squared), where fast math may decide otherwise.
    void build(int infinite) {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto const u = [&] { return u01(rng); };
        oc::PhotonPass<RgbPhoton> pass(dev, 0);
        {
            auto block = pass.block(0);
            for (int i = 0; i < 512 + infinite; ++i) {
                Deposit const d{{u(), u(), u()},
                                i < 512 ? 0.05f + 0.1f * u()
                                        : std::numeric_limits<float>::infinity()};
                block.push(d, {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}});
            }
        }
        ASSERT_TRUE(map.build(pass, oc::Radius::deposited()));
        v = map.view<RgbPhoton>();
        queries.clear();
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
    }

    std::vector<OptixAabb> boxes() const {
        std::vector<OptixAabb> b;
        for (uint32_t i = 0; i < v.n; ++i) {
            Vec3f const p = v.nodes[i].pos;
            float const r = v.nodes[i].radius;
            b.push_back({p.x - r, p.y - r, p.z - r, p.x + r, p.y + r, p.z + r});
        }
        return b;
    }

    // pick and gather over 512 photons through link_raygen.cu's raygen and link_hit.cu's hit
    // groups, against the CPU map's gather: the same candidate sets, and with IEEE modules
    // the same FixedSum. A pick's photon is a candidate, its scale x weight the gather's
    // weighted sum; both hold whichever candidate it picks, so choosing in proportion to
    // weight is left to GL6b's chi-squared test (plan-m3 GL6(b)). The photons are the
    // harness's GAS over the CPU's boxes or, given an accel, a gpu::PhotonMap's upload,
    // whose 8 more photons of infinite radius every clipped query within reach finds. An
    // IAS's instance has the given SBT offset, the hit groups that many records up, and mask;
    // the rays' mask culls it where they share no bit, and nothing is found. Traced on CUDA
    // devices 0 to devices - 1, each with its own copy of the one CPU map (plan-m3 GL12).
    void link(char const* raygen, char const* hit, bool ieee, OCGpuAccel accel = OC_GPU_ACCEL_NONE,
              uint32_t sbt_offset = 0, uint32_t instance_mask = 0xFF, uint32_t ray_mask = 0xFF,
              int devices = 1) {
        bool const uploaded = accel != OC_GPU_ACCEL_NONE;
        bool const visible = (instance_mask & ray_mask) != 0;
        ASSERT_NO_FATAL_FAILURE(build(uploaded ? 8 : 0));

        uint32_t const words = (v.n + 31) / 32, n = static_cast<uint32_t>(queries.size());
        LinkWeight const weight{{{0.2126f, 0.7152f, 0.0722f}}};
        for (int d = 0; d < devices; ++d) {
            SCOPED_TRACE(testing::Message() << "CUDA device " << d);
            OptixDeviceContext const ctx = on(d);
            DeviceArray<PhotonNode> const nodes({v.nodes, v.nodes + v.n});
            DeviceArray<RgbPhoton> const records({v.records, v.records + v.n});
            DeviceArray<Query> const q(queries);
            DeviceArray<Picked> picked(n);
            DeviceArray<uint32_t> sets(std::size_t{n} * words);
            DeviceArray<uint64_t> sums(n);
            std::optional<octest::Gas> gas;
            if (!uploaded)
                gas.emplace(ctx, boxes());
            oc::gpu::DeviceDesc gd;
            gd.optix_context = ctx;
            gd.cuda_device = d;
            oc::gpu::Device const gdev(gd);
            ASSERT_TRUE(gdev);
            oc::gpu::MapDesc md;
            md.accel = accel;
            md.sbt_offset = sbt_offset;
            md.visibility_mask = instance_mask;
            oc::gpu::PhotonMap gmap(gdev, md);
            if (uploaded) {
                ASSERT_TRUE(gmap.upload(map));
            }
            octest::Programs p;
            p.modules = {raygen, hit};
            p.raygen = {0, "__raygen__link"};
            p.hit = {{{1, "__intersection__pick"}, {1, "__anyhit__pick"}, {}},
                     {{1, "__intersection__gather"}, {1, "__anyhit__gather"}, {}}};
            p.hit.insert(p.hit.begin(), sbt_offset, octest::HitGroup{});
            p.payload = 6;
            octest::Pipeline const pipe(ctx, p);
            ASSERT_TRUE(pipe);
            LinkParams lp{};
            lp.photons = uploaded ? gmap.photons<RgbPhoton>()
                                  : optix::Photons<RgbPhoton>{nodes.get(), records.get(), nullptr,
                                                              gas->handle, v.n};
            ASSERT_EQ(lp.photons.n, v.n);
            lp.weight = weight;
            lp.queries = q.get();
            lp.picked = picked.get();
            lp.sets = sets.get();
            lp.sums = sums.get();
            lp.words = words;
            lp.mask = ray_mask;
            pipe.launch(lp, n);

            std::vector<Picked> const gpu_picked = picked.download();
            std::vector<uint32_t> const gpu_sets = sets.download();
            std::vector<uint64_t> const gpu_sums = sums.download();
            uint32_t found = 0;
            for (uint32_t i = 0; i < n; ++i) {
                std::vector<uint32_t> set(words);
                LinkVisit cpu{set.data(), {}};
                float total = 0.0f;
                if (visible)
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
            if (visible) {
                EXPECT_GT(found, n / 4);
            }
        }
    }
};

} // namespace

TEST_F(OptixLink, FastMathModules) {
    link(OC_IR_link_raygen_fast, OC_IR_link_hit_fast, false);
}

TEST_F(OptixLink, IeeeModules) {
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true);
}

// Plan-m3 GL5: through an uploaded map's identity instance, whose offset 0 leaves the ray's
// naming the hit group, and through its bare GAS.
TEST_F(OptixLink, ThroughAnUploadedIas) {
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true, OC_GPU_ACCEL_IAS);
}

TEST_F(OptixLink, ThroughAnUploadedGas) {
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true, OC_GPU_ACCEL_GAS);
}

// Plan-m3 2.3: the desc's instance offset and mask. Under offset 1 the rays' hit groups are
// one record up; the instance's mask 0x5A lets rays of mask 0x42 through and culls 0x25's.
TEST_F(OptixLink, ThroughAnInstancesOffsetAndMask) {
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true, OC_GPU_ACCEL_IAS, 1, 0x5A, 0x42);
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true, OC_GPU_ACCEL_IAS, 1, 0x5A, 0x25);
}

// Plan-m4 GM14: KList<3> as oc::optix::gather's visitor (klist.cu): n <= 3 replays the gather's
// pairs in OptiX's order; past 3, the mean over seeds is the gather's within 4 SE, as
// KList.IsUnbiasedAndUniform (6e-5 a query).
TEST_F(OptixLink, KListReplaysTheGatherUpTo3AndIsUnbiased) {
    ASSERT_NO_FATAL_FAILURE(build(0));
    uint32_t const n = 1024, seeds = 4096;
    DeviceArray<PhotonNode> const nodes({v.nodes, v.nodes + v.n});
    DeviceArray<Query> const q({queries.begin(), queries.begin() + n});
    DeviceArray<KList<3>> lists(std::size_t{n} * seeds);
    octest::Gas const gas(context, boxes());
    octest::Programs p;
    p.modules = {OC_IR_klist_ieee};
    p.raygen = {0, "__raygen__klist"};
    p.hit = {{{0, "__intersection__klist"}, {0, "__anyhit__klist"}, {}}};
    octest::Pipeline const pipe(context, p);
    ASSERT_TRUE(pipe);
    KListParams const kp{{nodes.get(), nullptr, nullptr, gas.handle, v.n}, q.get(), lists.get()};
    pipe.launch(kp, seeds, n);
    std::vector<KList<3>> const gpu = lists.download();
    int few = 0, many = 0;
    for (uint32_t i = 0; i < n; ++i) {
        std::vector<float> want(v.n, 0.0f);
        uint32_t found = 0;
        double full = 0.0, sum = 0.0, sum2 = 0.0;
        gather(v, queries[i], Kernel::Cone, [&](uint32_t j, float w) {
            want[j] = w;
            ++found;
            full += double(v.records[j].flux.x * w);
        });
        few += found > 0 && found <= 3;
        many += found > 3;
        for (uint32_t s = 0; s < seeds; ++s) {
            KList<3> const& l = gpu[i * seeds + s];
            ASSERT_EQ(l.n, found) << "query " << i;
            uint32_t const m = std::min(l.n, 3u);
            ASSERT_EQ(std::set<uint32_t>(l.index, l.index + m).size(), m) << "query " << i;
            bool ok = true;
            double e = 0.0;
            l.replay([&](uint32_t j, float w) {
                ok &= j < v.n && want[j] > 0.0f &&
                      w == want[j] * (static_cast<float>(l.n) / static_cast<float>(m));
                e += ok ? double(v.records[j].flux.x * w) : 0.0;
            });
            ASSERT_TRUE(ok) << "query " << i << ", seed " << s;
            sum += e;
            sum2 += e * e;
        }
        if (found > 3) {
            EXPECT_TRUE(mean_test(sum, sum2, seeds, full, 4.0)) << "query " << i;
        }
    }
    EXPECT_GE(few, 256);
    EXPECT_GE(many, 32);
}

// Plan-m3 GL5: a gpu::BeamMap's handle traced under IAS and GAS, beam.cu's intersection program
// marking what beam::hit meets (IEEE arithmetic): each window's beams are the CPU map's
// gather's, so no beam's box is missed, the box kernel's partial last block's included. Plan-m3
// GL6(c): its sum of flux x k, added through the payload to a random seed, is the CPU's bitwise;
// the fluxes differ per channel, so that channels mixed up in the payload show. Traced on CUDA
// devices 0 to devices - 1, each with its own copy of the one CPU map (GL12).
static void beams(OptixTest& t, OCGpuAccel accel, int devices = 1) {
    oc::Device dev(oc::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    oc::BeamPass<RgbBeam> pass(dev);
    {
        auto block = pass.block(0);
        for (int i = 0; i < 1000; ++i) {
            beam::Header h;
            h.p0 = {u(), u(), u()};
            h.p1 = {u(), u(), u()};
            h.radius = 0.02f + 0.05f * u();
            block.push(h, {{u(), u(), u()}, {0.5f, 0.5f, 0.5f}});
        }
    }
    oc::BeamMap map(dev);
    ASSERT_TRUE(map.build(pass, 0.1f));
    BeamMapView<RgbBeam> const v = map.view<RgbBeam>();
    std::vector<beam::Query> queries(1024);
    for (beam::Query& q : queries) {
        q.origin = {1.2f * u() - 0.1f, 1.2f * u() - 0.1f, -0.5f};
        Vec3f const d{u() - 0.5f, u() - 0.5f, 1.0f};
        q.dir = d / length(d);
        q.t_far = 0.5f + 1.5f * u();
        q.u_width = u();
    }
    std::vector<uint64_t> seeds(3 * queries.size());
    for (uint64_t& s : seeds)
        s = uint64_t{rng()} << 32 | rng();
    for (int d = 0; d < devices; ++d) {
        SCOPED_TRACE(testing::Message() << "CUDA device " << d);
        OptixDeviceContext const context = t.on(d);
        oc::gpu::DeviceDesc gd;
        gd.optix_context = context;
        gd.cuda_device = d;
        oc::gpu::Device const gdev(gd);
        oc::gpu::MapDesc md;
        md.accel = accel;
        oc::gpu::BeamMap gmap(gdev, md);
        ASSERT_TRUE(gmap.upload(map));
        uint32_t const words = (v.n + 31) / 32, n = static_cast<uint32_t>(queries.size());
        DeviceArray<beam::Query> const q(queries);
        DeviceArray<uint32_t> sets(std::size_t{n} * words);
        DeviceArray<uint64_t> sums(seeds);
        octest::Programs p;
        p.modules = {OC_IR_beam_ieee};
        p.raygen = {0, "__raygen__beam"};
        p.hit = {{{0, "__intersection__beam"}, {}, {}}};
        octest::Pipeline const pipe(context, p);
        ASSERT_TRUE(pipe);
        BeamMapView<RgbBeam> const g = gmap.view<RgbBeam>();
        BeamParams const bp{g.headers,  g.records,     q.get(), sets.get(),
                            sums.get(), gmap.handle(), words};
        pipe.launch(bp, n);
        std::vector<uint32_t> const gpu_sets = sets.download();
        std::vector<uint64_t> const gpu_sums = sums.download();
        uint32_t found = 0;
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<uint32_t> set(words);
            FixedSum<3> sum;
            std::copy_n(&seeds[3 * i], 3, sum.fx);
            ASSERT_TRUE(map.gather(queries[i], [&](uint32_t j, beam::Hit const& h, float) {
                set[j / 32] |= 1u << j % 32;
                for (int c = 0; c < 3; ++c)
                    sum.add(c, v.records[j].flux[c] * h.k);
                ++found;
            }));
            ASSERT_TRUE(std::equal(set.begin(), set.end(), gpu_sets.begin() + i * words))
                << "query " << i;
            ASSERT_TRUE(std::equal(sum.fx, sum.fx + 3, gpu_sums.begin() + 3 * i)) << "query " << i;
        }
        EXPECT_GT(found, n);
    }
}

TEST_F(OptixTest, BeamsThroughAnUploadedIas) {
    beams(*this, OC_GPU_ACCEL_IAS);
}

TEST_F(OptixTest, BeamsThroughAnUploadedGas) {
    beams(*this, OC_GPU_ACCEL_GAS);
}

// Plan-m3 GL12: one CPU photon map and one beam map, each uploaded to both GPUs, find alike on
// each (IEEE modules: the CPU's candidate sets and sums bitwise).
TEST_F(OptixLink, TwoGpusTraceOneMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    link(OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee, true, OC_GPU_ACCEL_IAS, 0, 0xFF, 0xFF, 2);
    beams(*this, OC_GPU_ACCEL_IAS, 2);
}

// Plan-m3 GL10 (PLAN.md Q19): oc::pick and oc::gather on a gpu::PhotonMap's view<R>()
// (kd_walk.h), in a plain CUDA kernel and in an OptiX raygen, find what the CPU finds, bitwise
// under its arithmetic (-fmad=false); the raygen at OptiX's level 0 as at its default, since the
// walk's leaf loop has a data-dependent trip count, as the loops driver 615.78 miscompiled
// (mr-sanders 6585c76, 5dd3702). Through the IAS, the GAS bodies (link_raygen.cu, link_hit.cu)
// find the same. Every route's picks follow the gather's weights x luminance (chi-squared).
TEST_F(OptixTest, KdWalkOnTheDeviceMatchesTheCpuAndTheGas) {
    if (octest::optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0)
        GTEST_SKIP() << "the test builds both levels itself";
    octest::Rng rng{29};
    oc::Device dev(oc::DeviceDesc::defaults());
    oc::PhotonPass<RgbPhoton> pass(dev, 0, true);
    {
        auto block = pass.block(0);
        for (uint32_t i = 0; i < 4096; ++i) {
            Deposit const d{rng.box(0.0f, 1.0f)};
            RgbPhoton const r{rng.unit(), rng.box(0.0f, 1.0f)};
            block.push(d, r, {rng.u(), i % 3 ? rng.in(0.01f, 0.5f) : 1.0f});
        }
    }
    oc::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, oc::Radius::knn(16, 0.3f)));
    PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();
    Luminance const lum{{0.2126f, 0.7152f, 0.0722f}};
    uint32_t const words = (v.n + 31) / 32, points = 16, draws = 1u << 11;

    // 2^15 + 1 queries (the plain kernel's last block partial) at random or near a photon, at
    // a point or clipped, with a camera time or none; then 16 of them that find two or more
    // photons, each drawn `draws` times.
    std::vector<Query> queries((1u << 15) + 1);
    for (Query& q : queries) {
        Vec3f const near = v.nodes[rng.next() % v.n].pos;
        q.x = rng.next() % 2 ? rng.box(-0.1f, 1.1f) : near + rng.box(-0.05f, 0.05f);
        q.u = rng.u();
        q.r = rng.next() % 2 ? 0.0f : rng.in(0.01f, 0.2f);
        q.time = rng.next() % 3 ? rng.u() : -1.0f;
    }
    std::vector<double> expected;
    for (uint32_t i = 0; i < queries.size() && expected.size() < points * v.n; ++i) {
        Query q = queries[i];
        std::vector<double> e(v.n);
        int found = 0;
        gather(v, q, Kernel::Cone, [&](uint32_t j, float w) {
            e[j] = static_cast<double>(w) * static_cast<double>(lum(v.records[j].flux));
            found += e[j] > 0.0;
        });
        if (found < 2)
            continue;
        double const sum = std::accumulate(e.begin(), e.end(), 0.0);
        for (double x : e)
            expected.push_back(draws * x / sum);
        for (uint32_t k = 0; k < draws; ++k) {
            q.u = rng.u();
            queries.push_back(q);
        }
    }
    ASSERT_EQ(expected.size(), points * v.n);
    uint32_t const n = static_cast<uint32_t>(queries.size()), drawn = n - points * draws;
    std::vector<Picked> picked(n);
    std::vector<uint32_t> sets(std::size_t{n} * words);
    std::vector<uint64_t> sums(n);
    Walks const cpu{v, lum, queries.data(), picked.data(), sets.data(), sums.data(), words};
    uint32_t found = 0;
    for (uint32_t i = 0; i < n; ++i) {
        cpu(i);
        found += bool(picked[i]);
    }
    std::printf("%u of %u queries found a photon\n", found, n);
    EXPECT_GT(found, n / 2);

    // A route's lookups: the CPU's bitwise or, through the GAS, its candidates and sums and a
    // pick among them whose scale x luminance is the CPU's sum of weight x luminance (to 1e-4,
    // as OptixLink).
    struct Out {
        DeviceArray<Picked> picked;
        DeviceArray<uint32_t> sets;
        DeviceArray<uint64_t> sums;
    };
    auto const fresh = [&] {
        return Out{DeviceArray<Picked>(n), DeviceArray<uint32_t>(std::size_t{n} * words),
                   DeviceArray<uint64_t>(n)};
    };
    auto const expect = [&](char const* route, Out const& o, bool gas) {
        SCOPED_TRACE(route);
        std::vector<Picked> const gp = o.picked.download();
        std::vector<uint32_t> const gs = o.sets.download();
        std::vector<uint64_t> const gsum = o.sums.download();
        std::vector<double> obs(points * v.n);
        auto const total = [&](Picked p) { return p.scale * lum(v.records[p.index].flux); };
        uint32_t differ = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t const* set = sets.data() + std::size_t{i} * words;
            Picked const p = gp[i];
            bool const ok =
                std::equal(set, set + words, gs.begin() + std::ptrdiff_t{i} * words) &&
                gsum[i] == sums[i] &&
                (gas ? bool(p) == bool(picked[i]) &&
                           (!p ||
                            (p.index < v.n && set[p.index / 32] >> p.index % 32 & 1 &&
                             std::abs(total(p) - total(picked[i])) <= 1e-4f * total(picked[i])))
                     : p.index == picked[i].index && octest::same(p.scale, picked[i].scale));
            if (!ok && differ++ == 0)
                ADD_FAILURE() << "query " << i << ": pick " << p.index << " " << p.scale << ", sum "
                              << gsum[i] << "; the CPU's " << picked[i].index << " "
                              << picked[i].scale << ", " << sums[i];
            if (i >= drawn && p.index < v.n)
                ++obs[(i - drawn) / draws * v.n + p.index];
        }
        EXPECT_EQ(differ, 0u);
        EXPECT_TRUE(octest::chi2_test(obs, expected, points));
    };

    octest::Programs walk;
    walk.modules = {OC_IR_kd_walk_ieee};
    walk.raygen = {0, "__raygen__walk"};
    octest::Programs bodies;
    bodies.modules = {OC_IR_link_raygen_ieee, OC_IR_link_hit_ieee};
    bodies.raygen = {0, "__raygen__link"};
    bodies.hit = {{{1, "__intersection__pick"}, {1, "__anyhit__pick"}, {}},
                  {{1, "__intersection__gather"}, {1, "__anyhit__gather"}, {}}};
    bodies.payload = 6;
    octest::Pipeline const raygen(context, walk),
        raygen0(context, walk, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0), gas(context, bodies);
    ASSERT_TRUE(raygen && raygen0 && gas);
    DeviceArray<Query> const dq(queries);
    oc::gpu::DeviceDesc gd;
    gd.optix_context = context;
    oc::gpu::Device const gdev(gd);
    for (OCGpuAccel accel : {OC_GPU_ACCEL_IAS, OC_GPU_ACCEL_NONE}) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        oc::gpu::MapDesc md;
        md.accel = accel;
        oc::gpu::PhotonMap gmap(gdev, md);
        ASSERT_TRUE(gmap.upload(map));
        PhotonMapView<RgbPhoton> const gv = gmap.view<RgbPhoton>();
        ASSERT_EQ(gv.n, v.n);
        auto const walks = [&](Out const& o) {
            return Walks{gv, lum, dq.get(), o.picked.get(), o.sets.get(), o.sums.get(), words};
        };
        {
            Out const o = fresh();
            queue_walks(walks(o), n, nullptr);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            expect("plain kernel", o, false);
        }
        for (octest::Pipeline const* p : {&raygen, &raygen0}) {
            Out const o = fresh();
            p->launch(walks(o), n);
            expect(p == &raygen ? "raygen" : "raygen at level 0", o, false);
        }
        if (accel == OC_GPU_ACCEL_IAS) {
            Out const o = fresh();
            gas.launch(LinkParams{gmap.photons<RgbPhoton>(), LinkWeight{lum}, dq.get(),
                                  o.picked.get(), o.sets.get(), o.sums.get(), words, 0xFF},
                       n);
            expect("GAS bodies", o, true);
        }
    }
}

// Critic G12: mr-sanders' texture_lookup loop before 6585c76 (canary.cu) over a constant
// texture sums each channel's value, n = 1 to 31 probes, in each interpolation mode and
// blend; one that kept only probes 0 and 1, as driver 615.78 compiled it inside mr-sanders'
// OSL groups, sums less from n = 3 on. Run at both levels whatever the environment asks:
// the miscompile showed at the default level only.
TEST_F(OptixTest, MiscompileCanary) {
    float const value[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    std::vector<float4> const texels(8 * 8, {value[0], value[1], value[2], value[3]});
    cudaChannelFormatDesc const f =
        cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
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

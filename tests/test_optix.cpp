// OptiX pipelines through the harness (optix_harness.h). Two modules that both include the CSK
// headers link into one pipeline, and lookups through the acceleration structures of PhotonMap
// and BeamMap, and the tree walk on the device, find what the CPU finds.
#include "optix_harness.h"
#include "optix_params.h"
#include "tree_walk.h"

// After OptiX's headers, so that GpuDeviceDesc fills in the OptiX function table.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "gpu_deposit.h"
#include "gpu_devices.h"
#include "support.h"

using namespace csk;
using csktest::DeviceArray;
using csktest::OptixTest;

namespace {

csk::PhotonMapDesc instanced() {
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_IAS;
    return md;
}

// The link programs: the hit group of pick at SBT offset `offset`, that of gather at offset + 1.
csktest::Programs link_programs(char const* raygen, char const* hit, uint32_t offset = 0) {
    csktest::Programs p;
    p.modules = {raygen, hit};
    p.raygen = {0, "__raygen__link"};
    p.hit = {{{1, "__intersection__pick"}, {1, "__anyhit__pick"}, {}},
             {{1, "__intersection__gather"}, {1, "__anyhit__gather"}, {}}};
    p.hit.insert(p.hit.begin(), offset, csktest::HitGroup{});
    p.payload = 6;
    return p;
}

// 2048 queries, half at a point and half clipped. No photon of v is within 1e-3 (relative, on
// squared distances) of the kernel radius of a query, where fast math may decide differently.
template <class U> std::vector<Query> link_queries(PhotonMapView<RgbPhoton> const& v, U const& u) {
    std::vector<Query> queries;
    while (queries.size() < 2048) {
        Query q;
        q.x = {1.2f * u() - 0.1f, 1.2f * u() - 0.1f, 1.2f * u() - 0.1f};
        q.u = u();
        q.r = queries.size() % 2 ? 0.08f : 0.0f;
        bool near = false;
        for (uint32_t i = 0; i < v.n; ++i) {
            float const r = kernel_radius(v.balls[i].radius, q.r);
            near |= std::abs(length_squared(v.balls[i].pos - q.x) - r * r) < 1e-3f * r * r;
        }
        if (!near)
            queries.push_back(q);
    }
    return queries;
}

// For each query: the pick, the bit set of candidates ((n + 31) / 32 words per query) and their
// FixedSum, traced over the photons on the current CUDA device.
struct Linked {
    std::vector<Picked> picked;
    std::vector<uint32_t> sets;
    std::vector<uint64_t> sums;
};
Linked link_launch(csktest::Pipeline const& pipe, optix::Photons<RgbPhoton> const& photons,
                   LinkWeight const& weight, std::vector<Query> const& queries,
                   uint32_t mask = 0xFF) {
    auto const n = static_cast<uint32_t>(queries.size());
    uint32_t const words = (photons.n + 31) / 32;
    DeviceArray<Query> const q(queries);
    DeviceArray<Picked> picked(n);
    DeviceArray<uint32_t> sets(std::size_t{n} * words);
    DeviceArray<uint64_t> sums(n);
    LinkParams lp{};
    lp.photons = photons;
    lp.weight = weight;
    lp.queries = q.get();
    lp.picked = picked.get();
    lp.sets = sets.get();
    lp.sums = sums.get();
    lp.words = words;
    lp.mask = mask;
    pipe.launch(lp, n);
    return {picked.download(), sets.download(), sums.download()};
}

class OptixLink : public OptixTest {
  protected:
    csk::Device dev{csk::DeviceDesc::defaults()};
    csk::PhotonMap map{dev};
    PhotonMapView<RgbPhoton> v;
    std::vector<Query> queries;

    // Builds 512 photons, `infinite` more of infinite radius, and the queries of link_queries.
    void build(int infinite) {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto const u = [&] { return u01(rng); };
        csk::PhotonDeposits<RgbPhoton> pass(dev);
        {
            auto block = pass.block(0);
            for (int i = 0; i < 512 + infinite; ++i) {
                Deposit const d{{u(), u(), u()},
                                i < 512 ? 0.05f + 0.1f * u()
                                        : std::numeric_limits<float>::infinity()};
                block.push(d, {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}});
            }
        }
        ASSERT_TRUE(map.build(pass, csk::Radius::deposited()));
        v = map.view<RgbPhoton>();
        queries = link_queries(v, u);
    }

    std::vector<OptixAabb> boxes() const {
        std::vector<OptixAabb> b;
        for (uint32_t i = 0; i < v.n; ++i) {
            Vec3f const p = v.balls[i].pos;
            float const r = v.balls[i].radius;
            b.push_back({p.x - r, p.y - r, p.z - r, p.x + r, p.y + r, p.z + r});
        }
        return b;
    }

    // Traces pick and gather with the given modules and expects the candidate sets of the CPU
    // gather, with IEEE modules the same FixedSum, and a pick that is a candidate whose scale x
    // weight is the weighted sum of the gather. Without an accel the photons are in the harness's
    // GAS; with one, in an uploaded PhotonMap with 8 more photons of infinite radius.
    void link(char const* raygen, char const* hit, bool ieee,
              CSKGpuAccel accel = CSK_GPU_ACCEL_NONE, uint32_t sbt_offset = 0,
              uint32_t instance_mask = 0xFF, uint32_t ray_mask = 0xFF, int devices = 1) {
        bool const uploaded = accel != CSK_GPU_ACCEL_NONE;
        bool const visible = (instance_mask & ray_mask) != 0;
        ASSERT_NO_FATAL_FAILURE(build(uploaded ? 8 : 0));

        uint32_t const words = (v.n + 31) / 32, n = static_cast<uint32_t>(queries.size());
        LinkWeight const weight{{{0.2126f, 0.7152f, 0.0722f}}};
        for (int d = 0; d < devices; ++d) {
            SCOPED_TRACE(testing::Message() << "CUDA device " << d);
            OptixDeviceContext const ctx = on(d);
            std::vector<optix::Photon<RgbPhoton>> elements;
            for (uint32_t i = 0; i < v.n; ++i)
                elements.push_back({v.records[i], csktest::header_of(v, i)});
            DeviceArray<optix::Photon<RgbPhoton>> const elems(elements);
            std::optional<csktest::Gas> gas;
            if (!uploaded)
                gas.emplace(ctx, boxes());
            csk::GpuDeviceDesc gd;
            gd.optix_context = ctx;
            gd.cuda_device = d;
            csk::Device const gdev(gd);
            ASSERT_TRUE(gdev);
            csk::PhotonMapDesc md;
            md.gpu.accel = accel;
            md.gpu.sbt_offset = sbt_offset;
            md.gpu.visibility_mask = instance_mask;
            csk::PhotonMap gmap(gdev, md);
            if (uploaded) {
                ASSERT_TRUE(gmap.upload(map));
            }
            csktest::Pipeline const pipe(ctx, link_programs(raygen, hit, sbt_offset));
            ASSERT_TRUE(pipe);
            optix::Photons<RgbPhoton> const photons =
                uploaded ? gmap.photons<RgbPhoton>()
                         : optix::Photons<RgbPhoton>{elems.get(), nullptr, gas->handle, v.n};
            ASSERT_EQ(photons.n, v.n);
            Linked const gpu = link_launch(pipe, photons, weight, queries, ray_mask);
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
                ASSERT_TRUE(std::equal(set.begin(), set.end(), gpu.sets.begin() + i * words))
                    << "query " << i;
                FixedSum<1> sum;
                sum.fx[0] = gpu.sums[i];
                if (ieee)
                    EXPECT_EQ(sum.fx[0], cpu.sum.fx[0]) << "query " << i;
                else
                    EXPECT_NEAR(sum.value(0), cpu.sum.value(0), 1e-4f * cpu.sum.value(0));
                Picked const pk = gpu.picked[i];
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
    link(CSK_IR_link_raygen_fast, CSK_IR_link_hit_fast, false);
}

TEST_F(OptixLink, IeeeModules) {
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true);
}

// Through the identity instance of an uploaded map (SBT offset 0, so the ray alone selects the
// hit group), and through its bare GAS.
TEST_F(OptixLink, ThroughAnUploadedIas) {
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true, CSK_GPU_ACCEL_IAS);
}

TEST_F(OptixLink, ThroughAnUploadedGas) {
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true, CSK_GPU_ACCEL_GAS);
}

// The instance offset and mask of the desc. With offset 1 the hit groups are one record up. The
// instance mask 0x5A lets rays of mask 0x42 through and culls rays of mask 0x25.
TEST_F(OptixLink, ThroughAnInstancesOffsetAndMask) {
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true, CSK_GPU_ACCEL_IAS, 1, 0x5A, 0x42);
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true, CSK_GPU_ACCEL_IAS, 1, 0x5A, 0x25);
}

// A map built on the device from deposits stored by device code finds what a CPU map of the
// same deposits and radius policy finds: the same deposits (matched by record id, as the maps
// order them differently), the same FixedSum bit for bit, and picks that follow the weights.
TEST_F(OptixTest, DeviceBuildsFindAsTheCpuBuild) {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    uint32_t const slots = 4104;
    std::vector<Stored> wave(slots);
    for (uint32_t i = 0; i < slots; ++i) {
        Stored& s = wave[i];
        s.d = {{u(), u(), u()}, i < 8 ? csktest::kInf : 0.02f + 0.05f * u()};
        s.record = {{0.0f, 0.0f, 1.0f}, {u(), u(), u()}, i};
        s.store = i < 8 || rng() % 8 != 0;
    }
    csk::Device const cpu(csk::DeviceDesc::defaults());
    csk::GpuDeviceDesc gd;
    gd.optix_context = context;
    csk::Device const gdev(gd);
    ASSERT_TRUE(gdev);
    csktest::Pipeline const pipe(context,
                                 link_programs(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee));
    ASSERT_TRUE(pipe);
    LinkWeight const weight{{{0.2126f, 0.7152f, 0.0722f}}};
    DeviceArray<Stored> const stored(wave);
    csk::PhotonDeposits<RgbPhoton> dep(gdev, {.slots = slots});
    auto const compact = [&] {
        queue_stores(dep.slots(), stored.get(), slots, nullptr);
        return dep.compact(slots);
    };
    for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 3),
                                 csk::Radius::deposited(), csk::Radius::knn(16, 0.1f)}) {
        bool const deposited = r.desc.policy == CSK_RADIUS_DEPOSITED;
        SCOPED_TRACE(testing::Message() << "deposited " << deposited);
        csk::PhotonDeposits<RgbPhoton> pass(cpu);
        ASSERT_TRUE(compact());
        ASSERT_TRUE(dep.download(pass, 0));
        csk::PhotonMap map(cpu);
        ASSERT_TRUE(map.build(pass, r));
        PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();
        std::vector<Query> const queries = link_queries(v, u);
        // The deposits the CPU gather finds for a query, by record id, with weight x pick weight.
        auto const cpu_gather = [&](Query const& q, FixedSum<1>* sum = nullptr) {
            std::map<uint32_t, double> found;
            gather(v, q, Kernel::Cone, [&](uint32_t j, float w) {
                found[v.records[j].guide] =
                    static_cast<double>(w) * static_cast<double>(weight(v.records[j], 0));
                if (sum)
                    sum->add(0, w);
            });
            return found;
        };
        // 16 points that find two deposits or more, picked 2^12 times each.
        uint32_t const points = 16, draws = 1u << 12;
        std::vector<Query> picks;
        std::vector<std::map<uint32_t, double>> at;
        for (Query const& q : queries) {
            std::map<uint32_t, double> const found = cpu_gather(q);
            if (found.size() < 2)
                continue;
            at.push_back(found);
            for (uint32_t k = 0; k < draws; ++k) {
                picks.push_back(q);
                picks.back().u = u();
            }
            if (at.size() == points)
                break;
        }
        ASSERT_EQ(at.size(), points);
        for (int i = 0; i < 4; ++i) {
            bool const from_store = i % 2;
            csk::PhotonMapDesc md;
            md.gpu.accel = i < 2 ? CSK_GPU_ACCEL_IAS : CSK_GPU_ACCEL_GAS;
            SCOPED_TRACE(testing::Message() << "accel " << md.gpu.accel << " store " << from_store);
            ASSERT_TRUE(dep.clear());
            ASSERT_TRUE(compact());
            csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
            csk::PhotonMap gmap(gdev, md);
            ASSERT_TRUE(from_store ? gmap.build(dep, r) : gmap.build(a, r));
            optix::Photons<RgbPhoton> const ph = gmap.photons<RgbPhoton>();
            ASSERT_EQ(ph.n, v.n);
            EXPECT_EQ(dep.arrays().count, from_store ? 0u : v.n);
            EXPECT_EQ(gmap.view<RgbPhoton>().n, 0u); // only a NONE map has a view
            std::vector<optix::Photon<RgbPhoton>> records(ph.n);
            ASSERT_EQ(cudaMemcpy(records.data(), ph.photons, ph.n * sizeof(records[0]),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            uint32_t const words = (ph.n + 31) / 32;
            Linked const gpu = link_launch(pipe, ph, weight, queries);
            uint32_t found = 0, infinite = 0;
            for (std::size_t k = 0; k < queries.size(); ++k) {
                FixedSum<1> sum;
                std::map<uint32_t, double> const want = cpu_gather(queries[k], &sum);
                std::vector<uint32_t> got, names;
                for (uint32_t j = 0; j < ph.n; ++j)
                    if (gpu.sets[k * words + j / 32] >> j % 32 & 1)
                        got.push_back(records[j].record.guide);
                std::sort(got.begin(), got.end());
                for (auto const& kv : want)
                    names.push_back(kv.first);
                ASSERT_EQ(got, names) << "query " << k;
                EXPECT_EQ(gpu.sums[k], sum.fx[0]) << "query " << k;
                Picked const pk = gpu.picked[k];
                ASSERT_EQ(bool(pk), !want.empty()) << "query " << k;
                if (pk) {
                    ASSERT_LT(pk.index, ph.n);
                    EXPECT_TRUE(want.count(records[pk.index].record.guide)) << "query " << k;
                }
                found += !want.empty();
                infinite += !want.empty() && want.begin()->first < 8;
            }
            EXPECT_GT(found, queries.size() / 4);
            if (deposited) {
                EXPECT_GT(infinite, 0u);
            }

            std::vector<Picked> const picked = link_launch(pipe, ph, weight, picks).picked;
            std::vector<double> obs, expected;
            std::vector<std::map<uint32_t, std::size_t>> cell(points);
            for (uint32_t pt = 0; pt < points; ++pt) {
                double total = 0.0;
                for (auto const& [id, w] : at[pt])
                    total += w;
                for (auto const& [id, w] : at[pt]) {
                    cell[pt][id] = expected.size();
                    expected.push_back(draws * w / total);
                }
            }
            obs.assign(expected.size() + 1, 0.0);
            expected.push_back(0.0); // any deposit the gather did not find
            for (std::size_t k = 0; k < picks.size(); ++k) {
                ASSERT_TRUE(picked[k] && picked[k].index < ph.n) << "pick " << k;
                auto const& c = cell[k / draws];
                auto const it = c.find(records[picked[k].index].record.guide);
                ++obs[it == c.end() ? obs.size() - 1 : it->second];
            }
            EXPECT_TRUE(csktest::chi2_test(obs, expected, points));
        }
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// KList<3> as the visitor of csk::optix::gather (optix_klist.cu). With up to 3 candidates the
// list replays the pairs of the gather. Past 3, the mean over seeds equals the gather within 4
// standard errors, as in KList.IsUnbiasedAndUniform.
TEST_F(OptixLink, KListReplaysTheGatherUpTo3AndIsUnbiased) {
    ASSERT_NO_FATAL_FAILURE(build(0));
    uint32_t const n = 1024, seeds = 4096;
    std::vector<optix::Photon<RgbPhoton>> elements;
    for (uint32_t i = 0; i < v.n; ++i)
        elements.push_back({v.records[i], csktest::header_of(v, i)});
    DeviceArray<optix::Photon<RgbPhoton>> const elems(elements);
    DeviceArray<Query> const q({queries.begin(), queries.begin() + n});
    DeviceArray<KList<3>> lists(std::size_t{n} * seeds);
    csktest::Gas const gas(context, boxes());
    csktest::Programs p;
    p.modules = {CSK_IR_klist_ieee};
    p.raygen = {0, "__raygen__klist"};
    p.hit = {{{0, "__intersection__klist"}, {0, "__anyhit__klist"}, {}}};
    csktest::Pipeline const pipe(context, p);
    ASSERT_TRUE(pipe);
    KListParams const kp{{elems.get(), nullptr, gas.handle, v.n}, q.get(), lists.get()};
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
            EXPECT_TRUE(csktest::mean_test(sum, sum2, seeds, full, 4.0)) << "query " << i;
        }
    }
    EXPECT_GE(few, 256);
    EXPECT_GE(many, 32);
}

// Traces a BeamMap (uploaded, or built on the device if `built`) with the IEEE programs of
// optix_beam.cu: each query ray and each point finds the beams of the CPU gather, and the sum
// of flux x k matches bit for bit. Fluxes differ per channel to show channels mixed up in the
// payload. Widening beams and a pixel footprint make the device's pieces differ from the CPU's.
static void beams(OptixTest& t, CSKGpuAccel accel, int devices = 1, bool built = false) {
    csk::Device dev(csk::DeviceDesc::defaults());
    if (!dev.supports("beams"))
        GTEST_SKIP() << "no beams";
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto const u = [&] { return u01(rng); };
    csk::BeamDeposits<RgbBeam> pass(dev);
    {
        auto block = pass.block(0);
        for (int i = 0; i < 1000; ++i) {
            beam::Header h;
            h.p0 = {u(), u(), u()};
            h.p1 = {u(), u(), u()};
            h.radius = 0.02f + 0.05f * u();
            h.cone_slope = i % 2 ? 0.0f : 0.05f * u();
            block.push(h, {{u(), u(), u()}, {0.5f, 0.5f, 0.5f}});
        }
    }
    csk::BeamMapDesc bd;
    bd.pixel_footprint = {{0.5f, 0.5f, -1.0f}, 0.02f, 0.01f};
    csk::BeamMap map(dev, bd);
    ASSERT_TRUE(map.build(pass));
    BeamMapView<RgbBeam> const v = map.view<RgbBeam>();
    std::vector<beam::Query> queries(1024);
    for (beam::Query& q : queries) {
        q.origin = {1.2f * u() - 0.1f, 1.2f * u() - 0.1f, -0.5f};
        Vec3f const d{u() - 0.5f, u() - 0.5f, 1.0f};
        q.dir = d / length(d);
        q.t_far = 0.5f + 1.5f * u();
        q.u_width = u();
    }
    for (std::size_t i = 7; i < queries.size(); i += 8) // no width: no visit, as on the CPU
        queries[i].u_width = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint64_t> seeds(3 * queries.size());
    for (uint64_t& s : seeds)
        s = uint64_t{rng()} << 32 | rng();
    std::vector<Query> points(queries.size()); // beside the beams, a third clipping their widths
    for (std::size_t i = 0; i < points.size(); ++i) {
        beam::Header const& b = v.headers[std::size_t(u() * float(v.n - 1))];
        float const along = u();
        Vec3f const off{u(), u(), u()};
        points[i].x = b.p0 + (b.p1 - b.p0) * along + (off - Vec3f(0.5f)) * 0.16f;
        points[i].r = i % 3 ? 0.0f : 0.05f * u();
    }
    for (int d = 0; d < devices; ++d) {
        SCOPED_TRACE(testing::Message() << "CUDA device " << d);
        OptixDeviceContext const context = t.on(d);
        csk::GpuDeviceDesc gd;
        gd.optix_context = context;
        gd.cuda_device = d;
        csk::Device const gdev(gd);
        csk::BeamMapDesc md;
        md.gpu.accel = accel;
        if (built) // an upload takes the footprint of the CPU map
            md.pixel_footprint = bd.pixel_footprint;
        csk::BeamMap gmap(gdev, md);
        DeviceArray<beam::Header> const headers(
            std::vector<beam::Header>(v.headers, v.headers + v.n));
        DeviceArray<RgbBeam> const records(std::vector<RgbBeam>(v.records, v.records + v.n));
        ASSERT_TRUE(
            built ? gmap.build(csk::BeamArrays<RgbBeam>{headers.get(), records.get(), nullptr, v.n})
                  : gmap.upload(map));
        uint32_t const words = (v.n + 31) / 32, n = static_cast<uint32_t>(queries.size());
        DeviceArray<beam::Query> const q(queries);
        DeviceArray<uint32_t> sets(std::size_t{n} * words);
        DeviceArray<uint64_t> sums(seeds);
        csktest::Programs p;
        p.modules = {CSK_IR_beam_ieee};
        p.raygen = {0, "__raygen__beam"};
        p.hit = {{{0, "__intersection__beam"}, {}, {}}};
        csktest::Pipeline const pipe(context, p);
        ASSERT_TRUE(pipe);
        BeamMapView<RgbBeam> const g = gmap.view<RgbBeam>();
        EXPECT_NE(g.pieces, nullptr);
        EXPECT_EQ(g.instanced, accel == CSK_GPU_ACCEL_IAS);
        EXPECT_EQ(g.footprint.eye.z, -1.0f);
        EXPECT_EQ(g.footprint.angle, 0.02f);
        EXPECT_EQ(g.footprint.width, 0.01f);
        BeamParams const bp{g, q.get(), sets.get(), sums.get(), gmap.handle(), words, nullptr};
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
            ASSERT_TRUE(i % 8 != 7 || set == std::vector<uint32_t>(words)) << "query " << i;
            ASSERT_TRUE(std::equal(sum.fx, sum.fx + 3, gpu_sums.begin() + 3 * i)) << "query " << i;
        }
        EXPECT_GT(found, n);

        // The same for points, through a host's lookup ray and the point form of BeamMapView::hit.
        DeviceArray<Query> const pq(points);
        DeviceArray<uint32_t> point_sets(std::size_t{n} * words);
        DeviceArray<uint64_t> point_sums(seeds);
        p.raygen = {0, "__raygen__beam_point"};
        p.hit = {{{0, "__intersection__beam_point"}, {}, {}}};
        csktest::Pipeline const point_pipe(context, p);
        ASSERT_TRUE(point_pipe);
        point_pipe.launch(BeamParams{g, nullptr, point_sets.get(), point_sums.get(), gmap.handle(),
                                     words, pq.get()},
                          n);
        std::vector<uint32_t> const gpu_point_sets = point_sets.download();
        std::vector<uint64_t> const gpu_point_sums = point_sums.download();
        found = 0;
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<uint32_t> set(words);
            FixedSum<3> sum;
            std::copy_n(&seeds[3 * i], 3, sum.fx);
            ASSERT_TRUE(map.gather(points[i], [&](uint32_t j, beam::PointHit const& h, float) {
                set[j / 32] |= 1u << j % 32;
                for (int c = 0; c < 3; ++c)
                    sum.add(c, v.records[j].flux[c] * h.k);
                ++found;
            }));
            ASSERT_TRUE(std::equal(set.begin(), set.end(), gpu_point_sets.begin() + i * words))
                << "point " << i;
            ASSERT_TRUE(std::equal(sum.fx, sum.fx + 3, gpu_point_sums.begin() + 3 * i))
                << "point " << i;
        }
        EXPECT_GT(found, n);
    }
}

TEST_F(OptixTest, BeamsThroughAnUploadedIas) {
    beams(*this, CSK_GPU_ACCEL_IAS);
}

TEST_F(OptixTest, BeamsThroughAnUploadedGas) {
    beams(*this, CSK_GPU_ACCEL_GAS);
}

TEST_F(OptixTest, BeamsThroughADeviceBuiltGas) {
    beams(*this, CSK_GPU_ACCEL_GAS, 1, true);
}

TEST_F(OptixTest, BeamsThroughADeviceBuiltIas) {
    beams(*this, CSK_GPU_ACCEL_IAS, 1, true);
}

// One CPU photon map and one beam map, each uploaded to both GPUs, give on each GPU the
// candidate sets and sums of the CPU, bit for bit (IEEE modules).
TEST_F(OptixLink, TwoGpusTraceOneMap) {
    if (!two_gpus())
        GTEST_SKIP() << "fewer than two CUDA devices";
    link(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee, true, CSK_GPU_ACCEL_IAS, 0, 0xFF, 0xFF, 2);
    beams(*this, CSK_GPU_ACCEL_IAS, 2);
}

// FixedSum's add and the low word of a guide credit give the CPU's bits from PTX and OptiX-IR,
// under fast math and IEEE arithmetic, for ordinary, tied, subnormal, non-positive, NaN, clamped
// and saturating terms. OptiX 9.1 at its default level miscompiled the float -> 64-bit conversion
// (docs/reference/gpu.md, Floating point) and compiled the 64-bit saturating add as a 32-bit one
// with a stray high word (math.h add_saturating). These launches do not reproduce every case, so
// the PTX is also checked for both forms.
TEST_F(OptixTest, FixedSumsAreTheCpus) {
    uint32_t const n = 16, launches = 1024;
    float const inf = std::numeric_limits<float>::infinity(), nan = std::nanf("");
    float const tiny[] = {nan,      -1.0f,      0.0f,       -0.0f,      0x1p-149f,
                          0x1p-33f, 0x1.8p-33f, 0x1.8p-32f, 0x1.4p-31f, 0x1.fffffep-2f};
    float const big[] = {1.0f, 0x1.000002p0f, 65535.5f, 0x1.08d3a4p9f, 0x1.fffffep23f};
    float const clamped[] = {0x1.fffffep31f, 0x1p32f, 1e10f, inf};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> small(-40.0f, -1.0f), wide(-40.0f, 34.0f),
        u01(0.0f, 1.0f);
    std::vector<float> t(std::size_t(launches) * n * 3);
    for (uint32_t i = 0; i < launches; ++i)
        for (uint32_t j = 0; j < n * 3; ++j) {
            uint32_t const e = i / 6 + j;
            float const edge = tiny[e % std::size(tiny)];
            t[i * n * 3 + j] = i % 6 == 0   ? std::exp2(small(rng))
                               : i % 6 == 1 ? edge
                               : i % 6 == 2 ? (j % 2 ? big[e % std::size(big)] : edge)
                               : i % 6 == 3 ? (j < 3 ? clamped[i / 6 % std::size(clamped)]
                                               : i / 6 % 8 >= 4 && j < 9 ? (j < 6 ? 255.5f : 0.5f)
                                                                         : edge)
                               : i % 6 == 4 ? std::exp2(wide(rng))
                                            : 0x1p31f * (1.0f + u01(rng));
        }
    std::vector<uint64_t> want;
    for (uint32_t i = 0; i < launches; ++i) {
        FixedSum<3> s;
        for (uint32_t k = 0; k < n; ++k)
            for (uint32_t c = 0; c < 3; ++c)
                s.add(static_cast<int>(c), t[(i * n + k) * 3 + c]);
        want.insert(want.end(), s.fx, s.fx + 3);
    }
    std::vector<uint32_t> low;
    for (float const w : t)
        low.push_back(static_cast<uint32_t>(guide::quantize(w)));
    int below = 0, past = 0, full = 0;
    for (uint64_t const s : want) {
        below += s > 0 && s < 0x100000000ull;
        past += s > 0xffffffffull && s != ~0ull;
        full += s == ~0ull;
    }
    EXPECT_GE(below, 256);
    EXPECT_GE(past, 256);
    EXPECT_GE(full, 256);

    // The PTX has neither form OptiX miscompiled: no float -> 64-bit conversion, and no ordered
    // 64-bit unsigned compare, which the 64-bit saturating add compiles to.
    for (char const* const m : {CSK_PTX_fixed_sum_fast, CSK_PTX_fixed_sum_ieee}) {
        std::ifstream in(m);
        ASSERT_TRUE(in) << m;
        int conversions = 0, compares = 0;
        for (std::string l; std::getline(in, l);) {
            conversions +=
                l.find(".u64.f32") != std::string::npos || l.find(".s64.f32") != std::string::npos;
            for (char const* const c : {"lt", "le", "gt", "ge", "lo", "ls", "hi", "hs"})
                compares += l.find(std::string("setp.") + c + ".u64") != std::string::npos;
        }
        EXPECT_EQ(conversions, 0) << m;
        EXPECT_EQ(compares, 0) << m;
    }

    DeviceArray<float> const terms(t);
    for (char const* const m : {CSK_PTX_fixed_sum_fast, CSK_PTX_fixed_sum_ieee,
                                CSK_IR_fixed_sum_fast, CSK_IR_fixed_sum_ieee}) {
        SCOPED_TRACE(m);
        csktest::Programs p;
        p.modules = {m};
        p.raygen = {0, "__raygen__fixed_sum"};
        csktest::Pipeline const sum(context, p);
        p.raygen = {0, "__raygen__quantize_low"};
        csktest::Pipeline const quantize(context, p);
        ASSERT_TRUE(sum && quantize);
        DeviceArray<FixedSum<3>> const sums(launches);
        DeviceArray<uint32_t> const words(t.size());
        FixedSumParams const fp{terms.get(), sums.get(), words.get(), n};
        sum.launch(fp, launches);
        quantize.launch(fp, static_cast<unsigned>(t.size()));
        std::vector<uint64_t> got;
        for (FixedSum<3> const& s : sums.download())
            got.insert(got.end(), s.fx, s.fx + 3);
        std::vector<uint32_t> const got_low = words.download();
        auto const wrong = [](auto const& a, auto const& b) {
            std::size_t w = 0;
            for (std::size_t j = 0; j < a.size(); ++j)
                if (a[j] != b[j] && !w++)
                    std::printf("  first wrong: %zu, %#llx against %#llx\n", j,
                                static_cast<unsigned long long>(a[j]),
                                static_cast<unsigned long long>(b[j]));
            return w;
        };
        ASSERT_EQ(got.size(), want.size());
        ASSERT_EQ(got_low.size(), low.size());
        EXPECT_EQ(wrong(got, want), 0u) << "sums";
        EXPECT_EQ(wrong(got_low, low), 0u) << "credits' low words";
    }
}

// csk::pick and csk::gather on the view of a NONE PhotonMap (tree_walk.h), in a plain CUDA
// kernel and in an OptiX raygen, find what the CPU finds, bit for bit with -fmad=false. The
// raygen runs at OptiX level 0 and at the default level, which compile the data-dependent leaf
// loop of the walk differently, to catch a miscompile. Under fast math only pairs at the kernel
// boundary may differ. Through an IAS map, the link programs find the same.
TEST_F(OptixTest, WalkOnTheDeviceMatchesTheCpuAndTheGas) {
    if (csktest::optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0)
        GTEST_SKIP() << "the test builds both levels itself";
    csktest::Rng rng{29};
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<RgbPhoton> pass(dev, {.timed = true});
    {
        auto block = pass.block(0);
        for (uint32_t i = 0; i < 4096; ++i) {
            Deposit const d{rng.box(0.0f, 1.0f)};
            RgbPhoton const r{rng.unit(), rng.box(0.0f, 1.0f)};
            block.push(d, r, {rng.u(), i % 3 ? rng.in(0.01f, 0.5f) : 1.0f});
        }
    }
    csk::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, csk::Radius::knn(16, 0.3f)));
    PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();
    Luminance const lum{{0.2126f, 0.7152f, 0.0722f}};
    uint32_t const words = (v.n + 31) / 32, points = 16, draws = 1u << 11;

    // 2^15 + 1 queries, so that the last block of the plain kernel is partial. Then 16 of them
    // that find two or more photons, each repeated `draws` times.
    std::vector<Query> queries((1u << 15) + 1);
    for (Query& q : queries) {
        Vec3f const near = v.balls[rng.next() % v.n].pos;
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

    // Whether the picks of the repeated queries follow the gather's weights x luminance.
    auto const follows = [&](std::vector<Picked> const& gp) {
        std::vector<double> obs(points * v.n);
        for (uint32_t i = drawn; i < n; ++i)
            if (gp[i].index < v.n)
                ++obs[(i - drawn) / draws * v.n + gp[i].index];
        return csktest::chi2_test(obs, expected, points);
    };

    // Expects the CPU's lookups bit for bit or, if `gas`, its candidates and sums and a pick
    // among the candidates whose scale x luminance is the CPU's to 1e-4, as in OptixLink.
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
                     : p.index == picked[i].index && csktest::same(p.scale, picked[i].scale));
            if (!ok && differ++ == 0)
                ADD_FAILURE() << "query " << i << ": pick " << p.index << " " << p.scale << ", sum "
                              << gsum[i] << "; the CPU's " << picked[i].index << " "
                              << picked[i].scale << ", " << sums[i];
        }
        EXPECT_EQ(differ, 0u);
        EXPECT_TRUE(follows(gp));
    };

    csktest::Programs walk;
    walk.modules = {CSK_IR_tree_walk_ieee};
    walk.raygen = {0, "__raygen__walk"};
    csktest::Pipeline const raygen(context, walk),
        raygen0(context, walk, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0),
        gas(context, link_programs(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee));
    walk.modules = {CSK_IR_tree_walk_fast};
    csktest::Pipeline const fast(context, walk),
        fast0(context, walk, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0);
    ASSERT_TRUE(raygen && raygen0 && gas && fast && fast0);
    DeviceArray<Query> const dq(queries);
    csk::GpuDeviceDesc gd;
    gd.optix_context = context;
    csk::Device const gdev(gd);
    for (CSKGpuAccel accel : {CSK_GPU_ACCEL_IAS, CSK_GPU_ACCEL_NONE}) {
        SCOPED_TRACE(testing::Message() << "accel " << accel);
        csk::PhotonMapDesc md;
        md.gpu.accel = accel;
        csk::PhotonMap gmap(gdev, md);
        ASSERT_TRUE(gmap.upload(map));
        if (accel == CSK_GPU_ACCEL_IAS) {
            EXPECT_EQ(gmap.view<RgbPhoton>().n, 0u); // the tree walk needs a NONE map
            Out const o = fresh();
            gas.launch(LinkParams{gmap.photons<RgbPhoton>(), LinkWeight{lum}, dq.get(),
                                  o.picked.get(), o.sets.get(), o.sums.get(), words, 0xFF},
                       n);
            expect("GAS bodies", o, true);
            continue;
        }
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
        for (csktest::Pipeline const* p : {&raygen, &raygen0}) {
            Out const o = fresh();
            p->launch(walks(o), n);
            expect(p == &raygen ? "raygen" : "raygen at level 0", o, false);
        }
        // Fast math can move a decision only where |d^2 - r^2| <= 24u r^2 (u = 2^-24; 23u to
        // first order): 6u from d^2, within 3u of exact on either side, fused or not (Higham 2002
        // 3.1); 16u from the cone's weight > 0, i.e. sqrt(d^2) / r < 1, as sqrtf and x / y are
        // within 1 and 2 ulp of correctly rounded (CUDA Programming Guide 13.5, 5.6.6 and 5.6.7),
        // so within 3u and 5u of exact; u from the rounding of r^2.
        for (csktest::Pipeline const* p : {&fast, &fast0}) {
            SCOPED_TRACE(p == &fast ? "fast math" : "fast math at level 0");
            Out const o = fresh();
            p->launch(walks(o), n);
            std::vector<uint32_t> const s = o.sets.download();
            float const u = 0x1p-24f;
            uint32_t boundary = 0, other = 0;
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t w = 0; w < words; ++w) {
                    std::size_t const k = std::size_t{i} * words + w;
                    for (uint32_t x = s[k] ^ sets[k]; x; x &= x - 1) {
                        uint32_t const j = w * 32 + static_cast<uint32_t>(std::countr_zero(x));
                        float const r = kernel_radius(v.balls[j].radius, queries[i].r), r2 = r * r;
                        float const e = length_squared(v.balls[j].pos - queries[i].x) - r2;
                        bool const near = std::abs(e) <= 24 * u * r2;
                        boundary += near;
                        if (!near && other++ == 0)
                            ADD_FAILURE() << "query " << i << " photon " << j << " only "
                                          << (s[k] >> j % 32 & 1 ? "on the device" : "on the CPU")
                                          << ", d^2 - r^2 = " << e / (u * r2) << "u r^2";
                    }
                }
            std::printf("fast math: %u pairs within 24u r^2 of r^2 differ from the CPU's\n",
                        boundary);
            EXPECT_EQ(other, 0u);
            EXPECT_TRUE(follows(o.picked.download()));
        }
    }
}

// PhotonMap.NonFiniteWeightIsNotVisited on the device, with the cases (a) to (d) of that test
// traced through the link modules: a deposit whose weight is not finite is neither gathered nor
// picked, and a pick whose scale would not be finite picks nothing. Fast math flushes the
// subnormal r^2 of (a), (c) and (d) to zero, so those use the IEEE modules.
TEST_F(OptixTest, NonFiniteWeightIsNotVisited) {
    csk::Device const cpu(csk::DeviceDesc::defaults());
    RgbPhoton const rec{{0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}};
    auto const built = [&](std::vector<Deposit> const& d, std::vector<PhotonTime> const& t,
                           csk::Radius const& r) {
        csk::PhotonMap m(cpu);
        csk::PhotonDeposits<RgbPhoton> pass(cpu, {.timed = !t.empty()});
        {
            auto block = pass.block(0);
            for (std::size_t i = 0; i < d.size(); ++i)
                block.push(d[i], rec, t.empty() ? PhotonTime{} : t[i]);
        }
        EXPECT_TRUE(m.build(pass, r));
        return m;
    };
    csk::PhotonMap const a =
        built({{{0.0f, 0.0f, 0.0f}, 0x1.3c3c3cp-67f}}, {}, Radius::deposited());
    csk::PhotonMap const c = built({{{0.0f, 0.0f, 0.0f}, 6.2e-20f}, {{0.0f, 0.0f, 0.0f}, 6.2e-20f}},
                                   {}, Radius::deposited());
    csk::PhotonMap const dm =
        built({{{0.0f, 0.0f, 0.0f}, 0x1.3c3c3cp-67f}, {{0.0f, 0.0f, 0.0f}, 1e-2f}}, {},
              Radius::deposited());
    std::vector<Deposit> d;
    std::vector<PhotonTime> t;
    for (int i = 0; i < 33; ++i) {
        d.push_back({{2e-4f * float(i % 3), 2e-4f * float(i / 3 % 3), 2e-4f * float(i / 9)}, 1.0f});
        t.push_back({float(i) * 1e-37f, 0.0f});
    }
    csk::PhotonMap const b = built(d, t, Radius::knn());

    csk::GpuDeviceDesc gd;
    gd.optix_context = context;
    csk::Device const gdev(gd);
    csktest::Pipeline const ieee(context,
                                 link_programs(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee)),
        fast(context, link_programs(CSK_IR_link_raygen_fast, CSK_IR_link_hit_fast));
    ASSERT_TRUE(gdev && ieee && fast);
    Query origin;
    origin.u = 0.5f;
    Query timed = origin;
    timed.x = {2e-4f, 2e-4f, 2e-4f};
    timed.time = 1e-37f;
    Query untimed = timed;
    untimed.time = -1.0f;
    Query nowhere = origin; // (e) a point not finite finds nothing
    nowhere.x.x = std::numeric_limits<float>::quiet_NaN();
    struct Case {
        char const* name;
        csk::PhotonMap const& map;
        csktest::Pipeline const& pipe;
        Query q;
        uint32_t found; // deposits gathered; 1 means at least one, and a pick
    };
    for (Case const& k :
         {Case{"(a) ieee", a, ieee, origin, 0}, Case{"(c) ieee", c, ieee, origin, 2},
          Case{"(d) ieee", dm, ieee, origin, 1}, Case{"(b) fast", b, fast, timed, 0},
          Case{"(b) ieee", b, ieee, timed, 0}, Case{"(b) fast, untimed", b, fast, untimed, 1},
          Case{"(e) ieee", dm, ieee, nowhere, 0}, Case{"(e) fast", dm, fast, nowhere, 0}}) {
        SCOPED_TRACE(k.name);
        csk::PhotonMap g(gdev, instanced());
        ASSERT_TRUE(g.upload(k.map));
        Linked const l = link_launch(k.pipe, g.photons<RgbPhoton>(),
                                     LinkWeight{{{0.2126f, 0.7152f, 0.0722f}}}, {k.q});
        uint32_t found = 0;
        for (uint32_t w : l.sets)
            found += static_cast<uint32_t>(std::bitset<32>(w).count());
        if (k.found == 1)
            EXPECT_GT(found, 0u);
        else
            EXPECT_EQ(found, k.found);
        EXPECT_EQ(bool(l.picked[0]), k.found == 1);
        if (l.picked[0]) {
            EXPECT_TRUE(std::isfinite(l.picked[0].scale));
        }
    }
    EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// One GPU repeats its bits from run to run: a tested property, not a guarantee. Two runs in one
// process, with every object made afresh, give the same stores, map photons, picks, candidate
// sets and sums, bit for bit. The bytes of the acceleration structures are not compared: OptiX
// documents no build determinism.
TEST_F(OptixTest, OneGpuRepeatsItsBits) {
    csktest::Rng rng{37};
    uint32_t const slots = 4104;
    std::vector<Stored> wave(slots);
    csk::Device const cpu(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<RgbPhoton> pass(cpu);
    {
        auto block = pass.block(0);
        for (uint32_t i = 0; i < slots; ++i) {
            Stored& s = wave[i];
            s.d = {rng.box(0.0f, 1.0f), i < 8 ? csktest::kInf : rng.in(0.02f, 0.07f)};
            s.record = {rng.unit(), rng.box(0.0f, 1.0f), i};
            s.store = i < 8 || rng.next() % 8 != 0;
            if (s.store)
                block.push(s.d, s.record);
        }
    }
    csk::PhotonMap map(cpu);
    ASSERT_TRUE(map.build(pass, csk::Radius::knn(16, 0.3f)));
    std::vector<Query> queries(4096);
    for (Query& q : queries) {
        q.x = rng.box(-0.1f, 1.1f);
        q.u = rng.u();
        q.r = rng.next() % 2 ? 0.0f : rng.in(0.01f, 0.1f);
    }
    auto const n = static_cast<uint32_t>(queries.size());
    Luminance const lum{{0.2126f, 0.7152f, 0.0722f}};

    using Bits = std::map<std::string, std::vector<unsigned char>>;
    auto const run = [&](Bits& bits) {
        auto const host = [&](std::string const& key, auto const& v) {
            auto const* p = reinterpret_cast<unsigned char const*>(v.data());
            bits[key].assign(p, p + v.size() * sizeof v[0]);
        };
        auto const device = [&](std::string const& key, void const* p, std::size_t bytes) {
            std::vector<unsigned char>& b = bits[key];
            b.resize(bytes);
            EXPECT_EQ(cudaMemcpy(b.data(), p, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        };
        csk::GpuDeviceDesc gd;
        gd.optix_context = context;
        csk::Device const gdev(gd);
        csktest::Programs walk;
        walk.modules = {CSK_IR_tree_walk_ieee};
        walk.raygen = {0, "__raygen__walk"};
        csktest::Pipeline const raygen(context, walk),
            ieee(context, link_programs(CSK_IR_link_raygen_ieee, CSK_IR_link_hit_ieee)),
            fast(context, link_programs(CSK_IR_link_raygen_fast, CSK_IR_link_hit_fast));
        ASSERT_TRUE(gdev && raygen && ieee && fast);
        auto const traced = [&](std::string const& key, csk::PhotonMap const& g) {
            optix::Photons<RgbPhoton> const ph = g.photons<RgbPhoton>();
            device(key + " photons", ph.photons, ph.n * sizeof(optix::Photon<RgbPhoton>));
            for (csktest::Pipeline const* p : {&ieee, &fast}) {
                std::string const k = key + (p == &ieee ? " ieee" : " fast");
                Linked const l = link_launch(*p, ph, LinkWeight{lum}, queries);
                host(k + " picks", l.picked);
                host(k + " sets", l.sets);
                host(k + " sums", l.sums);
                EXPECT_GT(std::count_if(l.picked.begin(), l.picked.end(),
                                        [](Picked pk) { return bool(pk); }),
                          n / 4)
                    << k;
            }
        };
        DeviceArray<Stored> const stored(wave);
        csk::PhotonDeposits<RgbPhoton> dep(gdev, {.slots = slots});
        for (csk::Radius const& r : {csk::Radius::global(0.05f, 2.0f / 3.0f, 3),
                                     csk::Radius::deposited(), csk::Radius::knn(16, 0.1f)}) {
            std::string const key = r.desc.policy == CSK_RADIUS_DEPOSITED ? "deposited"
                                    : r.desc.policy == CSK_RADIUS_KNN     ? "knn"
                                                                          : "global";
            queue_stores(dep.slots(), stored.get(), slots, nullptr);
            ASSERT_TRUE(dep.compact(slots)); // refills the store the build below emptied
            csk::PhotonArrays<RgbPhoton> const a = dep.arrays();
            device(key + " store headers", a.headers, a.count * sizeof(PhotonHeader));
            device(key + " store records", a.records, a.count * sizeof(RgbPhoton));
            csk::PhotonMap copied(gdev, instanced()), from_store(gdev, instanced());
            ASSERT_TRUE(copied.build(a, r));
            ASSERT_TRUE(from_store.build(dep, r));
            traced(key + " copied", copied);
            traced(key + " from store", from_store);
        }
        csk::PhotonMap up(gdev, instanced());
        ASSERT_TRUE(up.upload(map));
        traced("upload", up);
        csk::PhotonMapDesc md;
        md.gpu.accel = CSK_GPU_ACCEL_NONE;
        csk::PhotonMap walked(gdev, md);
        ASSERT_TRUE(walked.upload(map));
        PhotonMapView<RgbPhoton> const v = walked.view<RgbPhoton>();
        ASSERT_EQ(v.n, map.size());
        CSKPhotonMapData d{};
        ASSERT_TRUE(cskPhotonMapGetData(walked.get(), &d));
        device("walked photons", v.balls, v.n * sizeof(PhotonBall));
        device("walked nodes", v.nodes, d.node_count * sizeof(PhotonNode));
        device("walked records", v.records, v.n * sizeof(RgbPhoton));
        uint32_t const words = (v.n + 31) / 32;
        DeviceArray<Query> const dq(queries);
        for (bool const kernel : {true, false}) {
            DeviceArray<Picked> picked(n);
            DeviceArray<uint32_t> sets(std::size_t{n} * words);
            DeviceArray<uint64_t> sums(n);
            Walks const w{v, lum, dq.get(), picked.get(), sets.get(), sums.get(), words};
            if (kernel) {
                queue_walks(w, n, nullptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            } else {
                raygen.launch(w, n);
            }
            std::string const k = kernel ? "walk kernel" : "walk raygen";
            host(k + " picks", picked.download());
            host(k + " sets", sets.download());
            host(k + " sums", sums.download());
        }
        EXPECT_EQ(gdev.error(), CSK_ERROR_NONE);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    };
    Bits first, second;
    ASSERT_NO_FATAL_FAILURE(run(first));
    // Held through the second run, so that its buffers do not get the addresses of the first.
    DeviceArray<unsigned char> const shift(std::size_t{1} << 16);
    ASSERT_NO_FATAL_FAILURE(run(second));
    ASSERT_EQ(first.size(), second.size());
    for (auto const& [key, b] : first)
        EXPECT_TRUE(b == second[key]) << key;
}

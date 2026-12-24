// The picks of csk::optix over one map (optix_pick.cu), under IEEE arithmetic.
#include "optix_harness.h"
#include "optix_params.h"

// After OptiX's headers, so that GpuDeviceDesc fills in the OptiX function table.
#include <causticskit/causticskit.hpp>

#include <numeric>
#include <vector>

#include "support.h"

using namespace csk;
using csktest::DeviceArray;
using csktest::OptixTest;
using csktest::Rng;

namespace {

// Builds 4096 photons in 16 clusters with deposited radii; one flux in 8 has no red or green.
// Runs f(view, normals, params) with the map uploaded under an IAS and with random normals.
template <class F> void with_map(OptixDeviceContext context, Rng& rng, F&& f) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<RgbPhoton> pass(dev);
    {
        auto block = pass.block(0);
        std::vector<Vec3f> centers(16);
        for (Vec3f& c : centers)
            c = rng.box(0.1f, 0.9f);
        for (uint32_t i = 0; i < 4096; ++i) {
            Deposit const d{centers[i % 16] + rng.box(-0.05f, 0.05f), rng.in(0.05f, 0.15f)};
            RgbPhoton const r{rng.unit(),
                              rng.next() % 8 ? rng.box(0.0f, 1.0f) : Vec3f{0.0f, 0.0f, rng.u()}};
            block.push(d, r);
        }
    }
    csk::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, csk::Radius::deposited()));
    PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();

    csk::GpuDeviceDesc gd;
    gd.optix_context = context;
    csk::Device const gdev(gd);
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_IAS;
    csk::PhotonMap gmap(gdev, md);
    ASSERT_TRUE(gmap.upload(map));
    std::vector<Vec3f> normals(v.n);
    for (Vec3f& n : normals)
        n = rng.unit();
    DeviceArray<Vec3f> const d_normals(normals);
    PickParams p{};
    p.map = gmap.photons<RgbPhoton>();
    p.normals = d_normals.get();
    f(v, normals, p);
}

// n queries: at a random position or near a photon, unclipped or clipped (q.r > 0), with or
// without a camera time, with hero -1 to 2 and a random face normal.
std::vector<PickInput> queries(Rng& rng, PhotonMapView<RgbPhoton> const& v, uint32_t n) {
    std::vector<PickInput> in(n);
    for (PickInput& p : in) {
        p.q.x = rng.next() % 2 ? rng.box(-0.1f, 1.1f)
                               : v.balls[rng.next() % v.n].pos + rng.box(-0.05f, 0.05f);
        p.q.u = rng.u();
        p.q.r = rng.next() % 2 ? 0.0f : rng.in(0.01f, 0.2f);
        p.q.time = rng.next() % 3 ? rng.u() : -1.0f;
        p.s = {rng.next() % 4 - 1, rng.unit()};
    }
    return in;
}

csktest::Programs pick_programs(char const* module) {
    csktest::Programs p;
    p.modules = {module};
    p.raygen = {0, "__raygen__pick"};
    p.hit = {{{0, "__intersection__hero"}, {0, "__anyhit__pick"}, {}},
             {{0, "__intersection__shaded"}, {0, "__anyhit__pick"}, {}}};
    p.payload = 7;
    return p;
}

std::vector<PickOutput> launch(csktest::Pipeline const& pipe, PickParams p,
                               std::vector<PickInput> const& in) {
    DeviceArray<PickInput> const d(in);
    DeviceArray<PickOutput> out(in.size());
    p.in = d.get();
    p.out = out.get();
    pipe.launch(p, static_cast<unsigned>(in.size()));
    return out.download();
}

using csktest::same;

bool same(Picked a, Picked b) {
    return a.index == b.index && same(a.scale, b.scale);
}
bool same(PickOutput const& a, PickOutput const& b) {
    return same(a.hero, b.hero) && same(a.shaded, b.shaded);
}

// Expects picks in proportion to the CPU gather's weight x the pick weight (chi-squared), for the
// hero pick and for the shaded pick, which only takes photons whose face normals agree. Uses 16
// points where both picks have two or more candidates.
void expect_gather_proportions(csktest::Pipeline const& pipe, PickParams const& p,
                               PhotonMapView<RgbPhoton> const& v, std::vector<Vec3f> const& normals,
                               std::vector<PickInput> const& in, Rng& rng) {
    uint32_t const points = 16, draws = 1u << 14;
    std::vector<PickInput> picks;
    std::vector<double> expect_hero(points * v.n), expect_shaded(points * v.n);
    for (PickInput const& q : in) {
        if (picks.size() == points * draws)
            break;
        std::vector<double> hero(v.n), shaded(v.n);
        int n_hero = 0, n_shaded = 0;
        gather(v, q.q, Kernel::Cone, [&](uint32_t i, float w) {
            hero[i] =
                static_cast<double>(w) * static_cast<double>(HeroLuminance{}(v.records[i], q.s));
            shaded[i] = FacesAgree{normals.data()}(i, q.s) ? hero[i] : 0.0;
            n_hero += hero[i] > 0.0;
            n_shaded += shaded[i] > 0.0;
        });
        if (n_hero < 2 || n_shaded < 2)
            continue;
        double const sum_hero = std::accumulate(hero.begin(), hero.end(), 0.0),
                     sum_shaded = std::accumulate(shaded.begin(), shaded.end(), 0.0);
        std::size_t const at = picks.size() / draws * v.n;
        for (uint32_t i = 0; i < v.n; ++i) {
            expect_hero[at + i] = draws * hero[i] / sum_hero;
            expect_shaded[at + i] = draws * shaded[i] / sum_shaded;
        }
        for (uint32_t k = 0; k < draws; ++k) {
            picks.push_back(q);
            picks.back().q.u = rng.u();
        }
    }
    ASSERT_EQ(picks.size(), points * draws);
    std::vector<PickOutput> const got = launch(pipe, p, picks);
    std::vector<double> obs_hero(points * v.n), obs_shaded(points * v.n);
    for (std::size_t k = 0; k < got.size(); ++k) {
        std::size_t const at = k / draws * v.n;
        ASSERT_TRUE(got[k].hero && got[k].shaded) << k;
        ++obs_hero[at + got[k].hero.index];
        ++obs_shaded[at + got[k].shaded.index];
    }
    EXPECT_TRUE(csktest::chi2_test(obs_hero, expect_hero, points));
    EXPECT_TRUE(csktest::chi2_test(obs_shaded, expect_shaded, points));
}

} // namespace

// Under IEEE arithmetic (-fmad=false): picks are bitwise equal at OptiX's level 0 and at its
// default level, they follow the CPU gather's weight x the pick weight, and a map with n = 0
// traces nothing even though its handle holds photons.
TEST_F(OptixTest, IeeePicksAgreeAcrossLevelsAndFollowTheGather) {
    if (csktest::optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0)
        GTEST_SKIP() << "the test builds both levels itself";
    csktest::Programs const programs = pick_programs(CSK_IR_pick_ieee);
    csktest::Pipeline const pipe(context, programs);
    csktest::Pipeline const pipe0(context, programs, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0);
    ASSERT_TRUE(pipe && pipe0);
    Rng rng{23};
    with_map(context, rng, [&](auto const& v, auto const& normals, auto p) {
        std::vector<PickInput> const in = queries(rng, v, 1u << 16);
        std::vector<PickOutput> const out = launch(pipe, p, in), out0 = launch(pipe0, p, in);
        uint32_t levels_differ = 0, picked = 0;
        for (std::size_t i = 0; i < in.size(); ++i) {
            levels_differ += !same(out[i], out0[i]);
            picked += bool(out[i].hero);
        }
        EXPECT_EQ(levels_differ, 0u);
        EXPECT_GT(picked, in.size() / 4);

        expect_gather_proportions(pipe, p, v, normals, in, rng);

        p.map.n = 0;
        int found = 0;
        for (PickOutput const& o : launch(pipe, p, in))
            found += bool(o.hero) + bool(o.shaded);
        EXPECT_EQ(found, 0);
    });
}

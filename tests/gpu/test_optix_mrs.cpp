// mr-sanders' device code beside the library's (plan-m3 GL6b, critic G11): the core functions
// under its fast math (parity.cu), and its photon lookup programs beside csk::optix's over one map
// (pick.cu), under its fast math and under IEEE arithmetic.
#include "optix_harness.h"
#include "programs.h"

// After OptiX's headers, so that gpu::DeviceDesc fills in their table.
#include <causticskit/causticskit_gpu.hpp>

#include <cstdio>
#include <numeric>
#include <vector>

#include "../support.h"

using namespace csk;
using csktest::DeviceArray;
using csktest::OptixTest;
using csktest::Rng;

namespace {

// The core functions' inputs, drawn as test_core.cpp's MatchesMrs tests draw them.
std::vector<ParityInput> parity_inputs(uint32_t n) {
    using csktest::kInf;
    using csktest::kNaN;
    Rng rng{17};
    float const pdfs[] = {0.0f, 1e-30f, 1.0f, 1e30f, kInf, kNaN};
    float const times[] = {0.0f, 1.0f, 0.5f, -1.0f, kNaN, 1e-3f, 0.999f};
    float const credits[] = {0.0f, -0.0f, -1.0f, 1e6f, 1e7f, kInf, -kInf, kNaN, 1e-8f};
    std::vector<ParityInput> in(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto const pdf = [&] { return i % 4 ? rng.log_in(-30.0f, 30.0f) : pdfs[rng.next() % 6]; };
        auto const time = [&](float a, float b) {
            return i % 5 ? rng.in(a, b) : times[rng.next() % 7];
        };
        ParityInput& p = in[i];
        p.pb = pdf();
        p.pl = pdf();
        p.delta = rng.next() & 1;
        p.time = {time(0.0f, 1.0f), time(0.0f, 1.0f)};
        p.u = time(-0.1f, 1.0f);
        p.w = i % 8 ? rng.log_in(-30.0f, 25.0f) : credits[rng.next() % 9];
        p.before = rng.box(0.0f, 2.0f);
        p.f = rng.box(0.0f, 1.5f);
        p.after = p.before * p.f;
        p.eta = rng.in(0.3f, 3.0f);
        csktest::beam_case(rng, true, p.beam, p.q);
        p.rec = {rng.box(0.0f, 2.0f), rng.box(0.0f, 3.0f)};
        p.med = {rng.box(0.0f, 1.0f), rng.box(0.0f, 2.0f), rng.in(-1.0f, 1.0f), rng.in(0.0f, 1.0f)};
        p.sigma = rng.log_in(-10.0f, 5.0f);
        p.u_cull = rng.in(-0.1f, 1.1f);
        p.sum = uint64_t{rng.next()} << 32 | rng.next();
    }
    return in;
}

enum class MapKind { Uniform, Clustered, Coincident, Timed };

// 4096 photons (plan-m3 GL6(a), critic G11) under deposited radii: uniform in the unit cube, 8 of
// them of radius +inf; in 16 clusters; or 4 at each of 1024 points, the last two alike. Or timed,
// uniform, under Knn radii. One flux in 8 has no red or green. f(view, params) runs with the
// map uploaded under an IAS, mr-sanders' copy of it, and normals (0, 0, 1) or, with `faces`,
// random ones.
template <class F>
void with_map(OptixDeviceContext context, MapKind kind, bool faces, Rng& rng, F&& f) {
    csk::Device dev(csk::DeviceDesc::defaults());
    bool const timed = kind == MapKind::Timed;
    csk::PhotonPass<RgbPhoton> pass(dev, 0, timed);
    {
        auto block = pass.block(0);
        std::vector<Vec3f> centers(16);
        for (Vec3f& c : centers)
            c = rng.box(0.1f, 0.9f);
        Deposit d;
        RgbPhoton r;
        Vec3f point;
        for (uint32_t i = 0; i < 4096; ++i) {
            if (kind != MapKind::Coincident || i % 4 != 3) {
                d = {rng.box(0.0f, 1.0f), rng.in(0.02f, 0.1f)};
                r = {rng.unit(), rng.next() % 8 ? rng.box(0.0f, 1.0f) : Vec3f{0.0f, 0.0f, rng.u()}};
            }
            if (kind == MapKind::Uniform && i < 8)
                d.radius = csktest::kInf;
            if (kind == MapKind::Clustered)
                d = {centers[i % 16] + rng.box(-0.05f, 0.05f), rng.in(0.05f, 0.15f)};
            if (kind == MapKind::Coincident)
                d.pos = i % 4 ? point : (point = d.pos);
            block.push(d, r, {rng.u(), i % 3 ? rng.in(0.01f, 0.5f) : 1.0f});
        }
    }
    csk::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, timed ? csk::Radius::knn(16, 0.3f) : csk::Radius::deposited()));
    PhotonMapView<RgbPhoton> const v = map.view<RgbPhoton>();

    csk::gpu::DeviceDesc gd;
    gd.optix_context = context;
    csk::gpu::Device const gdev(gd);
    csk::gpu::PhotonMap gmap(gdev);
    ASSERT_TRUE(gmap.upload(map));
    std::vector<mrs::SurfacePhoton> mp(v.n);
    std::vector<mrs::PhotonTime> mt;
    std::vector<Vec3f> normals(v.n, Vec3f{0.0f, 0.0f, 1.0f});
    for (uint32_t i = 0; i < v.n; ++i) {
        RgbPhoton const& r = v.records[i];
        mp[i].pos = {v.nodes[i].pos.x, v.nodes[i].pos.y, v.nodes[i].pos.z};
        mp[i].flux = {r.flux.x, r.flux.y, r.flux.z};
        mp[i].radius = v.nodes[i].radius;
        mp[i].guide_pair = i; // what photon_lookup returns of the photon
        if (timed)
            mt.push_back({v.times[i].t, v.times[i].h});
        if (faces)
            normals[i] = rng.unit();
    }
    DeviceArray<mrs::SurfacePhoton> const photons(mp);
    DeviceArray<mrs::PhotonTime> const times(mt);
    DeviceArray<Vec3f> const d_normals(normals);
    PickParams p{};
    p.map = gmap.photons<RgbPhoton>();
    p.normals = d_normals.get();
    p.photon_accel = gmap.handle();
    p.photons = {photons.get(), v.n, timed ? times.get() : nullptr};
    p.render_space = mrs::render_space();
    f(v, normals, p);
}

// n queries: at random or near a photon, at a point or clipped (r_g > 0), with a camera time
// or none, hero -1 to 2; the face normal (0, 0, 1), or a random one with `faces`.
std::vector<PickInput> queries(Rng& rng, PhotonMapView<RgbPhoton> const& v, uint32_t n,
                               bool faces) {
    std::vector<PickInput> in(n);
    for (PickInput& p : in) {
        p.q.x = rng.next() % 2 ? rng.box(-0.1f, 1.1f)
                               : v.nodes[rng.next() % v.n].pos + rng.box(-0.05f, 0.05f);
        p.q.u = rng.u();
        p.q.r = rng.next() % 2 ? 0.0f : rng.in(0.01f, 0.2f);
        p.q.time = rng.next() % 3 ? rng.u() : -1.0f;
        p.s = {rng.next() % 4 - 1, faces ? rng.unit() : Vec3f{0.0f, 0.0f, 1.0f}};
    }
    return in;
}

csktest::Programs pick_programs(char const* module) {
    csktest::Programs p;
    p.modules = {module};
    p.raygen = {0, "__raygen__pick"};
    p.hit = {{{0, "__intersection__photon"}, {0, "__anyhit__photon"}, {}},
             {{0, "__intersection__hero"}, {0, "__anyhit__pick"}, {}},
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

bool same(Vec3f a, mrs::Color3f b) {
    return same(a, Vec3f{b.r, b.g, b.b});
}
bool same(mrs::Color3f a, mrs::Color3f b) {
    return same(Vec3f{a.r, a.g, a.b}, b);
}
bool same(Picked a, Picked b) {
    return a.index == b.index && same(a.scale, b.scale);
}
bool same(PickOutput const& a, PickOutput const& b) {
    return same(a.hero, b.hero) && same(a.shaded, b.shaded) && same(a.flux, b.flux) &&
           a.mrs.found == b.mrs.found && a.mrs.guide_pair == b.mrs.guide_pair &&
           same(a.mrs.flux, b.mrs.flux);
}

// The hero pick as mr-sanders' photon_lookup, bitwise: the same photon and its flux x scale;
// where every face agrees, the pointer pick as the hero pick. Returns the photons found.
uint32_t expect_mrs(std::vector<PickOutput> const& out, bool faces) {
    uint32_t found = 0, differ = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        PickOutput const& o = out[i];
        bool const ok = o.hero.index == (o.mrs.found ? o.mrs.guide_pair : kNone) &&
                        (!o.mrs.found || same(o.flux, o.mrs.flux)) &&
                        (faces || same(o.shaded, o.hero));
        if (!ok && differ++ == 0)
            ADD_FAILURE() << "query " << i << ": hero " << o.hero.index << " " << o.hero.scale
                          << ", shaded " << o.shaded.index << " " << o.shaded.scale << ", mrs "
                          << (o.mrs.found ? o.mrs.guide_pair : kNone);
        found += o.mrs.found;
    }
    EXPECT_EQ(differ, 0u);
    return found;
}

// E[pick] = gather (plan-m3 GL6(b)): 16 points that the hero pick and the shaded one find two or
// more photons about, each picked 2^14 times, against the CPU gather's weights x the pick weight,
// the shaded pick's where the faces agree.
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

// Critic G11: each function bitwise as mr-sanders', 2^18 inputs, but FixedSum, which rounds where
// BeamSum truncates: bitwise as the CPU's, added to a random sum. (Not as __float2ull_rn's: the
// low word this kernel stored of it was wrong for 43% of inputs, though nvcc's PTX is right, M5
// fixA-F1; BeamSum's PTX stores the same way.)
TEST_F(OptixTest, CoreMatchesMrsUnderFastMath) {
    std::vector<ParityInput> const in = parity_inputs(1u << 18);
    DeviceArray<ParityInput> const d(in);
    DeviceArray<ParityPair> out(in.size() * kChecks);
    csktest::Programs p;
    p.modules = {CSK_IR_parity_fast};
    p.raygen = {0, "__raygen__parity"};
    csktest::Pipeline const pipe(context, p);
    ASSERT_TRUE(pipe);
    pipe.launch(ParityParams{d.get(), out.get()}, static_cast<unsigned>(in.size()));
    std::vector<ParityPair> const r = out.download();
    uint32_t differ[kChecks] = {}, hits = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        for (uint32_t c = 0; c < kBeamSum; ++c)
            differ[c] += r[i * kChecks + c].lib != r[i * kChecks + c].mrs;
        for (uint32_t c = kBeamSum; c < kChecks; c += 2) {
            ParityPair const* w = &r[i * kChecks + c];
            FixedSum<1> cpu{{in[i].sum}};
            cpu.add(0, in[i].rec.flux[static_cast<int>(c - kBeamSum) / 2] * in[i].w);
            differ[c] += (uint64_t{w[1].lib} << 32 | w[0].lib) != cpu.fx[0];
        }
        hits += r[i * kChecks + kBeamHit].lib;
    }
    for (uint32_t c = 0; c < kChecks; ++c)
        EXPECT_EQ(differ[c], 0u) << "ParityCheck " << c;
    std::printf("%u of %zu beams hit\n", hits, in.size());
    EXPECT_GT(hits, in.size() / 20);
}

// Plan-m3 GL6(a): mr-sanders' photon programs and the library's over one map, under its fast
// math, pick the same photon with the same scale, bitwise, 2^18 queries a map.
TEST_F(OptixTest, PickMatchesMrsUnderFastMath) {
    csktest::Pipeline const pipe(context, pick_programs(CSK_IR_pick_fast));
    ASSERT_TRUE(pipe);
    Rng rng{19};
    for (MapKind kind :
         {MapKind::Uniform, MapKind::Clustered, MapKind::Coincident, MapKind::Timed}) {
        SCOPED_TRACE(static_cast<int>(kind));
        with_map(context, kind, false, rng, [&](auto const& v, auto const&, PickParams const& p) {
            std::vector<PickInput> const in = queries(rng, v, 1u << 18, false);
            uint32_t const found = expect_mrs(launch(pipe, p, in), false);
            std::printf("map %d: %u of %zu queries found a photon\n", static_cast<int>(kind), found,
                        in.size());
            EXPECT_GT(found, in.size() / 4);
        });
    }
}

// Plan-m3 GL6(b), under IEEE arithmetic (-fmad=false): mr-sanders' and the library's picks at
// OptiX's level 0 as at its default, bitwise, and as mr-sanders'; picks in proportion to the
// CPU gather's weights x the pick weight, the pointer pick's under its face-normal test; and a
// map of n = 0 traces nothing, though its handle holds photons.
TEST_F(OptixTest, IeeePicksAgreeAcrossLevelsAndFollowTheGather) {
    if (csktest::optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0)
        GTEST_SKIP() << "the test builds both levels itself";
    csktest::Programs const programs = pick_programs(CSK_IR_pick_ieee);
    csktest::Pipeline const pipe(context, programs);
    csktest::Pipeline const pipe0(context, programs, OPTIX_COMPILE_OPTIMIZATION_LEVEL_0);
    ASSERT_TRUE(pipe && pipe0);
    Rng rng{23};
    with_map(
        context, MapKind::Clustered, true, rng, [&](auto const& v, auto const& normals, auto p) {
            std::vector<PickInput> const in = queries(rng, v, 1u << 16, true);
            std::vector<PickOutput> const out = launch(pipe, p, in), out0 = launch(pipe0, p, in);
            uint32_t levels_differ = 0;
            for (std::size_t i = 0; i < in.size(); ++i)
                levels_differ += !same(out[i], out0[i]);
            EXPECT_EQ(levels_differ, 0u);
            EXPECT_GT(expect_mrs(out, true), in.size() / 4);

            expect_gather_proportions(pipe, p, v, normals, in, rng);

            p.map.n = 0;
            int found = 0;
            for (PickOutput const& o : launch(pipe, p, in))
                found += bool(o.hero) + bool(o.shaded);
            EXPECT_EQ(found, 0);
        });
}

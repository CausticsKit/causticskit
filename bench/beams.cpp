// Photon beams [Jar11 7.3, CK20 6.2]: a pass's BVH build and a camera ray's gather.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

CSK_NAMESPACE_USE

namespace {

using csk::RgbBeam;
using csk::Vec3f;
using csk::beam::Header;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kBlock = 4096; // beams a host task pushes
constexpr uint32_t kQueries = 1u << 12;

// The query medium, isotropic, albedo 1 and culled at half density, and the beams' record
// (the beam tests').
csk::HgMedium const kMedium{Vec3f(0.5f), Vec3f(0.5f), 0.0f, 0.25f};
RgbBeam const kRecord{Vec3f(1.f), Vec3f(0.5f), csk::kNone, std::numeric_limits<float>::infinity()};

Vec3f normalize(Vec3f v) {
    return v / length(v);
}

// n segments in the unit cube as photons leave them, the beam tests' input: one to four
// chunks of 0.1 a photon, radii 0.005 + 0.03 u^2.
std::vector<Header> beams(uint32_t n) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<Header> b;
    while (b.size() < n) {
        Vec3f x{u(rng), u(rng), u(rng)};
        for (int c = 1 + static_cast<int>(4.f * u(rng)); c > 0; --c) {
            Vec3f const y = x + normalize(Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f)) * 0.1f;
            b.push_back({x, y, 0.005f + 0.03f * u(rng) * u(rng)});
            x = y;
        }
    }
    b.resize(n);
    return b;
}

// A timed pass's beams each meet something that moves, at a time of their own.
void fill(csk::BeamDeposits<RgbBeam> const& pass, std::vector<Header> const& hs,
          bool timed = false) {
    auto const n = static_cast<uint32_t>(hs.size());
    for (uint32_t b = 0; b * kBlock < n; ++b) {
        auto block = pass.block(b);
        for (uint32_t i = b * kBlock; i < std::min(n, (b + 1) * kBlock); ++i)
            block.push(hs[i], kRecord,
                       timed ? csk::PhotonTime{static_cast<float>(i % 4093u) / 4093.0f, 0.5f}
                             : csk::PhotonTime{});
    }
}

// A build alone, its beams already pushed by the host's tasks: a timed pass's finds every
// beam's width in time too.
void build(benchmark::State& state, uint32_t n, uint32_t threads, bool timed,
           CSKBuildQuality quality) {
    std::vector<Header> const hs = beams(n);
    csk::DeviceDesc dd;
    dd.threads = threads;
    csk::Device const dev(dd);
    csk::BeamDeposits<RgbBeam> const pass(dev, {.timed = timed, .capacity = n});
    csk::BeamMapDesc bd;
    bd.build_quality = quality;
    csk::BeamMap map(dev, bd);
    for (auto _ : state) {
        fill(pass, hs, timed);
        auto const t0 = Clock::now();
        bool const ok = map.build(pass, 1.0f);
        state.SetIterationTime(std::chrono::duration<double>(Clock::now() - t0).count());
        if (!ok) {
            state.SkipWithError("the build failed");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() * n);
}

// A map and camera rays across the cube, upward, each window its whole crossing.
struct Scene {
    csk::Device dev{csk::DeviceDesc{}};
    csk::BeamMap map{dev};
    csk::BeamMapView<RgbBeam> view;
    std::vector<csk::beam::Query> q;
    double found = 0.0; // beams a window meets, on average
    bool ok;

    explicit Scene(uint32_t n) : q(kQueries) {
        csk::BeamDeposits<RgbBeam> const pass(dev, {.capacity = n});
        fill(pass, beams(n));
        ok = map.build(pass, 1.0f);
        view = map.view<RgbBeam>();
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        uint64_t total = 0;
        for (csk::beam::Query& x : q) {
            x.origin = {u(rng), u(rng), -0.5f};
            x.dir = normalize(Vec3f{u(rng), u(rng), 1.5f} - x.origin);
            x.t_far = 3.0f;
            x.u_width = u(rng);
            x.w_pixel = 0.001f;
            ok = ok && map.gather(x, [&](uint32_t, csk::beam::Hit const&, float) { ++total; });
        }
        found = static_cast<double>(total) / kQueries;
    }
};

// What a window's beams add, through the host's functor.
void gather(benchmark::State& state, uint32_t n) {
    static Scene const scenes[] = {Scene(10000), Scene(100000)};
    Scene const& s = scenes[n == 10000 ? 0 : 1];
    if (!s.ok) {
        state.SkipWithError("the build or a gather failed");
        return;
    }
    uint32_t j = 0;
    for (auto _ : state) {
        csk::beam::Query const& q = s.q[j++ & (kQueries - 1)];
        Vec3f sum;
        s.map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
            sum = sum + kMedium(s.view[i], h, q) * kt;
        });
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations());
    state.counters["found"] = s.found;
}

[[maybe_unused]] bool const registered = [] {
    for (uint32_t n : {10000u, 100000u}) {
        std::string const at = "/n:" + std::to_string(n);
        for (uint32_t t : {1u, 0u}) {
            struct {
                char const* name;
                bool timed;
                CSKBuildQuality quality;
            } const builds[] = {{"build", false, CSK_BUILD_QUALITY_HIGH},
                                {"build_timed", true, CSK_BUILD_QUALITY_HIGH},
                                {"build_low", false, CSK_BUILD_QUALITY_LOW}};
            for (auto const& b : builds)
                benchmark::RegisterBenchmark(std::string("beams/") + b.name + at +
                                                 (t ? "/threads:1" : "/threads:all"),
                                             build, n, t, b.timed, b.quality)
                    ->UseManualTime()
                    ->Unit(benchmark::kMillisecond);
        }
        benchmark::RegisterBenchmark("beams/gather" + at, gather, n)->Unit(benchmark::kMicrosecond);
    }
    return true;
}();

} // namespace

// The emission guide [CK20 4-5]: a Pairs guide's build, update and sampling at a scene's
// sizes, 256 cells a pair (tile_res 16, the default).
#include <causticskit/causticskit.hpp>

#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

CSK_NAMESPACE_USE

namespace {

constexpr uint32_t kU = 1u << 16; // uniforms a sampling benchmark cycles through

// The guide tests' scene: the first emitter infinite, casters over a 4 x 4 x 1 box, and
// positive priors.
struct Scene {
    std::vector<CSKEmitter> emitters;
    std::vector<CSKCaster> casters;
    std::vector<float> priors;

    Scene(uint32_t lights, uint32_t n_casters) {
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (uint32_t e = 0; e < lights; ++e)
            emitters.push_back({10 + e, e == 0});
        for (uint32_t c = 0; c < n_casters; ++c)
            casters.push_back({100 + c, {u(rng) * 4 - 2, u(rng) * 4 - 2, u(rng)}, 0.5f + u(rng)});
        for (uint32_t i = 0; i < lights * n_casters; ++i)
            priors.push_back(0.1f + 10 * u(rng));
    }
    csk::GuideDesc desc() const {
        return csk::GuideDesc::pairs(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                     casters.data(), static_cast<uint32_t>(casters.size()),
                                     priors.data());
    }
};

// A guide built and taught a pass's credits, as many as cells and peaked on a few, as the
// guide tests credit.
struct Taught {
    csk::Device dev{csk::DeviceDesc{}};
    csk::Guide g{dev};
    bool ok;

    explicit Taught(Scene const& s) : ok(g.build(s.desc())) {
        csk::guide::FeedbackView const f = g.feedback();
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (uint32_t i = 0; i < f.n; ++i) {
            auto const id = static_cast<uint32_t>(std::pow(u(rng), 3.0f) * static_cast<float>(f.n));
            csk::guide::credit(f, csk::guide::Channel::Surface, id, 3.0f * u(rng));
        }
        ok = ok && g.update(1);
    }
};

void build(benchmark::State& state, uint32_t lights, uint32_t casters) {
    Scene const s(lights, casters);
    csk::Device const dev{csk::DeviceDesc{}};
    csk::Guide g(dev);
    for (auto _ : state)
        if (!g.build(s.desc())) {
            state.SkipWithError("the build failed");
            break;
        }
}

// Before every pass: folds the credits into the table [CK20 eqs. 6-7], whose cost does not
// depend on them.
void update(benchmark::State& state, uint32_t lights, uint32_t casters) {
    Taught t{Scene(lights, casters)};
    if (!t.ok) {
        state.SkipWithError("the build failed");
        return;
    }
    uint32_t k = 2;
    for (auto _ : state)
        if (!t.g.update(k++)) {
            state.SkipWithError("the update failed");
            break;
        }
}

// One photon's pair and cell [CK20 eqs. 3-4].
void sample(benchmark::State& state, uint32_t lights, uint32_t casters) {
    Taught const t{Scene(lights, casters)};
    if (!t.ok) {
        state.SkipWithError("the build failed");
        return;
    }
    csk::guide::GuideView const v = t.g.view();
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<csk::Vec2f> us(2 * std::size_t{kU});
    for (csk::Vec2f& x : us)
        x = {u(rng), u(rng)};
    uint32_t i = 0;
    for (auto _ : state) {
        uint32_t const j = 2 * (i & (kU - 1));
        csk::guide::Sample s = csk::guide::sample(v, i++, us[j], us[j + 1]);
        benchmark::DoNotOptimize(s);
    }
}

[[maybe_unused]] bool const registered = [] {
    uint32_t const sizes[][2] = {{2, 8}, {8, 64}, {16, 256}}; // lights, casters
    for (auto const& [lights, casters] : sizes) {
        std::string const at =
            "/lights:" + std::to_string(lights) + "/casters:" + std::to_string(casters);
        benchmark::RegisterBenchmark("guide/build" + at, build, lights, casters)
            ->Unit(benchmark::kMillisecond);
        benchmark::RegisterBenchmark("guide/update" + at, update, lights, casters)
            ->Unit(benchmark::kMillisecond);
        benchmark::RegisterBenchmark("guide/sample" + at, sample, lights, casters);
    }
    return true;
}();

} // namespace

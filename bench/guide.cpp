// Emission guide benchmarks [CK20 4-5]: a Pairs guide's build, update, sampling and credits, at
// 256 cells per pair (the default tile_res of 16).
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "frame.h"

CSK_NAMESPACE_USE

namespace {

using namespace bench;

constexpr uint32_t kPhotons = 1u << 20; // per pass

std::vector<float> uniforms(std::size_t n) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> v(n);
    std::generate(v.begin(), v.end(), [&] { return u(rng); });
    return v;
}

// A random scene: the first emitter is infinite, the casters lie in a 4 x 4 x 1 box, and the
// priors are positive.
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

// A guide after one pass of feedback: as many credits as cells, concentrated on a few cells.
struct Taught {
    csk::Device dev{csk::DeviceDesc{}};
    csk::Guide g{dev};

    explicit Taught(Scene const& s) {
        build(s);
        csk::guide::FeedbackView const f = g.feedback();
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (uint32_t i = 0; i < f.n; ++i) {
            auto const id = static_cast<uint32_t>(std::pow(u(rng), 3.0f) * static_cast<float>(f.n));
            csk::guide::credit(f, csk::guide::Channel::Surface, id, 3.0f * u(rng));
        }
        update(1);
    }
    void build(Scene const& s) { check(g.build(s.desc()), "the build failed"); }
    void update(uint32_t k) { check(g.update(k), "an update failed"); }
};

[[maybe_unused]] bool const registered = [] {
    uint32_t const sizes[][2] = {{2, 8}, {8, 64}, {16, 256}}; // lights, casters
    for (auto const& [lights, casters] : sizes) {
        std::string const of =
            "/lights:" + std::to_string(lights) + "/casters:" + std::to_string(casters);
        Scene const scene(lights, casters);
        add("guide/build" + of, [=](benchmark::State& state) {
            Taught t(scene);
            measure(state, [&] { return seconds([&] { t.build(scene); }); });
        });
        // Folds a pass's credits into the table [CK20 eqs. 6-7]. The cost does not depend on them.
        add("guide/update" + of, [=](benchmark::State& state) {
            Taught t(scene);
            uint32_t k = 2;
            measure(state, [&] { return seconds([&] { t.update(k++); }); });
        });
        // Samples a pair and a cell for each of a million photons [CK20 eqs. 3-4].
        add("guide/sample" + of, [=](benchmark::State& state) {
            Taught const t(scene);
            csk::guide::GuideView const v = t.g.view();
            std::vector<float> const u = uniforms(4 * std::size_t{kPhotons});
            measure(state, [&] {
                return frame(kPhotons, [&](std::size_t i) {
                    float const* const x = &u[4 * i];
                    return csk::guide::sample(v, {x[0], x[1]}, {x[2], x[3]}).density;
                });
            });
        });
        // A million credits to one table from all CPUs, distributed as in Taught.
        add("guide/credit" + of, [=](benchmark::State& state) {
            Taught const t(scene);
            csk::guide::FeedbackView const f = t.g.feedback();
            std::vector<float> const u = uniforms(2 * std::size_t{kPhotons});
            std::vector<uint32_t> id(kPhotons);
            for (uint32_t i = 0; i < kPhotons; ++i)
                id[i] = static_cast<uint32_t>(std::pow(u[2 * i], 3.0f) * static_cast<float>(f.n));
            measure(state, [&] {
                return frame(kPhotons, [&](std::size_t i) {
                    csk::guide::credit(f, csk::guide::Channel::Surface, id[i], 3.0f * u[2 * i + 1]);
                    return 0;
                });
            });
        });
    }
    return true;
}();

} // namespace

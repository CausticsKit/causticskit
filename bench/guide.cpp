// The emission guide [CK20 4-5]: a Pairs guide's build, update and sampling at a scene's
// sizes, 256 cells a pair (tile_res 16, the default), and its credits from every CPU.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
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

// guide::credit with its add a compare-and-swap loop that stops at UINT64_MAX, as Cycles
// makes an atomic the hardware lacks (intern/cycles/util/atomic.h:63-80): plan-m5 GH10's
// candidate, which Q2 rejected for the library's fetch-add and fix-up.
void credit_cas(csk::guide::FeedbackView const& f, uint32_t id, float w) {
    if (id >= f.n)
        return;
    if (uint64_t const q = csk::guide::quantize(w)) {
        std::atomic_ref<uint64_t> a(f.surface[id]);
        uint64_t s = a.load(std::memory_order_relaxed);
        while (!a.compare_exchange_weak(s, s + q < s ? UINT64_MAX : s + q,
                                        std::memory_order_relaxed)) {
        }
    }
}

// Credits drawn as Taught's, on 16 lights by 256 casters: 2^20 cells. Checked once: from 0 both
// adds give the same sums, and from UINT64_MAX - 1 the compare-and-swap one stops at UINT64_MAX.
struct Crediting {
    csk::Device dev{csk::DeviceDesc{}};
    csk::Guide g{dev};
    std::vector<std::pair<uint32_t, float>> c;
    std::string error;

    Crediting() {
        if (!g.build(Scene(16, 256).desc())) {
            error = "the build failed";
            return;
        }
        // The beam channel holds the compare-and-swap add's sums.
        csk::guide::FeedbackView const f = g.feedback(), cas{f.beam, f.beam, f.n};
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (uint32_t i = 0; i < kU; ++i) {
            auto const id = static_cast<uint32_t>(std::pow(u(rng), 3.0f) * static_cast<float>(f.n));
            float const w = 3.0f * u(rng);
            c.emplace_back(id, w);
            csk::guide::credit(f, csk::guide::Channel::Surface, id, w);
            credit_cas(cas, id, w);
        }
        bool same = std::equal(f.surface, f.surface + f.n, f.beam);
        std::fill_n(f.beam, f.n, UINT64_MAX - 1);
        for (auto const& [id, w] : c)
            credit_cas(cas, id, w);
        for (uint32_t i = 0; i < f.n; ++i)
            same = same && f.beam[i] == (f.surface[i] ? UINT64_MAX : UINT64_MAX - 1);
        if (!same)
            error = "the compare-and-swap add does not sum or stop as it should";
    }
};

// Every thread credits from its own place in the credits, with the library's add or the
// compare-and-swap loop, both stopping at UINT64_MAX.
template <bool kCas> void credit(benchmark::State& state) {
    static Crediting const c;
    if (!c.error.empty()) {
        state.SkipWithError(c.error);
        return;
    }
    csk::guide::FeedbackView const f = c.g.feedback();
    auto i = static_cast<uint32_t>(state.thread_index()) * (kU / 64);
    for (auto _ : state) {
        auto const& [id, w] = c.c[i++ & (kU - 1)];
        if constexpr (kCas)
            credit_cas(f, id, w);
        else
            csk::guide::credit(f, csk::guide::Channel::Surface, id, w);
    }
    state.SetItemsProcessed(state.iterations());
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
    benchmark::RegisterBenchmark("guide/credit/lib/lights:16/casters:256", credit<false>)
        ->ThreadPerCpu()
        ->UseRealTime();
    benchmark::RegisterBenchmark("guide/credit/cas/lights:16/casters:256", credit<true>)
        ->ThreadPerCpu()
        ->UseRealTime();
    return true;
}();

} // namespace

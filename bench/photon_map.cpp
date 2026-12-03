// Photon maps (PLAN.md 9, M1's baseline): builds by radius policy and lookups by kernel
// density, beside mr-sanders' (tests/mrs/photon_map_ref.h) on the same input where it has
// them, and Q17's two layouts of one tree (PLAN.md 12).
#include <opencaustics/opencaustics.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include "mrs/photon_map_ref.h"

OC_NAMESPACE_USE

namespace {

using oc::RgbPhoton;
using oc::Vec3f;
using Clock = std::chrono::steady_clock;

float const kSceneRadius = 1.0f;                       // Knn's cap, the receiver's size
oc::Luminance const kLum{{0.2722f, 0.6741f, 0.0537f}}; // the reference's (ACEScg)
constexpr uint32_t kBlock = 4096;                      // deposits a host task pushes
constexpr uint32_t kQueries = 1u << 16;
constexpr uint32_t kChecked = 4096; // queries whose results are compared across layouts
constexpr uint32_t kMaxDensity = 128;

enum Dist { kCaustic, kUniform };
char const* const kDistName[] = {"caustic", "uniform"};

enum Policy { kKnn, kGlobal, kDeposited, kTimedKnn };
char const* const kPolicyName[] = {"knn", "global", "deposited", "timed_knn"};

// The value last asked for, made from its key: benchmarks are registered in key order, so
// each is made once and only one is held.
template <class V, class... K> V const& last(K... key) {
    static std::mutex m;
    static std::unique_ptr<V> v;
    static std::tuple<K...> k;
    std::scoped_lock const lock(m);
    if (!v || k != std::tuple<K...>(key...)) {
        v.reset();
        v = std::make_unique<V>(key...);
        k = {key...};
    }
    return *v;
}

// A pass's deposits on a receiver, the plane z = 0. Caustic is mr-sanders' map test input
// (tests/render/test_photon_map.cpp): two thirds in a focus of sigma 0.05 and a third
// uniform over the unit square; uniform, the unit square. Times as the map tests': a third
// of the paths meet nothing that moves. A payload's guide id is its deposit's index.
struct Deposits {
    std::vector<oc::Deposit> d;
    std::vector<RgbPhoton> rec;
    std::vector<oc::PhotonTime> t;

    Deposits(Dist dist, uint32_t n, uint32_t seed = 1) : d(n), rec(n), t(n) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::normal_distribution<float> g(0.f, 0.05f);
        for (uint32_t i = 0; i < n; ++i) {
            d[i].pos = dist == kCaustic && i % 3 ? Vec3f{0.5f + g(rng), 0.5f + g(rng), 0.f}
                                                 : Vec3f{u(rng), u(rng), 0.f};
            d[i].radius = 0.005f + 0.03f * u(rng); // Deposited's
            rec[i].dir = {0.f, 0.f, 1.f};
            rec[i].flux = {0.5f + u(rng), 0.5f + u(rng), 0.5f + u(rng)};
            rec[i].guide = i;
            rec[i].light_pdf = u(rng);
            t[i] = {u(rng), i % 3 ? 0.0f : 1.0f};
        }
    }
};

void fill(oc::PhotonPass<RgbPhoton> const& pass, Deposits const& in, bool timed) {
    auto const n = static_cast<uint32_t>(in.d.size());
    for (uint32_t b = 0; b * kBlock < n; ++b) {
        auto block = pass.block(b);
        for (uint32_t i = b * kBlock; i < std::min(n, (b + 1) * kBlock); ++i)
            block.push(in.d[i], in.rec[i], timed ? in.t[i] : oc::PhotonTime{});
    }
}

// A node and its payload as mr-sanders' record.
mrs::SurfacePhoton surface_photon(oc::PhotonNode const& n, RgbPhoton const& r) {
    mrs::SurfacePhoton p;
    p.pos = n.pos;
    p.dir_in = r.dir;
    p.flux = {r.flux.x, r.flux.y, r.flux.z};
    p.radius = n.radius;
    p.reach = n.oc_reach;
    p.guide_pair = r.guide;
    p.axis = n.oc_axis & 3u;
    p.light_pdf = r.light_pdf;
    return p;
}

// Global: KZ11's alpha at its first pass; Knn: mr-sanders' Np.
oc::Radius radius(Policy p) {
    if (p == kGlobal)
        return oc::Radius::global(0.01f, 2.0f / 3.0f, 0);
    if (p == kDeposited)
        return oc::Radius::deposited();
    return oc::Radius::knn(mrs::kCausticNp, kSceneRadius);
}

double seconds(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// A build, its deposits already pushed by the host's tasks: it joins their blocks (the
// pass's take, which frees them), then builds.
void build_lib(benchmark::State& state, Dist dist, uint32_t n, Policy policy, uint32_t threads) {
    Deposits const& in = last<Deposits>(dist, n);
    oc::DeviceDesc dd;
    dd.threads = threads;
    oc::Device const dev(dd);
    bool const timed = policy == kTimedKnn;
    oc::PhotonPass<RgbPhoton> const pass(dev, n, timed);
    oc::PhotonMap map(dev);
    oc::Radius const r = radius(policy);
    for (auto _ : state) {
        fill(pass, in, timed);
        auto const t0 = Clock::now();
        bool const ok = map.build(pass, r);
        state.SetIterationTime(seconds(t0));
        if (!ok) {
            state.SkipWithError("the build failed");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() * n);
}

// mr-sanders' photon_tracer.cpp join(), verbatim.
// clang-format off
template <class T>
std::vector<T> join(std::vector<std::vector<T>> const& blocks) {
    std::vector<T> all;
    size_t total = 0;
    for (auto const& v : blocks) total += v.size();
    all.reserve(total);
    for (auto const& v : blocks) all.insert(all.end(), v.begin(), v.end());
    return all;
}
// clang-format on

// mr-sanders' build of the same deposits (Knn(16), its only policy) as photon_tracer.cpp
// runs it, in kBlock blocks: joined, built, and the blocks freed, the library's work above.
// Its reference runs serially.
void build_mrs(benchmark::State& state, Dist dist, uint32_t n, Policy policy) {
    Deposits const& in = last<Deposits>(dist, n);
    std::vector<std::vector<mrs::SurfacePhoton>> photons((n + kBlock - 1) / kBlock);
    std::vector<std::vector<oc::PhotonTime>> times(photons.size());
    for (uint32_t i = 0; i < n; ++i) {
        oc::PhotonNode node;
        node.pos = in.d[i].pos;
        photons[i / kBlock].push_back(surface_photon(node, in.rec[i]));
        if (policy == kTimedKnn)
            times[i / kBlock].push_back(in.t[i]);
    }
    mrs::PhotonMap ref;
    for (auto _ : state) {
        auto block_photons = photons; // as the tasks leave them, as fill() does
        auto block_photon_times = times;
        auto const t0 = Clock::now();
        ref.build(join(block_photons), join(block_photon_times), kSceneRadius);
        block_photons.clear();
        block_photon_times.clear();
        state.SetIterationTime(seconds(t0));
    }
    state.SetItemsProcessed(state.iterations() * n);
}

// Q17: the library's layout, 24 B nodes and the payload beside them, and mr-sanders', the
// tree's fields inside its 56 B record. Each walks with its own copy of the one walk
// (oc::detail::walk, mrs::walk_photons), and pick and gather below are written once, so
// the two differ only in layout.
struct Split {
    oc::PhotonMapView<RgbPhoton> m;
    template <class R2, class V> void walk(Vec3f x, R2&& reach2, V&& visit) const {
        oc::detail::walk(m.nodes, m.n, x, reach2, visit);
    }
    float radius(uint32_t i) const { return m.nodes[i].radius; }
    float reach(uint32_t i) const { return m.nodes[i].oc_reach; }
    Vec3f flux(uint32_t i) const { return m.records[i].flux; }
};

struct Interleaved {
    mrs::PhotonMapView m;
    template <class R2, class V> void walk(Vec3f x, R2&& reach2, V&& visit) const {
        mrs::walk_photons(m, x, reach2, visit);
    }
    float radius(uint32_t i) const { return m.photons[i].radius; }
    float reach(uint32_t i) const { return m.photons[i].reach; }
    Vec3f flux(uint32_t i) const {
        mrs::Color3f const& f = m.photons[i].flux;
        return {f.r, f.g, f.b};
    }
};

// oc::pick's and oc::gather's bodies with a luminance weight and no times: the payload is
// read only for photons in the kernel.
template <class L> Vec3f q17_pick(L const& l, oc::Query const& q) {
    oc::detail::StreamPick sp{0.0f, q.u};
    uint32_t chosen = oc::kNone;
    float chosen_w = 0.0f;
    l.walk(
        q.x,
        [&](uint32_t i) {
            float const r = oc::kernel_radius(l.reach(i), q.r);
            return r * r;
        },
        [&](uint32_t i, float d2) {
            float const r = oc::kernel_radius(l.radius(i), q.r);
            if (!(d2 < r * r))
                return;
            float const hw = kLum(l.flux(i));
            if (sp.add(oc::kernel(oc::Kernel::Cone, hw, d2, r))) {
                chosen = i;
                chosen_w = hw;
            }
        });
    return chosen == oc::kNone ? Vec3f{} : l.flux(chosen) * (sp.sum / chosen_w);
}

template <class L> Vec3f q17_gather(L const& l, oc::Query const& q) {
    Vec3f sum;
    l.walk(
        q.x,
        [&](uint32_t i) {
            float const r = oc::kernel_radius(l.reach(i), q.r);
            return r * r;
        },
        [&](uint32_t i, float d2) {
            float const r = oc::kernel_radius(l.radius(i), q.r);
            if (d2 < r * r)
                sum = sum + l.flux(i) * oc::kernel(oc::Kernel::Cone, 1.0f, d2, r);
        });
    return sum;
}

// A map whose kernels hold about `density` photons: with Knn(density) radii a point lies
// in about as many photons' discs as each disc holds. Beside it, its tree as mr-sanders'
// records, and queries drawn as the deposits are, in random order.
struct LookupMap {
    oc::Device dev{oc::DeviceDesc{}};
    oc::PhotonMap map{dev};
    uint32_t density;
    oc::PhotonMapView<RgbPhoton> view;
    std::vector<mrs::SurfacePhoton> tree;
    Split split;
    Interleaved interleaved;
    std::vector<oc::Query> q;
    double found = 0.0; // photons in a query's kernel, on average
    std::string error;

    LookupMap(Dist dist, uint32_t n, uint32_t k) : density(k), q(kQueries) {
        oc::PhotonPass<RgbPhoton> const pass(dev, n);
        fill(pass, Deposits(dist, n), false);
        if (!map.build(pass, oc::Radius::knn(k, kSceneRadius))) {
            error = "the build failed";
            return;
        }
        view = map.view<RgbPhoton>();
        for (uint32_t i = 0; i < n; ++i)
            tree.push_back(surface_photon(view.nodes[i], view.records[i]));
        split = {view};
        interleaved = {{tree.data(), n, nullptr}};

        Deposits const at(dist, kQueries, 2);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        uint64_t total = 0;
        for (uint32_t j = 0; j < kQueries; ++j) {
            q[j].x = at.d[j].pos;
            q[j].u = u(rng);
            oc::gather(view, q[j], oc::Kernel::Cone, [&](uint32_t, float) { ++total; });
        }
        found = static_cast<double>(total) / kQueries;

        // The same photons, picked and summed alike in every layout and implementation.
        oc::FluxLuminance<RgbPhoton> const w{view, kLum};
        for (uint32_t j = 0; j < kChecked && error.empty(); ++j) {
            oc::Picked const p = oc::pick(view, q[j], oc::Kernel::Cone, w);
            Vec3f const lib = p ? view[p.index].flux * p.scale : Vec3f{};
            mrs::PhotonQuery const ref =
                mrs::photon_query(interleaved.m, q[j].x, q[j].u, q[j].r, q[j].time, -1);
            Vec3f sum;
            oc::gather(view, q[j], oc::Kernel::Cone,
                       [&](uint32_t i, float wi) { sum = sum + view[i].flux * wi; });
            if (lib != Vec3f{ref.flux.r, ref.flux.g, ref.flux.b} || lib != q17_pick(split, q[j]) ||
                lib != q17_pick(interleaved, q[j]) || sum != q17_gather(split, q[j]) ||
                sum != q17_gather(interleaved, q[j]))
                error = "the layouts' lookups differ";
        }
    }
};

// Per query, one thread or many, each from its own place in the queries.
template <class F>
void lookup(benchmark::State& state, Dist dist, uint32_t n, uint32_t density, F const& f) {
    LookupMap const& m = last<LookupMap>(dist, n, density);
    if (!m.error.empty()) {
        state.SkipWithError(m.error);
        return;
    }
    auto j = static_cast<uint32_t>(state.thread_index()) * (kQueries / 64);
    for (auto _ : state) {
        auto r = f(m, m.q[j++ & (kQueries - 1)]);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations());
    state.counters["found"] = benchmark::Counter(m.found, benchmark::Counter::kAvgThreads);
}

// Lookups as closures, so each inlines into its loop.
auto const pick_lib = [](LookupMap const& m, oc::Query const& q) {
    oc::Picked const p =
        oc::pick(m.view, q, oc::Kernel::Cone, oc::FluxLuminance<RgbPhoton>{m.view, kLum});
    return p ? m.view[p.index].flux * p.scale : Vec3f{};
};

auto const pick_mrs = [](LookupMap const& m, oc::Query const& q) {
    return mrs::photon_query(m.interleaved.m, q.x, q.u, q.r, q.time, -1);
};

auto const gather_lib = [](LookupMap const& m, oc::Query const& q) {
    Vec3f sum;
    oc::gather(m.view, q, oc::Kernel::Cone,
               [&](uint32_t i, float w) { sum = sum + m.view[i].flux * w; });
    return sum;
};

// Jensen's estimate over the `density` nearest, within the receiver [Jen01c 2.3.1].
auto const gather_knn_lib = [](LookupMap const& m, oc::Query const& q) {
    oc::HeapEntry heap[kMaxDensity];
    Vec3f sum;
    float const r2 = oc::gather_knn(m.view, q, m.density, kSceneRadius, heap,
                                    [&](uint32_t i, float) { sum = sum + m.view[i].flux; });
    return sum / (oc::pi<float> * r2);
};

// The CPUs this process may run on, as taskset leaves them.
int cpus() {
#if defined(__linux__)
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof(s), &s) == 0)
        return CPU_COUNT(&s);
#endif
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

[[maybe_unused]] bool const registered = [] {
    for (Dist dist : {kCaustic, kUniform})
        for (uint32_t n : {10000u, 100000u, 1000000u}) {
            std::string const at = std::string("/") + kDistName[dist] + "/n:" + std::to_string(n);
            for (Policy p : {kKnn, kGlobal, kDeposited, kTimedKnn}) {
                for (uint32_t t : {1u, 0u})
                    benchmark::RegisterBenchmark(std::string("build/lib/") + kPolicyName[p] + at +
                                                     (t ? "/threads:1" : "/threads:all"),
                                                 build_lib, dist, n, p, t)
                        ->UseManualTime()
                        ->Unit(benchmark::kMillisecond);
                if (p == kKnn || p == kTimedKnn)
                    benchmark::RegisterBenchmark(std::string("build/mrs/") + kPolicyName[p] + at +
                                                     "/threads:1",
                                                 build_mrs, dist, n, p)
                        ->UseManualTime()
                        ->Unit(benchmark::kMillisecond);
            }
        }

    int const threads = cpus();
    for (Dist dist : {kCaustic, kUniform})
        for (uint32_t n : {100000u, 1000000u})
            for (uint32_t density : {8u, 32u, kMaxDensity}) {
                std::string const at = std::string("/") + kDistName[dist] +
                                       "/n:" + std::to_string(n) +
                                       "/density:" + std::to_string(density);
                auto const add = [&](std::string const& name, auto f) {
                    return benchmark::RegisterBenchmark(
                               name + at,
                               [=](benchmark::State& s) { lookup(s, dist, n, density, f); })
                        ->UseRealTime();
                };
                add("lookup/pick/lib", pick_lib);
                add("lookup/pick/mrs", pick_mrs);
                add("lookup/gather/lib", gather_lib);
                add("lookup/gather_knn/lib", gather_knn_lib);
                // Q17 also on every CPU at once, where records compete for the caches.
                auto const q17 = [&](std::string const& name, auto f) {
                    add(name, f);
                    if (threads > 1)
                        add(name, f)->Threads(threads);
                };
                q17("q17/pick/split",
                    [](LookupMap const& m, oc::Query const& q) { return q17_pick(m.split, q); });
                q17("q17/pick/interleaved", [](LookupMap const& m, oc::Query const& q) {
                    return q17_pick(m.interleaved, q);
                });
                q17("q17/gather/split",
                    [](LookupMap const& m, oc::Query const& q) { return q17_gather(m.split, q); });
                q17("q17/gather/interleaved", [](LookupMap const& m, oc::Query const& q) {
                    return q17_gather(m.interleaved, q);
                });
            }
    return true;
}();

} // namespace
